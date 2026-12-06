"""Time-stepping driver."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence

import torch
from torch.utils.checkpoint import checkpoint

from lbmtorch.boundary.base import BoundaryCondition
from lbmtorch.collision.base import CollisionOperator
from lbmtorch.lattice import Lattice
from lbmtorch.macroscopic import density, equilibrium, velocity

log = logging.getLogger(__name__)
LOG_INTERVAL_S = 5.0  # seconds between progress lines from :meth:`Simulation.run`


def stream(f: torch.Tensor, lattice: Lattice) -> torch.Tensor:
    """Periodic streaming: ``f_q(x + c_q) <- f_q(x)`` for every direction."""
    dims = tuple(range(f.ndim - 1))
    return torch.stack(
        [torch.roll(f[q], shifts=lattice.shifts[q], dims=dims) for q in range(lattice.Q)]
    )


class Simulation:
    """Collide-stream-boundary loop on a structured lattice.

    Parameters
    ----------
    lattice
        Velocity set, e.g. :data:`lbmtorch.D2Q9`.
    collision
        Collision operator, e.g. :class:`lbmtorch.BGK`.
    shape
        Spatial grid shape ``(nx, ny)``.
    boundaries
        Boundary conditions applied in order after streaming.
    force
        Body force density, shape ``(D,)`` or ``(D, *shape)``. May require grad.
    rho0, u0
        Initial density (scalar or field) and velocity field ``(D, *shape)``.
        The initial populations are the corresponding equilibrium.
    device, dtype
        Where and in what precision to run. Defaults to CPU, ``float32``.
    """

    def __init__(
        self,
        lattice: Lattice,
        collision: CollisionOperator,
        shape: Sequence[int],
        boundaries: Sequence[BoundaryCondition] = (),
        force: torch.Tensor | None = None,
        rho0: float | torch.Tensor = 1.0,
        u0: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.device = torch.device(device or "cpu")
        self.dtype = dtype
        self.lattice = lattice.to(self.device, dtype)
        self.collision = collision
        self.boundaries = list(boundaries)
        self.force = None if force is None else force.to(self.device, dtype)
        self.shape = tuple(shape)
        self.step_count = 0

        rho = torch.as_tensor(rho0, device=self.device, dtype=dtype).expand(self.shape)
        u = (
            torch.zeros(self.lattice.D, *self.shape, device=self.device, dtype=dtype)
            if u0 is None
            else u0.to(self.device, dtype)
        )
        self.f = equilibrium(rho, u, self.lattice)

    def advance(self, f: torch.Tensor, n_steps: int = 1) -> torch.Tensor:
        """Return the populations ``n_steps`` cycles after ``f``, without mutating ``self``."""
        for _ in range(n_steps):
            rho = density(f)
            u = velocity(f, rho, self.lattice, self.force)
            f_post = self.collision(f, rho, u, self.lattice, self.force)
            f_new = stream(f_post, self.lattice)
            for bc in self.boundaries:
                f_new = bc(f_post, f_new, self.lattice)
            f = f_new
        return f

    def step(self) -> None:
        """Advance one lattice time step."""
        self.f = self.advance(self.f)
        self.step_count += 1

    def run(self, n_steps: int, checkpoint_every: int | None = None) -> None:
        """Advance ``n_steps`` time steps.

        Parameters
        ----------
        n_steps
            Number of lattice time steps.
        checkpoint_every
            If set and gradients are enabled, wrap every ``checkpoint_every`` steps in
            :func:`torch.utils.checkpoint.checkpoint`. Autograd then stores only the
            populations at chunk boundaries and recomputes the chunk interior during the
            backward pass. Memory drops from :math:`O(n_{steps})` to
            :math:`O(n_{steps}/k + k)` at the cost of one extra forward pass.

        Progress (step, %, steps/s, MLUPS, ETA) goes to the ``lbmtorch.simulation``
        logger at INFO level, at most every :data:`LOG_INTERVAL_S` seconds, with a summary
        when the run ends. Runs shorter than that stay silent, so short runs in a loop
        do not flood the log. Enable it with ``logging.basicConfig(level=logging.INFO)``.
        """
        progress = _Progress(self, n_steps) if log.isEnabledFor(logging.INFO) else None
        if checkpoint_every is None or not torch.is_grad_enabled():
            for i in range(n_steps):
                self.step()
                if progress:
                    progress.update(i + 1)
        else:
            done = 0
            while done < n_steps:
                n = min(checkpoint_every, n_steps - done)
                self.f = checkpoint(self.advance, self.f, n, use_reentrant=False)
                self.step_count += n
                done += n
                if progress:
                    progress.update(done)
        if progress:
            progress.finish()

    @property
    def density(self) -> torch.Tensor:
        """Current density field, ``(*shape,)``."""
        return density(self.f)

    @property
    def velocity(self) -> torch.Tensor:
        """Current velocity field, ``(D, *shape)``, including the half-force shift."""
        return velocity(self.f, self.density, self.lattice, self.force)


def _fmt_time(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


class _Progress:
    """Throttled progress lines for one :meth:`Simulation.run` call."""

    # On CUDA/MPS, steps only queue kernels, so wall-clock would time the queueing and a
    # whole run could finish "instantly" and then block later. Syncing every SYNC_EVERY
    # steps keeps the timings on real compute for the cost of one pipeline stall each.
    SYNC_EVERY = 256

    def __init__(self, sim: Simulation, n_steps: int):
        self.sim, self.n = sim, n_steps
        self.t0 = self.last = time.perf_counter()
        self.logged = False
        self.synced = 0

    def _mlups(self, rate: float) -> float:
        return rate * math.prod(self.sim.shape) / 1e6

    def _sync(self) -> None:
        if self.sim.device.type == "cuda":
            torch.cuda.synchronize(self.sim.device)
        elif self.sim.device.type == "mps":
            torch.mps.synchronize()

    def update(self, done: int) -> None:
        if done - self.synced < self.SYNC_EVERY:
            return
        self._sync()
        self.synced = done
        now = time.perf_counter()
        if now - self.last < LOG_INTERVAL_S:
            return
        self.last, self.logged = now, True
        rate = done / (now - self.t0)  # run average: steadier ETA than the last interval
        log.info(
            "step %d/%d (%3.0f%%)  %.0f steps/s  %.1f MLUPS  eta %s",
            done,
            self.n,
            100 * done / self.n,
            rate,
            self._mlups(rate),
            _fmt_time((self.n - done) / rate),
        )

    def finish(self) -> None:
        if not self.logged:
            return
        self._sync()
        dt = time.perf_counter() - self.t0
        log.info(
            "run done: %d steps in %s  %.1f MLUPS (%s)",
            self.n,
            _fmt_time(dt),
            self._mlups(self.n / dt),
            self.sim.device.type,
        )
