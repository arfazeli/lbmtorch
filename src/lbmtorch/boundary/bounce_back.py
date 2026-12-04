"""Halfway bounce-back on an arbitrary solid mask, with optional wall motion."""

from __future__ import annotations

import torch

from lbmtorch.lattice import Lattice
from lbmtorch.macroscopic import expand_force


class BounceBack:
    r"""Halfway bounce-back no-slip walls, optionally moving.

    Any post-collision population at a fluid node that would stream into a solid node
    is instead reflected back to the same fluid node with its direction reversed:

    .. math::

        f_{\bar q}(\mathbf{x}, t+1) = f_q^\star(\mathbf{x}, t)
        - 2 w_q \rho(\mathbf{x}) \frac{\mathbf{c}_q \cdot \mathbf{u}_w}{c_s^2},

    where :math:`\mathbf{u}_w` is the wall velocity at the solid node
    :math:`\mathbf{x} + \mathbf{c}_q` (Ladd, 1994). The effective wall lies midway
    between the last fluid node and the first solid node.

    Solid nodes keep whatever populations stream into them. They are never read by
    fluid nodes, so their values are irrelevant, but they stay finite, which keeps
    autograd free of NaNs.

    Parameters
    ----------
    solid
        Boolean mask of shape ``(*spatial,)``; ``True`` marks solid nodes.
    velocity
        Wall velocity, shape ``(D,)`` for a uniform value or ``(D, *spatial)`` for a
        per-node field (only values at solid nodes are used). ``None`` means stationary.
    """

    def __init__(self, solid: torch.Tensor, velocity: torch.Tensor | None = None):
        if solid.dtype != torch.bool:
            raise TypeError("solid mask must be a boolean tensor")
        self.solid = solid
        self.velocity = velocity
        self._cache: dict = {}

    def _links(self, lattice: Lattice, device: torch.device):
        """Flat indices of every boundary link, built once per device (the mask is fixed).

        Returns ``(src, dst, fluid)``: ``src`` indexes ``f.flatten()`` at ``(q, x)`` with
        ``x + c_q`` solid, ``dst`` the reflected slot ``(opp(q), x)``, and ``fluid`` marks
        links whose ``x`` is a fluid node.
        """
        key = ("links", device)
        if key not in self._cache:
            solid = self.solid.to(device)
            dims = tuple(range(solid.ndim))
            hit = torch.stack(
                [torch.roll(solid, tuple(-s for s in sh), dims) for sh in lattice.shifts]
            )
            q, x = hit.flatten(1).nonzero(as_tuple=True)
            n = solid.numel()
            opp = torch.tensor(lattice.opp_idx, device=device)
            self._cache[key] = (q * n + x, opp[q] * n + x, ~solid.flatten()[x])
        return self._cache[key]

    def _wall_term(self, lattice: Lattice, ref: torch.Tensor) -> torch.Tensor | None:
        r"""Return :math:`2 w_q \mathbf{c}_q\cdot\mathbf{u}_w(\mathbf{x}+\mathbf{c}_q)/c_s^2`.

        Shape ``(Q, *spatial)``. Cached unless the wall velocity requires grad, so a learnable
        lid stays differentiable; replace ``velocity`` rather than editing it in place.
        """
        if self.velocity is None:
            return None
        key = ("wall", ref.device, ref.dtype)
        if key in self._cache:
            return self._cache[key]
        nd = self.solid.ndim
        u_w = expand_force(self.velocity.to(ref.device, ref.dtype), nd)
        u_w = u_w.expand(lattice.D, *self.solid.shape)
        cu = torch.einsum("qd,d...->q...", lattice.c.to(ref.dtype), u_w)
        dims = tuple(range(nd))
        cu = torch.stack(
            [torch.roll(cu[q], tuple(-s for s in sh), dims) for q, sh in enumerate(lattice.shifts)]
        )
        term = 2.0 * lattice.w_bcast(nd) * cu / lattice.cs2
        if not term.requires_grad:
            self._cache[key] = term
        return term

    def _reflected(self, f_post: torch.Tensor, lattice: Lattice, src: torch.Tensor):
        """Return the reflected populations at the links ``src``."""
        out = f_post.flatten()[src]
        wall = self._wall_term(lattice, f_post)
        if wall is None:
            return out
        rho = f_post.sum(0).flatten()  # collision conserves mass, so this is the node density
        return out - wall.flatten()[src] * rho[src % rho.numel()]

    def __call__(
        self, f_post: torch.Tensor, f_stream: torch.Tensor, lattice: Lattice
    ) -> torch.Tensor:
        """Apply reflection. See class docstring."""
        src, dst, _ = self._links(lattice, f_post.device)
        # Out-of-place scatter over the boundary links only; autograd-safe.
        out = f_stream.flatten().index_put((dst,), self._reflected(f_post, lattice, src))
        return out.view_as(f_stream)

    def force(self, f_post: torch.Tensor, lattice: Lattice) -> torch.Tensor:
        r"""Total hydrodynamic force on the solid by momentum exchange (Ladd, 1994).

        .. math::

            \mathbf{F} = \sum_{\mathbf{x}\in\text{fluid}}
            \sum_{q:\,\mathbf{x}+\mathbf{c}_q\in\text{solid}}
            \mathbf{c}_q \left[ f_q^\star(\mathbf{x}) + f_{\bar q}(\mathbf{x}, t+1) \right]

        Pass the same post-collision populations that were streamed this step. Returns a
        ``(D,)`` tensor in lattice units, differentiable w.r.t. everything upstream.
        """
        src, _, fluid = self._links(lattice, f_post.device)
        src = src[fluid]  # solid -> solid links carry junk populations
        exchanged = f_post.flatten()[src] + self._reflected(f_post, lattice, src)
        q = src // f_post[0].numel()
        c = lattice.c.to(f_post.dtype)
        return (c[q] * exchanged[:, None]).sum(0)
