r"""Fused D2Q9 BGK collide-stream-bounce-back step as a single Triton kernel (CUDA only).

The PyTorch step launches a few hundred small kernels; this one reads the nine populations
of a node once, relaxes them to equilibrium, and pushes each to its neighbour, so global
memory sees one read and one write per population per step. Stationary halfway
bounce-back is folded in: a population whose destination is solid is written back to the
source node in the opposite direction, which is exactly :class:`lbmtorch.BounceBack`
without wall motion.

Forward only: no autograd, no body force, no moving walls. Use it for long inference runs
and throughput; use :class:`lbmtorch.Simulation` for anything differentiable. Requires
``triton`` (shipped with the Linux CUDA builds of PyTorch).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # macOS, CPU-only installs
    triton = None

BLOCK = 1024

if triton is not None:

    @triton.jit
    def _relax_push(
        out_ptr, solid_ptr, fq, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
        Q: tl.constexpr, OPP: tl.constexpr, CX: tl.constexpr, CY: tl.constexpr,
        W: tl.constexpr,
    ):  # fmt: skip
        cu = 3.0 * (CX * ux + CY * uy)
        feq = W * rho * (1.0 + cu + 0.5 * cu * cu - usq)
        post = fq - omega * (fq - feq)
        xd = x + CX
        xd = tl.where(xd < 0, xd + nx, xd)
        xd = tl.where(xd >= nx, xd - nx, xd)
        yd = y + CY
        yd = tl.where(yd < 0, yd + ny, yd)
        yd = tl.where(yd >= ny, yd - ny, yd)
        dest = xd * ny + yd
        wall = tl.load(solid_ptr + dest, mask=live, other=0) != 0
        target = tl.where(wall, OPP * n + idx, Q * n + dest)
        tl.store(out_ptr + target, post, mask=live)

    @triton.jit
    def _bgk_step_kernel(f_ptr, out_ptr, solid_ptr, omega_ptr, nx, ny, BLOCK: tl.constexpr):
        n = nx * ny
        # omega comes from a one-element tensor of the population dtype: a Python float
        # argument would be specialised to float32 and cap float64 runs near 1e-10.
        omega = tl.load(omega_ptr)
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        inside = idx < n
        # Solid nodes neither collide nor push; their slots are never read by fluid nodes.
        live = inside & (tl.load(solid_ptr + idx, mask=inside, other=1) == 0)
        x = idx // ny
        y = idx % ny
        f0 = tl.load(f_ptr + 0 * n + idx, mask=live, other=0.0)
        f1 = tl.load(f_ptr + 1 * n + idx, mask=live, other=0.0)
        f2 = tl.load(f_ptr + 2 * n + idx, mask=live, other=0.0)
        f3 = tl.load(f_ptr + 3 * n + idx, mask=live, other=0.0)
        f4 = tl.load(f_ptr + 4 * n + idx, mask=live, other=0.0)
        f5 = tl.load(f_ptr + 5 * n + idx, mask=live, other=0.0)
        f6 = tl.load(f_ptr + 6 * n + idx, mask=live, other=0.0)
        f7 = tl.load(f_ptr + 7 * n + idx, mask=live, other=0.0)
        f8 = tl.load(f_ptr + 8 * n + idx, mask=live, other=0.0)
        rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
        rho = tl.where(live, rho, 1.0)  # keep masked lanes finite
        ux = (f1 - f3 + f5 - f6 - f7 + f8) / rho
        uy = (f2 - f4 + f5 + f6 - f7 - f8) / rho
        usq = 1.5 * (ux * ux + uy * uy)
        # D2Q9 ordering of lbmtorch.lattice.d2q9; trailing args are (q, opp, cx, cy, w).
        _relax_push(
            out_ptr, solid_ptr, f0, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            0, 0, 0, 0, 0.4444444444444444,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f1, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            1, 3, 1, 0, 0.1111111111111111,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f2, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            2, 4, 0, 1, 0.1111111111111111,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f3, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            3, 1, -1, 0, 0.1111111111111111,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f4, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            4, 2, 0, -1, 0.1111111111111111,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f5, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            5, 7, 1, 1, 0.027777777777777776,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f6, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            6, 8, -1, 1, 0.027777777777777776,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f7, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            7, 5, -1, -1, 0.027777777777777776,
        )  # fmt: skip
        _relax_push(
            out_ptr, solid_ptr, f8, rho, ux, uy, usq, omega, x, y, idx, live, nx, ny, n,
            8, 6, 1, -1, 0.027777777777777776,
        )  # fmt: skip


def bgk_step(
    f: torch.Tensor, tau: float, n_steps: int = 1, solid: torch.Tensor | None = None
) -> torch.Tensor:
    """Advance D2Q9 populations ``n_steps`` BGK steps with one fused kernel per step.

    Parameters
    ----------
    f
        Populations ``(9, nx, ny)`` on a CUDA device, float32 or float64. Not modified.
    tau
        Relaxation time, a Python float.
    n_steps
        Number of steps.
    solid
        Optional boolean mask ``(nx, ny)`` of stationary halfway bounce-back walls.
        Values at solid nodes in the result are meaningless, as in ``Simulation``.

    Returns
    -------
    torch.Tensor
        The populations after ``n_steps``; matches ``Simulation(D2Q9, BGK(tau), ...,
        [BounceBack(solid)]).advance(f, n_steps)`` at fluid nodes to rounding.
    """
    if triton is None:
        raise RuntimeError("lbmtorch.fused needs triton (Linux CUDA builds of PyTorch)")
    if not f.is_cuda or f.ndim != 3 or f.shape[0] != 9:
        raise ValueError("expected D2Q9 populations of shape (9, nx, ny) on a CUDA device")
    if f.requires_grad:
        raise ValueError("bgk_step is forward-only; use Simulation for gradients")
    _, nx, ny = f.shape
    if solid is None:
        solid = torch.zeros(nx, ny, dtype=torch.bool)
    walls = solid.to(device=f.device, dtype=torch.uint8).contiguous()
    a = f.detach().contiguous().clone()
    b = a.clone()  # solid-node slots are never written; clone keeps them finite
    omega = torch.tensor([1.0 / tau], dtype=f.dtype, device=f.device)
    grid = (triton.cdiv(nx * ny, BLOCK),)
    for _ in range(n_steps):
        _bgk_step_kernel[grid](a, b, walls, omega, nx, ny, BLOCK=BLOCK)
        a, b = b, a
    return a
