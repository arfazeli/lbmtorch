"""Reference problem setups shared by the examples and the validation tests."""

from __future__ import annotations

import math

import torch

from lbmtorch import (
    D2Q9,
    MRT,
    BounceBack,
    InterpolatedBounceBack,
    Simulation,
    ZouHePressureOutlet,
    ZouHeVelocityInlet,
)
from lbmtorch.geometry import channel_walls
from lbmtorch.macroscopic import density, equilibrium, momentum
from lbmtorch.units import tau_from_viscosity


def taylor_green(
    n: int, u_amp: float, nu: float, t: float, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Decaying Taylor-Green vortex on an ``n`` x ``n`` periodic grid.

    .. math::

        \mathbf{u} = U e^{-2\nu k^2 t}(-\cos kx \sin ky,\ \sin kx \cos ky), \qquad
        \rho = 1 - \frac{U^2 e^{-4\nu k^2 t}}{4 c_s^2}(\cos 2kx + \cos 2ky),

    with :math:`k = 2\pi/n`. Returns ``(u, rho)`` with shapes ``(2, n, n)`` and ``(n, n)``.
    """
    k = 2 * math.pi / n
    x = torch.arange(n, dtype=dtype)
    X, Y = torch.meshgrid(x, x, indexing="ij")
    decay = math.exp(-2 * nu * k * k * t)
    u = (
        u_amp
        * decay
        * torch.stack([-torch.cos(k * X) * torch.sin(k * Y), torch.sin(k * X) * torch.cos(k * Y)])
    )
    rho = 1 - (u_amp * decay) ** 2 / (4 * D2Q9.cs2) * (torch.cos(2 * k * X) + torch.cos(2 * k * Y))
    return u, rho


def decaying_turbulence(
    n: int,
    seed: int,
    k_peak: float = 6.0,
    k_max: int = 16,
    u_rms: float = 0.06,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    r"""Random divergence-free initial velocity for 2D decaying turbulence, ``(2, n, n)``.

    Stream function with Gaussian spectrum and random phases,

    .. math::

        \hat\psi(\mathbf{k}) = e^{-(|\mathbf{k}|/k_p)^2}\, e^{2\pi i \theta_\mathbf{k}},
        \quad 0 < |\mathbf{k}| < k_{max}, \qquad
        \mathbf{u} = (\partial_y \psi,\ -\partial_x \psi),

    rescaled to the given root-mean-square speed. Wavenumbers count periods per box. The
    phases are drawn on a fixed :math:`2k_{max} \times 2k_{max}` grid, so the same ``seed``
    gives the same flow at every resolution ``n >= 2 k_max``; that is what lets a fine
    reference and its coarse counterpart start from one field.
    """
    if n < 2 * k_max:
        raise ValueError(f"n = {n} cannot represent k_max = {k_max}")
    g = torch.Generator().manual_seed(seed)
    m = 2 * k_max
    phase = torch.exp(2j * math.pi * torch.rand(m, m, generator=g, dtype=torch.float64))
    idx = torch.cat([torch.arange(k_max), torch.arange(n - k_max, n)])
    psi_h = torch.zeros(n, n, dtype=torch.complex128)
    psi_h[idx[:, None], idx[None, :]] = phase
    k = torch.fft.fftfreq(n, 1 / n, dtype=torch.float64)
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    kk = torch.sqrt(kx**2 + ky**2)
    psi_h = psi_h * torch.exp(-((kk / k_peak) ** 2)) * (kk > 0) * (kk < k_max)
    psi_h = torch.fft.fft2(torch.fft.ifft2(psi_h).real)  # real field, Hermitian spectrum
    u = torch.stack([torch.fft.ifft2(1j * ky * psi_h).real, torch.fft.ifft2(-1j * kx * psi_h).real])
    return (u * u_rms / u.pow(2).sum(0).mean().sqrt()).to(dtype)


def coarse_grain(f: torch.Tensor, factor: int) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Box-filter D2Q9 populations onto a grid ``factor`` times coarser.

    Density and momentum are averaged over ``factor`` x ``factor`` blocks and the velocity
    is the Favre (density-weighted) average :math:`\bar{\mathbf{u}} = \overline{\rho
    \mathbf{u}}/\bar\rho`. Returns ``(rho, u)`` on the coarse grid. This is the filtered
    reference that a coarse simulation with a closure should reproduce.
    """
    pool = torch.nn.functional.avg_pool2d
    rho = pool(density(f)[None, None], factor)[0, 0]
    j = pool(momentum(f, D2Q9)[None], factor)[0]
    return rho, j / rho


def chapman_enskog_state(rho: torch.Tensor, u: torch.Tensor, tau: float) -> torch.Tensor:
    r"""D2Q9 populations with the first-order non-equilibrium part, periodic grid.

    .. math::

        f_q = f_q^{eq}(\rho, \mathbf{u})
        - \frac{\tau w_q \rho}{c_s^2}\,
        (c_{q\alpha} c_{q\beta} - c_s^2 \delta_{\alpha\beta})\, S_{\alpha\beta},
        \qquad S_{\alpha\beta} = \tfrac12(\partial_\alpha u_\beta + \partial_\beta u_\alpha),

    with periodic central differences for the gradient. Starting from :math:`f^{eq}` alone
    leaves the viscous stress at zero; near :math:`\tau = 1/2` that error relaxes as
    :math:`(1 - 1/\tau)^n` and barely decays, which costs a coarse turbulent run several
    percent of its kinetic energy in the first steps. Density and momentum are unchanged.
    """
    lattice = D2Q9.to(u.device, u.dtype)
    grad = torch.stack([(u.roll(-1, 1 + a) - u.roll(1, 1 + a)) / 2 for a in range(2)])
    strain = 0.5 * (grad + grad.transpose(0, 1))
    eye = torch.eye(2, dtype=u.dtype, device=u.device)
    q = torch.einsum("qa,qb->qab", lattice.c, lattice.c) - lattice.cs2 * eye
    neq = torch.einsum("qab,ab...->q...", q, strain) * (lattice.w.view(-1, 1, 1) * rho)
    return equilibrium(rho, u, lattice) - tau / lattice.cs2 * neq


def schaefer_turek_cylinder(
    diameter: int = 20,
    u_mean: float = 0.05,
    re: float = 100.0,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    curved: bool = True,
) -> tuple[Simulation, BounceBack | InterpolatedBounceBack]:
    r"""Schäfer and Turek (1996) benchmark 2D-2: cylinder in a channel at Re = 100.

    Geometry in units of the cylinder diameter :math:`D`: channel length 22, height 4.1,
    cylinder centre at (2, 2). The slight vertical offset breaks symmetry and triggers
    vortex shedding. The inlet is parabolic with mean speed ``u_mean``; the outlet holds
    :math:`\rho = 1`. Reference values: Strouhal 0.295 to 0.305, drag coefficient
    3.22 to 3.24, maximum lift coefficient 0.99 to 1.01.

    With ``curved=True`` (default) the cylinder uses :class:`InterpolatedBounceBack` on
    the exact signed distance, otherwise a staircase halfway bounce-back.

    Returns the simulation and the cylinder's bounce-back object, whose
    :meth:`~lbmtorch.BounceBack.force` gives the hydrodynamic force on the cylinder alone.
    The channel walls are a separate bounce-back object so their friction is excluded.
    """
    D = diameter
    nx, ny = round(22 * D), round(4.1 * D) + 2  # +2 for the solid wall rows
    cx, cy = 2 * D, 2 * D + 0.5  # +0.5: wall sits half a cell above the first fluid row
    x = torch.arange(nx, dtype=torch.float64)[:, None]
    y = torch.arange(ny, dtype=torch.float64)[None, :]
    phi = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2) - D / 2  # signed distance, < 0 inside
    walls = channel_walls((nx, ny))

    h = ny - 2  # channel height in lattice units
    y_fluid = torch.arange(1, ny - 1, dtype=torch.float64) - 0.5  # 0 at the bottom wall
    profile = 4 * 1.5 * u_mean * y_fluid * (h - y_fluid) / h**2  # max = 1.5 * mean
    inlet = torch.zeros(2, ny, dtype=torch.float64)
    inlet[0, 1:-1] = profile

    tau = tau_from_viscosity(u_mean * D / re)
    phi, walls = phi.to(device, dtype), walls.to(device)  # avoid a host copy every step
    body = InterpolatedBounceBack(phi) if curved else BounceBack(phi < 0)
    sim = Simulation(
        D2Q9,
        MRT(tau),
        (nx, ny),
        boundaries=[
            ZouHeVelocityInlet(inlet.to(dtype)),
            ZouHePressureOutlet(1.0),
            BounceBack(walls),
            body,
        ],
        u0=inlet[:, None, :].expand(2, nx, ny).to(dtype),
        device=device,
        dtype=dtype,
    )
    return sim, body


def force_coefficients(force: torch.Tensor, u_mean: float, diameter: float) -> tuple[float, float]:
    r"""Drag and lift coefficients :math:`C = 2F/(\rho U^2 D)` with :math:`\rho = 1`.

    Returns Python floats, so the result is not differentiable.
    """
    scale = 2.0 / (u_mean**2 * diameter)
    return float(force[0]) * scale, float(force[1]) * scale


def strouhal_from_signal(signal: list[float], dt: int, u_mean: float, diameter: float) -> float:
    """Strouhal number from mean upward zero crossings of a periodic signal sampled every ``dt``."""
    s = torch.as_tensor(signal, dtype=torch.float64)
    s = s - s.mean()
    up = torch.nonzero((s[:-1] < 0) & (s[1:] >= 0)).flatten()
    if len(up) < 2:
        return math.nan
    period = float(up[-1] - up[0]) / (len(up) - 1) * dt
    return diameter / (period * u_mean)
