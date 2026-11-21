"""Learned collision operators built on MRT: a moment correction and a relaxation-rate closure."""

from __future__ import annotations

import torch
from torch import nn

from lbmtorch.collision.bgk import guo_forcing
from lbmtorch.collision.mrt import _M_D2Q9, _MINV_D2Q9, MRT
from lbmtorch.lattice import Lattice
from lbmtorch.macroscopic import equilibrium

_NON_CONSERVED = [1, 2, 4, 6, 7, 8]  # e, eps, q_x, q_y, p_xx, p_xy in Lallemand-Luo order


class LearnedMRT(nn.Module):
    r"""MRT collision with a learned, conservative, local correction.

    .. math::

        \mathbf{f}^\star = \mathrm{MRT}(\mathbf{f}) + M^{-1}\,\delta\mathbf{m}(\mathbf{z}),
        \qquad \delta m_\rho = \delta m_{j_x} = \delta m_{j_y} = 0,

    where :math:`\delta\mathbf{m}` is produced by a small pointwise MLP from local
    features :math:`\mathbf{z} = (\rho - 1,\ u_x,\ u_y,\ \Pi^{neq}_{xx},\ \Pi^{neq}_{xy},
    \Pi^{neq}_{yy})`. Only non-conserved moments are touched, so mass and momentum are
    conserved exactly by construction, whatever the network does. The last layer is
    zero-initialised, so an untrained model is exactly MRT.

    Train it *solver-in-the-loop*: unroll :class:`~lbmtorch.Simulation` for some steps,
    compare with a reference, and backpropagate through the whole trajectory.

    Parameters
    ----------
    tau
        Shear relaxation time of the underlying MRT. May require grad.
    hidden
        Width of the two hidden layers.
    feature_scale, output_scale
        Fixed normalisation so the network sees O(1) inputs and emits O(1) outputs.
        The defaults suit Taylor-Green flow at :math:`U \sim 0.05`.
    """

    def __init__(
        self,
        tau: float | torch.Tensor,
        hidden: int = 32,
        feature_scale: tuple[float, ...] = (50.0, 10.0, 10.0, 1e3, 1e3, 1e3),
        output_scale: float = 1e-3,
    ):
        super().__init__()
        self.mrt = MRT(tau)
        self.net = nn.Sequential(
            nn.Linear(len(feature_scale), hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, len(_NON_CONSERVED)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("feature_scale", torch.tensor(feature_scale, dtype=torch.float64))
        self.register_buffer("basis", torch.linalg.inv(_M_D2Q9)[:, _NON_CONSERVED])
        self.output_scale = output_scale

    def features(
        self, f: torch.Tensor, rho: torch.Tensor, u: torch.Tensor, lattice: Lattice
    ) -> torch.Tensor:
        """Local invariants, shape ``(6, *spatial)``."""
        c = lattice.c.to(f.dtype)
        pi = torch.einsum("qa,qb,q...->ab...", c, c, f - equilibrium(rho, u, lattice))
        z = torch.stack([rho - 1.0, u[0], u[1], pi[0, 0], pi[0, 1], pi[1, 1]])
        return z * self.feature_scale.to(f.dtype).view(-1, *([1] * (f.ndim - 1)))

    def forward(
        self,
        f: torch.Tensor,
        rho: torch.Tensor,
        u: torch.Tensor,
        lattice: Lattice,
        force: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply MRT, then add the learned conservative correction."""
        f_post = self.mrt(f, rho, u, lattice, force)
        z = self.features(f, rho, u, lattice).movedim(0, -1)  # (*spatial, 6)
        dm = self.net(z.to(self.net[0].weight.dtype)).to(f.dtype).movedim(-1, 0)  # (6, *spatial)
        basis = self.basis.to(f.device, f.dtype)
        corr = torch.einsum("pq,q...->p...", basis, dm) * self.output_scale
        return f_post + corr


class LearnedRelaxation(nn.Module):
    r"""MRT whose relaxation rates are set per node by a network: a learned sub-grid closure.

    .. math::

        \mathbf{f}^\star = \mathbf{f} - M^{-1} S(\mathbf{z})\,(\mathbf{m} - \mathbf{m}^{eq}),
        \qquad S = \operatorname{diag}(1, s_e, s_\varepsilon, 1, s_q, 1, s_q, s_\nu, s_\nu),

    with every learned rate confined to the linearly stable interval :math:`(0, 2)`:

    .. math::

        s_k = 2\,\sigma(a_k + \mathrm{logit}(s_k^0/2)), \qquad
        s_\nu = 1/\tau_{\rm eff}, \qquad
        \tau_{\rm eff} = \tfrac12 + \mathrm{softplus}\big(a_\nu
        + \mathrm{softplus}^{-1}(\tau_0 - \tfrac12)\big),

    where :math:`\mathbf{a}` is the output of a small pointwise MLP. The shear rate
    corresponds to a local relaxation time :math:`\tau_{\rm eff} > 1/2`, so the local
    viscosity :math:`c_s^2(\tau_{\rm eff} - 1/2)` stays positive, and Smagorinsky
    (``tau_eff`` a function of :math:`|\Pi^{neq}|`) is one function the network can
    represent. Unlike Smagorinsky the closure can also *lower* dissipation, and it sets
    the ghost-moment rates :math:`s_e, s_\varepsilon, s_q`, which control the numerical
    dissipation of under-resolved scales.

    The features are rotation-invariant non-equilibrium moments,
    :math:`\mathbf{z} = \operatorname{asinh}(\lambda \odot (e^{neq},\ \varepsilon^{neq},\
    |\mathbf{q}^{neq}|,\ |\mathbf{p}^{neq}|,\ |\mathbf{u}|))` with
    :math:`|\mathbf{p}^{neq}| = \sqrt{(p_{xx}^{neq})^2 + (p_{xy}^{neq})^2}` (proportional to
    the strain magnitude). Mass and momentum are conserved exactly because their rates are
    fixed. The last layer is zero-initialised, so an untrained model is exactly
    ``MRT(tau0, *s0)``. Training only the last-layer bias gives globally fitted rates
    inside the same stable bounds.

    Parameters
    ----------
    tau0
        Molecular shear relaxation time, :math:`> 1/2`.
    hidden
        Width of the two hidden layers.
    s0
        Initial rates :math:`(s_e, s_\varepsilon, s_q)`; defaults match :class:`~lbmtorch.MRT`.
    feature_scale
        Scales :math:`\lambda` applied before the asinh. The defaults suit
        :math:`|\mathbf{u}| \sim 0.05` on a coarse grid.
    """

    def __init__(
        self,
        tau0: float,
        hidden: int = 32,
        s0: tuple[float, float, float] = (1.64, 1.54, 1.2),
        feature_scale: tuple[float, ...] = (100.0, 100.0, 100.0, 100.0, 30.0),
    ):
        super().__init__()
        if not tau0 > 0.5:
            raise ValueError(f"tau0 must exceed 1/2, got {tau0}")
        self.net = nn.Sequential(
            nn.Linear(len(feature_scale), hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        s = torch.tensor(s0, dtype=torch.float64) / 2
        nu = torch.tensor(tau0 - 0.5, dtype=torch.float64)
        base = torch.cat([torch.log(s / (1 - s)), torch.log(torch.expm1(nu))[None]])
        self.register_buffer("base", base)
        self.register_buffer("feature_scale", torch.tensor(feature_scale, dtype=torch.float64))

    def rates(self, mneq: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Per-node relaxation rates ``(9, *spatial)`` in Lallemand-Luo moment order."""
        eps = 1e-30  # finite gradient of the magnitudes at zero
        z = torch.stack(
            [
                mneq[1],
                mneq[2],
                torch.sqrt(mneq[4] ** 2 + mneq[6] ** 2 + eps),
                torch.sqrt(mneq[7] ** 2 + mneq[8] ** 2 + eps),
                torch.sqrt((u * u).sum(0) + eps),
            ]
        )
        shape = (-1, *([1] * (z.ndim - 1)))
        z = torch.asinh(z * self.feature_scale.to(z.dtype).view(shape)).movedim(0, -1)
        a = self.net(z.to(self.net[0].weight.dtype)).to(mneq.dtype).movedim(-1, 0)
        a = a + self.base.to(a.dtype).view(shape)
        s_e, s_eps, s_q = 2 * torch.sigmoid(a[:3])
        s_nu = 1 / (0.5 + nn.functional.softplus(a[3]))
        one = torch.ones_like(s_nu)
        return torch.stack([one, s_e, s_eps, one, s_q, one, s_q, s_nu, s_nu])

    def forward(
        self,
        f: torch.Tensor,
        rho: torch.Tensor,
        u: torch.Tensor,
        lattice: Lattice,
        force: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Relax each moment at its local learned rate, with Guo forcing as in MRT."""
        if lattice.Q != 9 or lattice.D != 2:
            raise ValueError("LearnedRelaxation is implemented for the D2Q9 lattice only")
        M = _M_D2Q9.to(f.device, f.dtype)
        Minv = _MINV_D2Q9.to(f.device, f.dtype)
        mneq = torch.einsum("pq,q...->p...", M, f - equilibrium(rho, u, lattice))
        s = self.rates(mneq, u)
        f_post = f - torch.einsum("pq,q...->p...", Minv, s * mneq)
        if force is not None:
            ms = torch.einsum("pq,q...->p...", M, guo_forcing(u, force, lattice))
            f_post = f_post + torch.einsum("pq,q...->p...", Minv, (1 - 0.5 * s) * ms)
        return f_post
