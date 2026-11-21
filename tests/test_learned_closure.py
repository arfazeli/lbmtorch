"""Learned relaxation closure: MRT at init, conservation, bounded rates, gradients, training.

Plus the pieces of the turbulence reference it is trained on: resolution-independent
initial field, conservative coarse-graining, and the Chapman-Enskog start-up state.
"""

import math

import torch
from torch.func import functional_call

from lbmtorch import D2Q9, MRT, Simulation, equilibrium
from lbmtorch.benchmarks import (
    chapman_enskog_state,
    coarse_grain,
    decaying_turbulence,
    taylor_green,
)
from lbmtorch.collision.mrt import _M_D2Q9
from lbmtorch.learned import LearnedRelaxation
from lbmtorch.macroscopic import density, momentum, velocity
from lbmtorch.units import tau_from_viscosity, viscosity_from_tau

TAU = 0.6


def perturbed_state(n=6):
    rho = 1 + 0.02 * torch.rand(n, n, dtype=torch.float64)
    u = 0.05 * torch.rand(2, n, n, dtype=torch.float64)
    f = equilibrium(rho, u, D2Q9) * (1 + 0.01 * torch.randn(9, n, n, dtype=torch.float64))
    return f, density(f), velocity(f, density(f), D2Q9)


def randomise(model, std=3.0):
    for p in model.parameters():
        p.data.normal_(0.0, std)
    return model


def test_untrained_model_is_exactly_mrt_with_force():
    f, rho, u = perturbed_state()
    force = torch.tensor([1e-4, -2e-4], dtype=torch.float64)
    model = LearnedRelaxation(TAU).double()
    assert torch.allclose(model(f, rho, u, D2Q9, force), MRT(TAU)(f, rho, u, D2Q9, force))


def test_conservation_with_random_weights():
    f, rho, u = perturbed_state()
    f_post = randomise(LearnedRelaxation(TAU).double())(f, rho, u, D2Q9)
    assert torch.allclose(density(f_post), rho)
    assert torch.allclose(momentum(f_post, D2Q9), momentum(f, D2Q9))


def test_rates_stay_in_stable_interval_with_random_weights():
    f, rho, u = perturbed_state()
    model = randomise(LearnedRelaxation(TAU).double(), std=10.0)
    mneq = torch.einsum("pq,q...->p...", _M_D2Q9, f - equilibrium(rho, u, D2Q9))
    s = model.rates(mneq, u)
    # Each moment relaxes without amplification (tau_eff > 1/2). Saturated sigmoids land
    # exactly on the endpoints in floating point, hence the closed interval.
    assert ((s >= 0) & (s <= 2)).all()


def test_gradcheck_through_time_loop():
    model = LearnedRelaxation(TAU, hidden=4).double()
    model.net[-1].weight.data.normal_(0.0, 0.5)  # non-trivial network, not exactly MRT
    u0 = 0.05 * torch.randn(2, 4, 4, dtype=torch.float64)

    def energy_after(bias):
        def collision(f, rho, u, lattice, force=None):
            return functional_call(model, {"net.4.bias": bias}, (f, rho, u, lattice, force))

        sim = Simulation(D2Q9, collision, (4, 4), u0=u0, dtype=torch.float64)
        sim.run(4)
        return (sim.velocity**2).sum()

    bias = (0.1 * torch.randn(4, dtype=torch.float64)).requires_grad_()
    assert torch.autograd.gradcheck(energy_after, (bias,), eps=1e-6, atol=1e-8)


def test_initial_field_is_divergence_free_and_resolution_independent():
    u64, u32 = decaying_turbulence(64, seed=3), decaying_turbulence(32, seed=3)
    # Same band-limited field, so the fine grid sampled at every second node is the coarse one.
    assert torch.allclose(u64[:, ::2, ::2], u32, atol=1e-12)
    k = torch.fft.fftfreq(32, 1 / 32, dtype=torch.float64)
    div = 1j * (k[:, None] * torch.fft.fft2(u32[0]) + k[None, :] * torch.fft.fft2(u32[1]))
    assert div.abs().max() < 1e-10
    assert math.isclose(float(u32.pow(2).sum(0).mean().sqrt()), 0.06, rel_tol=1e-12)


def test_coarse_grain_conserves_mass_and_momentum():
    u = decaying_turbulence(32, seed=0)
    rho = 1 + 0.01 * torch.rand(32, 32, dtype=torch.float64)
    f = equilibrium(rho, u, D2Q9)
    rc, uc = coarse_grain(f, 4)
    assert rc.shape == (8, 8)
    assert torch.allclose(16 * rc.sum(), density(f).sum())
    assert torch.allclose(16 * (rc * uc).sum((1, 2)), momentum(f, D2Q9).sum((1, 2)))


def test_chapman_enskog_start_removes_initial_layer_error():
    # Taylor-Green at tau close to 1/2: starting from f_eq leaves the viscous stress at zero
    # and the error relaxes as (1 - 1/tau)^n. Measured after 10 steps: 2.8e-3 relative
    # velocity error from f_eq, 1.1e-3 with the Chapman-Enskog state (the remainder is
    # the second-order central-difference strain).
    n, tau, amp = 32, 0.51, 0.05
    nu = viscosity_from_tau(tau)
    u0, rho0 = taylor_green(n, amp, nu, 0.0)
    errors = []
    for f0 in (equilibrium(rho0, u0, D2Q9), chapman_enskog_state(rho0, u0, tau)):
        sim = Simulation(D2Q9, MRT(tau), (n, n), dtype=torch.float64)
        sim.f = f0
        sim.run(10)
        ue, _ = taylor_green(n, amp, nu, 10.0)
        errors.append(float(((sim.velocity - ue) ** 2).sum() / (ue**2).sum()) ** 0.5)
    assert errors[1] < errors[0] / 2, errors


def filtered_reference(seed, n_snap, fine=64, factor=4, nu_c=5e-4, every=5, spin_up=100):
    """Coarse-grained snapshots of a fine MRT run (scaled-down examples/learned_closure.py)."""
    u0 = decaying_turbulence(fine, seed)
    sim = Simulation(
        D2Q9, MRT(tau_from_viscosity(factor * nu_c)), (fine, fine), u0=u0, dtype=torch.float64
    )
    sim.run(spin_up * factor)
    snaps = [coarse_grain(sim.f, factor)]
    for _ in range(n_snap):
        sim.run(every * factor)
        snaps.append(coarse_grain(sim.f, factor))
    return snaps


def short_horizon_error(collision, ref, tau, starts, k=4, every=5):
    err = 0.0
    for s in starts:
        rho0, u0 = ref[s]
        n = u0.shape[-1]
        sim = Simulation(D2Q9, collision, (n, n), rho0=rho0, u0=u0, dtype=torch.float64)
        sim.f = chapman_enskog_state(rho0, u0, tau)
        for i in range(1, k + 1):
            sim.run(every)
            ue = ref[s + i][1]
            err = err + ((sim.velocity - ue) ** 2).sum() / (ue**2).sum()
    return err / (k * len(starts))


def test_fitted_rates_beat_mrt_on_held_out_flow():
    tau = tau_from_viscosity(5e-4)
    train, test = filtered_reference(0, 24), filtered_reference(1, 24)
    starts = range(0, 20, 4)
    model = LearnedRelaxation(tau).double()
    opt = torch.optim.Adam([model.net[-1].bias], lr=3e-2)
    for _ in range(30):
        opt.zero_grad()
        loss = short_horizon_error(model, train, tau, starts)
        loss.backward()
        opt.step()
    with torch.no_grad():
        base = short_horizon_error(MRT(tau), test, tau, starts).item()
        fitted = short_horizon_error(model, test, tau, starts).item()
    # 64^2 -> 16^2, global rates only. Measured mean squared relative error on the held-out
    # flow: MRT 4.10e-2, fitted 3.27e-2. The full experiment (128^2 -> 32^2, per-node
    # network, spectrum term, 800-step statistics) is examples/learned_closure.py.
    assert fitted < 0.9 * base, (base, fitted)
