"""Learned sub-grid closure for under-resolved 2D decaying turbulence, Smagorinsky baseline.

Reference: a 128^2 MRT run, box-filtered onto 32^2 every 5 coarse steps. Coarse models
start from the filtered field (with its Chapman-Enskog stress) and are scored against it on
a held-out initial condition:

- short horizon: relative velocity error over 20-step unrolls from 31 start times;
- long horizon: kinetic energy and high-wavenumber energy fraction after 800 steps,
  where pointwise error is meaningless because the flow decorrelates chaotically.

Training loss: the short-horizon error plus a log-spectrum mismatch along one 200-step
unroll. Without the second term, closures fitted on 20-step windows under-dissipate and
pile up grid-scale noise over 800 steps.

Writes ``learned_closure.png``. About two minutes on a laptop CPU.
"""

import logging
import math

import matplotlib.pyplot as plt
import torch

from lbmtorch import D2Q9, MRT, Simulation, Smagorinsky
from lbmtorch.benchmarks import chapman_enskog_state, coarse_grain, decaying_turbulence
from lbmtorch.learned import LearnedRelaxation
from lbmtorch.units import tau_from_viscosity

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("learned_closure")

torch.manual_seed(0)
NF, R = 128, 4  # fine grid, coarsening factor
NC = NF // R
NU_C = 5e-4  # coarse lattice viscosity; acoustic scaling gives nu_f = R * nu_c
TAU_C, TAU_F = tau_from_viscosity(NU_C), tau_from_viscosity(R * NU_C)
EVERY, N_SNAP, SPIN_UP = 5, 160, 100  # in coarse steps
K = 4  # snapshots per training unroll (20 steps)
STARTS = range(0, N_SNAP - K, 5)
SPECTRUM_WEIGHT, SPECTRUM_CHECKS = 1e-2, (20, 40)  # snapshots 20 and 40: steps 100, 200


def reference(seed):
    """Filtered fine-grid snapshots ``[(rho, u), ...]`` every ``EVERY`` coarse steps."""
    log.info("reference: seed %d, %d^2 MRT, %d snapshots", seed, NF, N_SNAP)
    u0 = decaying_turbulence(NF, seed)
    sim = Simulation(D2Q9, MRT(TAU_F), (NF, NF), u0=u0, dtype=torch.float64)
    sim.run(SPIN_UP * R)
    snaps = [coarse_grain(sim.f, R)]
    for _ in range(N_SNAP):
        sim.run(EVERY * R)
        snaps.append(coarse_grain(sim.f, R))
    return snaps


def coarse_sim(collision, rho0, u0):
    sim = Simulation(D2Q9, collision, (NC, NC), rho0=rho0, u0=u0, dtype=torch.float64)
    sim.f = chapman_enskog_state(rho0, u0, TAU_C)
    return sim


def unroll_error(collision, ref, start, k=K):
    sim = coarse_sim(collision, *ref[start])
    err = 0.0
    for i in range(1, k + 1):
        sim.run(EVERY)
        ue = ref[start + i][1]
        err = err + ((sim.velocity - ue) ** 2).sum() / (ue**2).sum()
    return err / k


def fit(params, collision, ref, iters, lr):
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(0)
    starts = list(STARTS)
    for it in range(iters):
        opt.zero_grad()
        batch = [starts[i] for i in torch.randperm(len(starts), generator=g)[:4]]
        loss = sum(unroll_error(collision, ref, s) for s in batch) / len(batch)
        loss = loss + SPECTRUM_WEIGHT * spectrum_error(collision, ref)
        loss.backward()
        opt.step()
        if it % 50 == 0:
            log.info("iter %3d/%d  loss %.3e", it, iters, loss.item())


def spectrum(u):
    """Shell-summed kinetic energy spectrum E(k), k = 0 .. n/2."""
    n = u.shape[-1]
    e = 0.5 * (torch.fft.fft2(u).abs() ** 2).sum(0) / n**4
    k = torch.fft.fftfreq(n, 1 / n, dtype=u.dtype)
    shell = torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2).round().long().clamp(max=n // 2)
    return torch.zeros(n // 2 + 1, dtype=u.dtype).index_add_(0, shell.flatten(), e.flatten())


def spectrum_error(collision, ref):
    """Mean squared log-spectrum mismatch along one unroll from snapshot 0."""
    sim = coarse_sim(collision, *ref[0])
    err, done = 0.0, 0
    for c in SPECTRUM_CHECKS:
        sim.run(EVERY * (c - done))
        done = c
        err = err + ((spectrum(sim.velocity)[1:] / spectrum(ref[c][1])[1:]).log() ** 2).mean()
    return err / len(SPECTRUM_CHECKS)


def evaluate(collision, ref):
    with torch.no_grad():
        short = math.sqrt(sum(float(unroll_error(collision, ref, s)) for s in STARTS) / len(STARTS))
        sim = coarse_sim(collision, *ref[0])
        energy = [1.0]
        for i in range(1, N_SNAP + 1):
            sim.run(EVERY)
            ratio = float((sim.velocity**2).sum() / (ref[i][1] ** 2).sum())
            energy.append(ratio)
            if not math.isfinite(ratio):
                break
        return short, energy, spectrum(sim.velocity)


train, test = reference(0), reference(1)
log.info("tau coarse %.5f, tau fine %.4f", TAU_C, TAU_F)

log.info("fit: Smagorinsky C_s")
cs = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
fit([cs], Smagorinsky(TAU_C, cs), train, 60, 1e-2)
log.info("fit: global rates (last-layer bias only)")
rates = LearnedRelaxation(TAU_C).double()
fit([rates.net[-1].bias], rates, train, 100, 3e-2)
log.info("fit: learned closure")
closure = LearnedRelaxation(TAU_C).double()
fit(list(closure.parameters()), closure, train, 200, 3e-3)

models = {
    "MRT (no model)": MRT(TAU_C),
    "Smagorinsky C_s = 0.1": Smagorinsky(TAU_C, 0.1),
    f"Smagorinsky fitted C_s = {abs(cs.item()):.3f}": Smagorinsky(TAU_C, cs.detach()),
    "MRT, fitted global rates": rates,
    "learned closure": closure,
}
ref_spec = spectrum(test[-1][1])
k_hi = NC // 4
ref_hi = float(ref_spec[k_hi:].sum() / ref_spec.sum())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=120)
t = [EVERY * i for i in range(N_SNAP + 1)]
print(f"\nheld-out seed; high-k energy fraction (k >= {k_hi}) of reference: {ref_hi:.4f}")
print(f"{'model':34s} short err  E/E_ref@800  high-k frac")
for (name, coll), color in zip(models.items(), ["k", "C1", "C3", "C0", "C2"], strict=True):
    log.info("evaluate: %s", name)
    short, energy, spec = evaluate(coll, test)
    hi = float(spec[k_hi:].sum() / spec.sum())
    final = f"{energy[-1]:.3f}" if len(energy) == N_SNAP + 1 else f"diverged @ {t[len(energy) - 1]}"
    print(f"{name:34s} {short:9.3f}  {final:>11s}  {hi:11.4f}")
    axes[0].plot(t[: len(energy)], energy, color=color, label=name)
    if len(energy) == N_SNAP + 1:
        axes[1].loglog(range(1, len(spec)), spec[1:], color=color, label=name)
ref_label = "filtered 128$^2$ reference"
axes[1].loglog(range(1, len(ref_spec)), ref_spec[1:], "k:", lw=2, label=ref_label)
axes[0].axhline(1.0, color="k", ls=":", lw=1)
axes[0].set_ylim(0.4, 1.3)
axes[0].set_xlabel("coarse time step")
axes[0].set_ylabel("kinetic energy / reference")
axes[0].set_title("Energy on a held-out flow (32$^2$)")
axes[1].set_xlabel("wavenumber $k$")
axes[1].set_ylabel("$E(k)$ at step 800")
axes[1].set_title("Spectrum")
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig("learned_closure.png")
log.info("wrote learned_closure.png")
