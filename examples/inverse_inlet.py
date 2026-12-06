"""Recover an unknown inlet velocity profile from sparse downstream velocity samples.

A walled channel is driven by a skewed inlet profile through a Zou--He velocity inlet. We
observe the velocity at 30% of the nodes downstream of x = 4 after 200 steps, with 0.5%
noise, and fit the inlet as four sine modes with L-BFGS. The right panel shows why the mode
count is small: the singular values of the sensor Jacobian fall about threefold per mode,
because viscosity smooths short wavelengths before they reach the sensors.
Writes ``inverse_inlet.png``.
"""

import logging

import matplotlib.pyplot as plt
import torch

from lbmtorch import BGK, D2Q9, BounceBack, Simulation, ZouHePressureOutlet, ZouHeVelocityInlet
from lbmtorch.inverse import observe, sine_basis, sparse_indices

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("inverse_inlet")

nx, ny_fluid, steps, n_modes, umax = 32, 12, 200, 4, 0.1
ny = ny_fluid + 2
solid = torch.zeros(nx, ny, dtype=torch.bool)
solid[:, 0] = solid[:, -1] = True
fluid = (~solid).flatten().nonzero().squeeze(1)
downstream = fluid[fluid // ny >= 4]
idx = downstream[sparse_indices((len(downstream),), 0.3)]

y = (torch.arange(ny_fluid, dtype=torch.float64) + 0.5) / ny_fluid
true = 0.16 * y * (1 - y) * (1 + 0.8 * (y - 0.5))  # skewed, not in the sine span


def forward(profile):
    ux = torch.cat((profile.new_zeros(1), profile, profile.new_zeros(1)))
    inlet = ZouHeVelocityInlet(torch.stack((ux, torch.zeros_like(ux))))
    walls = [inlet, ZouHePressureOutlet(1.0), BounceBack(solid)]
    sim = Simulation(D2Q9, BGK(0.8), (nx, ny), boundaries=walls, dtype=torch.float64)
    sim.run(steps, checkpoint_every=50)
    return sim.velocity


def profile(coeffs, basis):
    # tanh keeps |u| < umax, so no line-search step can push the inlet past low Mach.
    return umax * torch.tanh(coeffs @ basis / umax)


torch.manual_seed(0)
basis = sine_basis(ny_fluid, n_modes)
log.info("synthetic data: true profile, %d sensors, 0.5%% noise", len(idx))
with torch.no_grad():
    target = observe(forward(true), idx)
    target = target + 0.005 * target.abs().max() * torch.randn_like(target)

coeffs = torch.zeros(n_modes, dtype=torch.float64)
coeffs[0] = 0.02
coeffs.requires_grad_(True)
start = profile(coeffs, basis).detach()
opt = torch.optim.LBFGS(
    [coeffs],
    max_iter=100,
    line_search_fn="strong_wolfe",
    tolerance_grad=1e-12,
    tolerance_change=1e-15,
)


n_eval = 0


def closure():
    global n_eval
    opt.zero_grad()
    loss = ((observe(forward(profile(coeffs, basis)), idx) - target) ** 2).sum()
    loss = loss / (target**2).sum()
    loss.backward()
    n_eval += 1
    if n_eval % 10 == 1:
        log.info("eval %3d  loss %.3e", n_eval, loss.item())
    return loss


log.info("fit: %d sine modes with L-BFGS", n_modes)
opt.step(closure)
fit = profile(coeffs, basis).detach()
err = ((fit - true).norm() / true.norm()).item()
print(f"inlet profile relative L2 error {err:.2e} from {len(idx)} noisy samples")

log.info("sensor Jacobian over 8 modes")
wide = sine_basis(ny_fluid, 8)
jac = torch.autograd.functional.jacobian(
    lambda c: observe(forward(profile(c, wide)), idx).flatten(),
    torch.cat((coeffs.detach(), torch.zeros(4, dtype=torch.float64))),
)
sv = torch.linalg.svdvals(jac)
print("sensor-Jacobian singular values / largest:", (sv / sv[0]).numpy().round(5))

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), dpi=120)
a.plot(true, y, "k-", lw=2, label="true")
a.plot(start, y, ":", color="0.5", label="initial guess")
a.plot(fit, y, "o", ms=4, label=f"recovered ({n_modes} modes)")
a.set_xlabel("$u_x$ at inlet")
a.set_ylabel("$y / H$")
a.set_title(f"Inlet inversion, error {100 * err:.1f}%")
a.legend()
b.semilogy(range(1, len(sv) + 1), sv / sv[0], "o-")
b.axvline(n_modes + 0.5, color="k", ls="--", lw=0.8)
b.set_xlabel("sine mode")
b.set_ylabel("singular value / largest")
b.set_title("What the sensors can see")
fig.tight_layout()
fig.savefig("inverse_inlet.png")
log.info("wrote inverse_inlet.png")
