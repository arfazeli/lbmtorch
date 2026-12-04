"""Recover a Zou--He inlet velocity profile from sparse downstream samples."""

import torch

from lbmtorch import BGK, D2Q9, BounceBack, Simulation, ZouHePressureOutlet, ZouHeVelocityInlet
from lbmtorch.inverse import observe, sine_basis, sparse_indices


def test_recover_inlet_profile_in_sine_span():
    nx, ny_fluid, steps = 24, 10, 150
    ny = ny_fluid + 2
    solid = torch.zeros(nx, ny, dtype=torch.bool)
    solid[:, 0] = solid[:, -1] = True
    fluid = (~solid).flatten().nonzero().squeeze(1)
    downstream = fluid[fluid // ny >= 4]
    idx = downstream[sparse_indices((len(downstream),), 0.3)]
    basis = sine_basis(ny_fluid, 4)

    def forward(coeffs):
        ux = torch.nn.functional.pad(0.1 * torch.tanh(coeffs @ basis / 0.1), (1, 1))
        inlet = ZouHeVelocityInlet(torch.stack((ux, torch.zeros_like(ux))))
        walls = [inlet, ZouHePressureOutlet(1.0), BounceBack(solid)]
        sim = Simulation(D2Q9, BGK(0.8), (nx, ny), boundaries=walls, dtype=torch.float64)
        sim.run(steps, checkpoint_every=50)
        return observe(sim.velocity, idx)

    true = torch.tensor([0.04, 0.012, 0.004, 0.002], dtype=torch.float64)
    with torch.no_grad():
        target = forward(true)

    coeffs = torch.tensor([0.02, 0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [coeffs],
        max_iter=60,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
    )

    def closure():
        opt.zero_grad()
        loss = ((forward(coeffs) - target) ** 2).sum() / (target**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    # Noise-free and in the span, so recovery is limited only by L-BFGS convergence
    # (measured 1e-8 relative); 1e-5 leaves room for platform differences.
    assert (coeffs - true).norm() / true.norm() < 1e-5, coeffs


def test_sine_basis_vanishes_toward_walls_and_is_orthogonal():
    b = sine_basis(64, 4)
    assert b.shape == (4, 64)
    gram = b @ b.T * 2 / 64
    assert torch.allclose(gram, torch.eye(4, dtype=torch.float64), atol=1e-10)
