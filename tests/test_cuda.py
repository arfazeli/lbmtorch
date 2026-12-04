"""CUDA checks: device-agnostic solver, the fused Triton step, gradients on the GPU.

Skipped without CUDA. Run on a CUDA machine with ``python3 -m pytest -q tests/test_cuda.py``.
"""

import importlib.util

import pytest
import torch

from lbmtorch import (
    BGK,
    D2Q9,
    BounceBack,
    Simulation,
    ZouHePressureOutlet,
    ZouHeVelocityInlet,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def channel(nx=48, ny=20):
    solid = torch.zeros(nx, ny, dtype=torch.bool)
    solid[:, 0] = solid[:, -1] = True
    solid[12:16, 7:12] = True  # obstacle
    return solid


def cavity(device, dtype, n=32):
    solid = torch.zeros(n, n, dtype=torch.bool)
    solid[0, :] = solid[-1, :] = solid[:, 0] = solid[:, -1] = True
    wall_u = torch.zeros(2, n, n, dtype=dtype)
    wall_u[0, :, -1] = 0.05
    return Simulation(
        D2Q9, BGK(0.8), (n, n), [BounceBack(solid, wall_u)], device=device, dtype=dtype
    )


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-5)])
def test_cavity_cuda_matches_cpu(dtype, tol):
    out = []
    for device in ("cpu", "cuda"):
        sim = cavity(device, dtype)
        with torch.no_grad():
            sim.run(200)
        out.append(sim.velocity.cpu())
    assert (out[0] - out[1]).abs().max() < tol


def test_zou_he_channel_cuda_matches_cpu():
    solid = channel()
    nx, ny = solid.shape
    inlet = torch.zeros(2, ny, dtype=torch.float64)
    inlet[0, 1:-1] = 0.03
    out = []
    for device in ("cpu", "cuda"):
        walls = [ZouHeVelocityInlet(inlet), ZouHePressureOutlet(1.0), BounceBack(solid)]
        sim = Simulation(D2Q9, BGK(0.7), (nx, ny), walls, device=device, dtype=torch.float64)
        with torch.no_grad():
            sim.run(200)
        out.append(sim.velocity.cpu())
    assert (out[0] - out[1]).abs().max() < 1e-12


def test_gradcheck_tau_on_cuda():
    solid = channel(12, 8)

    def loss(tau):
        walls = [BounceBack(solid)]
        force = torch.tensor([1e-4, 0.0], dtype=torch.float64)
        sim = Simulation(
            D2Q9, BGK(tau), solid.shape, walls, force=force, device="cuda", dtype=torch.float64
        )
        sim.run(5)
        return (sim.velocity**2).sum()

    tau = torch.tensor(0.8, dtype=torch.float64, device="cuda", requires_grad=True)
    assert torch.autograd.gradcheck(loss, (tau,), eps=1e-6, atol=1e-8)


needs_triton = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs triton")


@needs_triton
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 1e-5)])
@pytest.mark.parametrize("with_walls", [False, True])
def test_fused_step_matches_simulation(dtype, tol, with_walls):
    from lbmtorch.fused import bgk_step

    solid = channel() if with_walls else None
    nx, ny = channel().shape
    g = torch.Generator().manual_seed(0)
    u0 = 0.05 * torch.randn(2, nx, ny, generator=g, dtype=torch.float64)
    walls = [BounceBack(solid)] if with_walls else []
    sim = Simulation(D2Q9, BGK(0.7), (nx, ny), walls, u0=u0, device="cuda", dtype=dtype)
    with torch.no_grad():
        ref = sim.advance(sim.f, 100)
    got = bgk_step(sim.f, 0.7, 100, solid)
    fluid = torch.ones(nx, ny, dtype=torch.bool) if solid is None else ~solid
    fluid = fluid.cuda()
    # omega is passed to Triton as a float32 scalar, so float64 agrees to ~1e-11, not 1e-16.
    assert (got[:, fluid] - ref[:, fluid]).abs().max() < tol


@needs_triton
def test_fused_step_conserves_mass_with_walls():
    from lbmtorch.fused import bgk_step

    solid = channel()
    g = torch.Generator().manual_seed(1)
    u0 = 0.05 * torch.randn(2, *solid.shape, generator=g, dtype=torch.float64)
    sim = Simulation(D2Q9, BGK(0.6), solid.shape, u0=u0, device="cuda", dtype=torch.float64)
    f = bgk_step(sim.f, 0.6, 500, solid)
    fluid = ~solid.cuda()
    mass0 = sim.f[:, fluid].sum()
    assert torch.isclose(f[:, fluid].sum(), mass0, rtol=1e-12)
