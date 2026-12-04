"""Bounce-back link scatter against a per-link reference, and wall-velocity gradients."""

import torch

from lbmtorch import BGK, D2Q9, BounceBack, Simulation


def reference(solid, u_w, f_post, f_stream, lat):
    # Ladd's rule written one link at a time, straight from the BounceBack docstring.
    out = f_stream.clone()
    nx, ny = solid.shape
    rho = f_post.sum(0)
    for q in range(lat.Q):
        cx, cy = lat.shifts[q]
        for x in range(nx):
            for y in range(ny):
                xs, ys = (x + cx) % nx, (y + cy) % ny
                if solid[xs, ys]:
                    cu = cx * u_w[0, xs, ys] + cy * u_w[1, xs, ys]
                    out[lat.opp_idx[q], x, y] = (
                        f_post[q, x, y] - 2 * lat.w[q] * rho[x, y] * cu / lat.cs2
                    )
    return out


def test_matches_per_link_reference_on_random_mask():
    lat = D2Q9.to("cpu", torch.float64)
    g = torch.Generator().manual_seed(0)
    solid = torch.rand(9, 7, generator=g) < 0.3
    u_w = 0.05 * torch.randn(2, 9, 7, generator=g, dtype=torch.float64)
    f_post = torch.rand(9, 9, 7, generator=g, dtype=torch.float64)
    f_stream = torch.rand(9, 9, 7, generator=g, dtype=torch.float64)
    got = BounceBack(solid, u_w)(f_post, f_stream, lat)
    assert torch.allclose(got, reference(solid, u_w, f_post, f_stream, lat), atol=1e-14)


def test_gradcheck_wall_velocity():
    n = 6
    solid = torch.zeros(n, n, dtype=torch.bool)
    solid[0, :] = solid[-1, :] = solid[:, 0] = solid[:, -1] = True

    def loss(lid):
        u_w = torch.zeros(2, n, n, dtype=torch.float64)
        u_w = u_w.index_put((torch.tensor(0), torch.arange(n), torch.tensor(n - 1)), lid)
        walls = [BounceBack(solid, u_w)]
        sim = Simulation(D2Q9, BGK(0.8), (n, n), walls, dtype=torch.float64)
        sim.run(3)
        return (sim.velocity**2).sum()

    lid = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(loss, (lid,), eps=1e-6, atol=1e-8)
