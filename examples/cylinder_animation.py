"""Animate the wake of a cylinder (Schäfer-Turek 2D-2, Re = 100).

Writes ``cylinder_vorticity.gif`` and ``cylinder_speed.gif``. Runs on the fastest
available device.
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from lbmtorch.benchmarks import schaefer_turek_cylinder

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("cylinder_animation")
logging.getLogger("matplotlib").setLevel(logging.WARNING)

device = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)
D, U = 20, 0.05
sim, cylinder = schaefer_turek_cylinder(D, U, device=device)
transient, n_frames, steps_per_frame = 40_000, 120, 100  # ~9 shedding periods of ~1330 steps
solid = cylinder.solid.cpu().numpy()
solid[:, 0] = solid[:, -1] = True  # mask the wall rows in the plot too


def vorticity():
    u = sim.velocity.cpu()
    dv_dx = torch.gradient(u[1], dim=0)[0]
    du_dy = torch.gradient(u[0], dim=1)[0]
    w = (dv_dx - du_dy).numpy() * D / U  # non-dimensional, omega D / U
    return np.where(solid, np.nan, w).T  # transpose: x horizontal, y vertical


def speed():
    s = sim.velocity.cpu().norm(dim=0).numpy() / U  # |u| / U, zero on the walls
    return np.where(solid, np.nan, s).T


log.info("grid %dx%d  D %d  U %.2f  device %s", *sim.shape, D, U, device)
with torch.no_grad():
    log.info("warm-up: %d steps (transient shedding)", transient)
    sim.run(transient)
    log.info("frames: %d frames every %d steps", n_frames, steps_per_frame)
    w_frames, s_frames = [], []
    for k in range(n_frames):
        if k and k % 20 == 0:
            log.info("frame %d/%d", k, n_frames)
        sim.run(steps_per_frame)
        w_frames.append(vorticity())
        s_frames.append(speed())


def save(frames, name, title, label, **imshow_kw):
    log.info("writing %s (%d frames)", name, len(frames))
    fig, ax = plt.subplots(figsize=(11, 2.3), dpi=120)
    im = ax.imshow(frames[0], origin="lower", interpolation="bilinear", **imshow_kw)
    ax.set_axis_off()
    ax.set_title(f"Cylinder wake, Re = 100: {title}   ({device})", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label=label)
    fig.tight_layout()
    anim = FuncAnimation(fig, lambda i: im.set_data(frames[i]), frames=len(frames), interval=50)
    anim.save(name, writer=PillowWriter(fps=20))
    plt.close(fig)
    log.info("wrote %s", name)


save(
    w_frames, "cylinder_vorticity.gif", "vorticity", r"$\omega D/U$", cmap="RdBu_r", vmin=-4, vmax=4
)
save(s_frames, "cylinder_speed.gif", "speed", r"$|u|/U$", cmap="viridis", vmin=0, vmax=2)
