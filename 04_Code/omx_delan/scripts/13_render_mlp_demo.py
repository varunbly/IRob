"""MLP demo videos: the arm under computed-torque control with the same-size black-box MLP,
with DeLaN's path and error overlaid for comparison.

    python scripts/13_render_mlp_demo.py . figures/mlp_demo   (add "preview" for two still frames per path)
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
PREVIEW = len(sys.argv) > 3
sys.path.insert(0, str(REPO))
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402

from omx import plotting as P  # noqa: E402
from omx.control import SHAPE_LABEL, SHAPE_PLANE, make_reference, track  # noqa: E402
from omx.evaluate import get_models  # noqa: E402
from omx.sim import Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
plt = P.plt
P.setup()

MLP = "Black-box MLP (10k)"
CASES = [("figure8", 3.5, "Figure-8"), ("figure8", 1.8, "Figure-8, fast"), ("circle", 3.5, "Upright circle"),
         ("square", 3.5, "Rounded square"), ("horizontal_circle", 3.5, "Horizontal circle")]
STEP = 4  # every 4th 10 ms control step -> 25 frames per second, real time
W, H = 640, 480

arm = Arm()
models = get_models(arm)
OUT.mkdir(parents=True, exist_ok=True)

for shape, period, label in CASES:
    ref = make_reference(arm, period, shape=shape)
    run_m = track(arm, models[MLP], ref, n_periods=2)
    run_d = track(arm, models["DeLaN"], ref, n_periods=2)
    a, b = SHAPE_PLANE[shape]
    axname = "xyz"
    t = run_m["t"]
    err_m = 1e3 * np.linalg.norm(run_m["ee"] - run_m["ee_d"], axis=-1)
    err_d = 1e3 * np.linalg.norm(run_d["ee"] - run_d["ee_d"], axis=-1)
    settled = ref.settled(t)
    rmse_m = np.sqrt((err_m[settled] ** 2).mean())
    rmse_d = np.sqrt((err_d[settled] ** 2).mean())
    ymax = 1.15 * max(err_m[t > 0.3].max(), err_d[t > 0.3].max())
    ref_xy = 1e3 * run_m["ee_d"][:, [a, b]]
    lo, hi = ref_xy.min(0), ref_xy.max(0)
    pad = 0.12 * (hi - lo).max() + 8

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.7, 1], hspace=0.6, top=0.9)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    frames = []
    ks = range(0, len(t), STEP)
    if PREVIEW:
        ks = [len(t) // 3, len(t) - 1]
    for k in ks:
        arm.reset(run_m["q"][k])
        img = arm.render(W, H, "side")
        ax.clear()
        ax2.clear()
        ax.plot(ref_xy[:, 0], ref_xy[:, 1], color=P.INK, lw=5, alpha=0.16, label="target")
        ax.plot(1e3 * run_d["ee"][:k + 1, a], 1e3 * run_d["ee"][:k + 1, b], color=P.STYLE["DeLaN"]["color"],
                lw=1.6, label="DeLaN")
        ax.plot(1e3 * run_m["ee"][:k + 1, a], 1e3 * run_m["ee"][:k + 1, b], color=P.STYLE[MLP]["color"],
                lw=2.0, ls="-", label="MLP (10k)")
        ax.plot(1e3 * run_m["ee"][k, a], 1e3 * run_m["ee"][k, b], "o", color=P.STYLE[MLP]["color"], ms=8,
                mec=P.SURFACE, mew=1.5)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{axname[a]} (mm)")
        ax.set_ylabel(f"{axname[b]} (mm)")
        fig.suptitle(f"{label}: MLP (10k) controlling the arm    t = {t[k]:.1f} s", fontsize=10.5, fontweight="bold", y=0.985)
        ax.legend(loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.22))
        ax2.plot(t[:k + 1], err_d[:k + 1], color=P.STYLE["DeLaN"]["color"], lw=1.6)
        ax2.plot(t[:k + 1], err_m[:k + 1], color=P.STYLE[MLP]["color"], lw=2.0)
        ax2.set_xlim(0, t[-1])
        ax2.set_ylim(0, ymax)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("error (mm)")
        ax2.set_title(f"Distance from target   MLP {err_m[k]:.2f} mm   DeLaN {err_d[k]:.2f} mm", fontsize=10)
        ax2.text(0.99, 0.95, f"after 1st loop, RMS (seed 0):  MLP {rmse_m:.2f} mm   DeLaN {rmse_d:.2f} mm",
                 transform=ax2.transAxes, ha="right", va="top", fontsize=8, color=P.MUTED)
        fig.canvas.draw()
        plot = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(np.concatenate([img, plot[:H, :W]], axis=1))
    plt.close(fig)
    name = f"mlp_{shape}" + ("_fast" if period < 3 else "")
    if PREVIEW:
        for i, f in enumerate(frames):
            imageio.imwrite(OUT / f"{name}_preview{i}.png", f)
    else:
        tmp = OUT / f"{name}.tmp.mp4"
        imageio.mimsave(tmp, frames, fps=25, macro_block_size=None, quality=8)
        tmp.rename(OUT / f"{name}.mp4")
    print(name, f"MLP {rmse_m:.2f} mm, DeLaN {rmse_d:.2f} mm (seed 0)", len(frames), "frames", flush=True)
