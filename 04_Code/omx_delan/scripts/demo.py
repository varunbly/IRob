"""Live demonstration: loads the trained weights (no training) and runs, in under a minute,

  1. a 2 s rollout of every model against MuJoCo from a test state, and
  2. computed-torque tracking of one path with every model.

    python scripts/demo.py                                   # figure-8, nominal speed
    python scripts/demo.py --shape square --period 1.8       # rounded square, fast
    python scripts/demo.py --shape circle --payload 0.1      # vertical circle, unknown 100 g payload
    MUJOCO_GL=glfw python scripts/demo.py --viewer           # also replay DeLaN's run in the MuJoCo viewer
    python scripts/demo.py --shape square --video            # also save a video of DeLaN's run

Shapes: figure8, circle, square, horizontal_circle. Figures go to figures/demo_*.png.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.control import SHAPE_LABEL, SHAPE_PLANE, SHAPES, make_reference, metrics, track  # noqa: E402
from omx.data import load_split  # noqa: E402
from omx.evaluate import get_models, rollout, rollout_windows  # noqa: E402
from omx.sim import CTRL_DT, Arm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shape", default="figure8", choices=list(SHAPES))
ap.add_argument("--period", type=float, default=3.5, help="seconds per loop (3.5 nominal, 1.8 fast)")
ap.add_argument("--payload", type=float, default=0.0, help="unknown payload in kg")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--window", type=int, default=3, help="which test window to roll out")
ap.add_argument("--viewer", action="store_true", help="replay DeLaN's tracking run in the MuJoCo viewer")
ap.add_argument("--video", action="store_true", help="save figures/demo_<shape>.mp4 of DeLaN's tracking run")
ap.add_argument("--model", default="DeLaN", help="model shown in the video / viewer")
args = ap.parse_args()

torch.set_default_dtype(torch.float64)
plt = P.plt
P.setup()
order = P.MODEL_ORDER
arm = Arm()
models = get_models(arm, seed=args.seed)

# ---- 1. rollout against MuJoCo -------------------------------------------------------
q0, qd0, tau, q_true, _ = rollout_windows(load_split("test"), 200)
w = args.window
print(f"\n2 s rollout from test window {w}, joint-position RMSE (rad)")
print(f"  {'model':22s} {'0.5 s':>8s} {'1 s':>8s} {'2 s':>8s}")
roll = {}
for name in order:
    q_hat, _, alive = rollout(models[name], q0[w:w + 1], qd0[w:w + 1], tau[w:w + 1])
    roll[name] = q_hat[0]
    e = np.sqrt(((q_hat[0] - q_true[w]) ** 2).mean(-1))
    note = "" if alive[0] else "  (diverged)"
    print(f"  {name:22s} {e[50]:8.4f} {e[100]:8.4f} {e[200]:8.4f}{note}")

t = np.arange(201) * CTRL_DT
fig, axes = plt.subplots(1, 4, figsize=(13, 2.9), sharex=True)
for j, ax in enumerate(axes):
    ax.plot(t, q_true[w, :, j], **P.line_kw("MuJoCo"))
    for name in order[1:]:
        ax.plot(t, roll[name][:, j], **P.line_kw(name))
    ax.set_title(f"Joint {j + 1}")
    ax.set_xlabel("time (s)")
axes[0].set_ylabel("angle (rad)")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
P.save(fig, "demo_rollout")

# ---- 2. closed-loop tracking -------------------------------------------------------------
ref = make_reference(arm, args.period, shape=args.shape)
plant = Arm(payload_mass=args.payload) if args.payload > 0 else arm
print(f"\nComputed-torque tracking: {SHAPE_LABEL[args.shape]}, period {args.period} s, "
      f"payload {1000 * args.payload:.0f} g (unknown to the models)")
print(f"  {'model':22s} {'EE RMSE (mm)':>13s} {'EE max (mm)':>12s} {'RMS torque (N m)':>17s}")
runs = {}
for name in order:
    runs[name] = run = track(plant, models[name], ref, n_periods=3)
    m = metrics(run, ref)
    print(f"  {name:22s} {m['ee_rmse_mm']:13.3f} {m['ee_max_mm']:12.3f} {m['torque_rms']:17.3f}")

i, j = SHAPE_PLANE[args.shape]
axn = "xyz"
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
r0 = runs[order[0]]
s = ref.settled(r0["t"])
axes[0].plot(1e3 * r0["ee_d"][s, i], 1e3 * r0["ee_d"][s, j], color=P.INK, lw=5, alpha=0.15, label="reference")
for name in order[1:]:
    axes[0].plot(1e3 * runs[name]["ee"][s, i], 1e3 * runs[name]["ee"][s, j], **{**P.line_kw(name), "lw": 1.3})
axes[0].set_aspect("equal")
axes[0].set_xlabel(f"{axn[i]} (mm)")
axes[0].set_ylabel(f"{axn[j]} (mm)")
axes[0].set_title("End-effector path")
for name in order[1:]:
    e = 1e3 * np.linalg.norm(runs[name]["ee"] - runs[name]["ee_d"], axis=-1)
    axes[1].plot(r0["t"], e, **{**P.line_kw(name), "lw": 1.3})
axes[1].set_yscale("log")
axes[1].set_xlabel("time (s)")
axes[1].set_ylabel("end-effector error (mm)")
axes[1].set_title("Tracking error")
axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle(f"{SHAPE_LABEL[args.shape]}, period {args.period} s, payload {1000 * args.payload:.0f} g",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "demo_tracking")

# ---- optional: video ----------------------------------------------------------------------
if args.video:
    import imageio
    run = runs[args.model]
    frames = []
    fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=100)
    ee_d = run["ee_d"]
    pad = 15
    lims_x = (1e3 * ee_d[:, i].min() - pad, 1e3 * ee_d[:, i].max() + pad)
    lims_y = (1e3 * ee_d[:, j].min() - pad, 1e3 * ee_d[:, j].max() + pad)
    for k in range(0, len(run["t"]), 4):            # every 4th control step = 25 frames per second
        plant.reset(run["q"][k])
        img = plant.render(480, 360, "side")
        ax.clear()
        ax.plot(1e3 * ee_d[:, i], 1e3 * ee_d[:, j], color=P.INK, lw=4, alpha=0.18, label="reference")
        ax.plot(1e3 * run["ee"][:k + 1, i], 1e3 * run["ee"][:k + 1, j], **P.line_kw(args.model))
        ax.plot(1e3 * run["ee"][k, i], 1e3 * run["ee"][k, j], "o", color=P.STYLE[args.model]["color"], ms=8)
        ax.set_xlim(*lims_x)
        ax.set_ylim(*lims_y)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{axn[i]} (mm)")
        ax.set_ylabel(f"{axn[j]} (mm)")
        ax.set_title(f"{SHAPE_LABEL[args.shape]}, t = {run['t'][k]:.1f} s", fontsize=10)
        ax.legend(loc="upper right", fontsize=7)
        fig.tight_layout()
        fig.canvas.draw()
        plot = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(np.concatenate([img, plot[: img.shape[0], : 480]], axis=1))
    plt.close(fig)
    out = P.FIG_DIR / f"demo_{args.shape}.mp4"
    imageio.mimsave(out, frames, fps=25, macro_block_size=None)
    print(f"saved {out.relative_to(P.FIG_DIR.parent)} ({len(frames)} frames)")

# ---- optional: replay in the MuJoCo viewer --------------------------------------------------
if args.viewer:
    try:
        import mujoco
        import mujoco.viewer
        run = runs[args.model]
        with mujoco.viewer.launch_passive(plant.m, plant.d) as v:
            for _ in range(2):
                for q in run["q"]:
                    plant.d.qpos[:] = q
                    mujoco.mj_forward(plant.m, plant.d)
                    v.sync()
                    time.sleep(CTRL_DT)
                    if not v.is_running():
                        break
    except Exception as exc:   # no display, or MUJOCO_GL not set to glfw
        print("viewer could not start:", exc)
        print("show figures/demo_tracking.png or figures/demo_delan.mp4 instead")
