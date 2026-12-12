"""Feedback-gain sweep: how much does each controller rely on its model?

Computed torque  tau = model.inverse(q, qd, qdd_d + KD ed + KP e)  with KP = w^2, KD = 2 w
(critically damped error dynamics with natural frequency w). Strong feedback hides model errors;
with weak (compliant, safer) feedback the tracking error is set by the model. The sweep runs the
figure-8 at nominal and fast speed for w = 10, 7 (the default), 4, 2, 1 rad/s. It also measures the
time of one inverse-dynamics call (one control step) for each model.

DeLaN + stick-slip friction is included if scripts/11_stick_slip_friction.py has trained it.

    python scripts/12_gain_sweep.py

Writes results/gain_sweep.json, results/gain_sweep.md and figures/fig15_gain_sweep.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.control import make_reference, metrics, track  # noqa: E402
from omx.evaluate import get_models  # noqa: E402
from omx.nets import WEIGHT_DIR, load_model, run_name  # noqa: E402
from omx.sim import ROOT, Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
plt = P.plt
P.setup()
SEEDS = [0, 1, 2]
OMEGAS = [10.0, 7.0, 4.0, 2.0, 1.0]     # rad/s
CASES = {"Nominal": 3.5, "Fast": 1.8}
SF = "DeLaN + stick-slip friction"

arm = Arm()
models = {s: get_models(arm, seed=s) for s in SEEDS}
has_sf = all((WEIGHT_DIR / f"{run_name('delansf', 50, s)}.pt").exists() for s in SEEDS)
if has_sf:
    for s in SEEDS:
        models[s][SF] = load_model("delansf", 50, s)
order = list(P.MODEL_ORDER) + ([SF] if has_sf else [])
print("models:", ", ".join(order), flush=True)

# ---- time per control step (one inverse-dynamics call, batch of one) ------------------
x = torch.zeros(1, 4)
timing = {}
for name in order:
    model = models[0][name]
    for _ in range(20):
        model.inverse(x, x, x)
    t0 = time.perf_counter()
    for _ in range(300):
        model.inverse(x, x, x)
    timing[name] = 1e3 * (time.perf_counter() - t0) / 300
print("ms per inverse-dynamics call:", {k: round(v, 3) for k, v in timing.items()}, flush=True)

# ---- gain sweep ------------------------------------------------------------------------
res = {"omegas": OMEGAS, "timing_ms": timing, "cases": {}}
for case, period in CASES.items():
    ref = make_reference(arm, period)
    res["cases"][case] = {}
    for w in OMEGAS:
        kp, kd = w * w, 2 * w
        out = {}
        for s in SEEDS:
            for name in order:
                if name.startswith("Analytical") and s != SEEDS[0]:
                    continue
                m = metrics(track(arm, models[s][name], ref, kp=kp, kd=kd), ref)
                out.setdefault(name, []).append(m)
        res["cases"][case][str(w)] = out
        print(f"{case:7s} w = {w:4.1f} rad/s:  " + "  ".join(
            f"{n.replace('Black-box ', '')}: {np.mean([m['ee_rmse_mm'] for m in out[n]]):.3g}" for n in order), flush=True)
(ROOT / "results" / "gain_sweep.json").write_text(json.dumps(res, indent=1))

# ---- table -------------------------------------------------------------------------------
L = ["# Feedback-gain sweep (figure-8)\n",
     "KP = w^2, KD = 2 w. End-effector RMSE in mm after the first loop; learned models: mean of 3 seeds.\n"]
for case in CASES:
    L += [f"## {case} (period {CASES[case]} s)\n",
          "| Model | " + " | ".join(f"w = {w:g}" for w in OMEGAS) + " |", "|---|" + "---:|" * len(OMEGAS)]
    for name in order:
        L.append(f"| {name} | " + " | ".join(
            f"{np.mean([m['ee_rmse_mm'] for m in res['cases'][case][str(w)][name]]):.3g}" for w in OMEGAS) + " |")
    L.append("")
L += ["## Time per control step (one inverse-dynamics call, CPU, one thread)\n", "| Model | ms |", "|---|---:|"]
L += [f"| {k} | {v:.3f} |" for k, v in timing.items()]
(ROOT / "results" / "gain_sweep.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ---- figure ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
for ax, case in zip(axes, CASES):
    for name in order:
        vals = np.array([[m["ee_rmse_mm"] for m in res["cases"][case][str(w)][name]] for w in OMEGAS])
        if vals.shape[1] > 1:
            ax.fill_between(OMEGAS, vals.min(1), vals.max(1), color=P.STYLE[name]["color"], alpha=0.12, lw=0)
        ax.plot(OMEGAS, vals.mean(1), **P.line_kw(name, markers=True))
    ax.axvline(7.0, color=P.MUTED, lw=1, ls=":")
    ax.annotate("default gains", (7.0, 1), xycoords=("data", "axes fraction"), xytext=(3, -12),
                textcoords="offset points", fontsize=8, color=P.MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(OMEGAS, [f"{w:g}" for w in OMEGAS])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_xlabel("feedback natural frequency w (rad/s)  ->  weaker feedback")
    ax.set_title(f"Figure-8, {case.lower()} (period {CASES[case]} s)")
axes[0].set_ylabel("end-effector RMSE (mm)")
axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle("Tracking error as the feedback gains are reduced (KP = w^2, KD = 2w)",
             y=1.03, x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig15_gain_sweep")
