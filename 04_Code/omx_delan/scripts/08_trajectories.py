"""Closed-loop tracking of four end-effector paths (figure-8, vertical circle, rounded square,
horizontal circle) at nominal and high speed, with every model, plus a diagnostic that explains
the tracking errors: the error of each model's feedforward torque along the reference.

    python scripts/08_trajectories.py

Writes results/trajectories.json, results/trajectories.md and figures fig11, fig12, fig13.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.control import (SHAPE_LABEL, SHAPE_PLANE, SHAPES, make_reference, metrics,  # noqa: E402
                         track)
from omx.data import flat, load_split  # noqa: E402
from omx.evaluate import T, get_models, rmse  # noqa: E402
from omx.sim import CTRL_DT, ROOT, Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
plt = P.plt
P.setup()
SEEDS = [0, 1, 2]
CASES = {"Nominal": 3.5, "Fast": 1.8}    # period of one loop of the path (s)
N_PERIODS = 4
order = P.MODEL_ORDER

arm = Arm()
train = flat(load_split("train"))
q_lo, q_hi = train["q"].min(0), train["q"].max(0)
v_max = np.abs(train["qd"]).max(0)
models = {s: get_models(arm, seed=s) for s in SEEDS}

res, runs, refs = {}, {}, {}
for shape in SHAPES:
    res[shape] = {}
    for case, period in CASES.items():
        ref = refs[(shape, case)] = make_reference(arm, period, shape=shape)
        t = np.arange(int(round(ref.duration(N_PERIODS) / CTRL_DT))) * CTRL_DT
        q_d, qd_d, qdd_d = ref(t)
        m = ref.settled(t)
        qs, qds, qdds = q_d[m], qd_d[m], qdd_d[m]
        # true torque along the reference (MuJoCo inverse dynamics, friction included)
        tau_true = np.array([arm.query(a, b, c)["tau_inverse"] for a, b, c in zip(qs, qds, qdds)])
        info = dict(
            period_s=period,
            peak_speed_over_training_max=(np.abs(qds).max(0) / v_max).round(2).tolist(),
            frac_position_outside_training=float((~((qs >= q_lo) & (qs <= q_hi)).all(-1)).mean()),
            frac_speed_outside_training=float((np.abs(qds) > v_max).any(-1).mean()),
            models={})
        for seed in SEEDS:
            for name in order:
                if name.startswith("Analytical") and seed != SEEDS[0]:
                    continue                    # the analytical models have no randomness
                model = models[seed][name]
                run = track(arm, model, ref, n_periods=N_PERIODS)
                met = metrics(run, ref)
                with torch.no_grad():
                    tau_hat = model.inverse(T(qs), T(qds), T(qdds)).detach().numpy()
                met["feedforward_tau_rmse"] = rmse(tau_hat - tau_true)
                info["models"].setdefault(name, []).append(met)
                if seed == SEEDS[0]:
                    runs[(shape, case, name)] = run
        res[shape][case] = info
        print(f"{SHAPE_LABEL[shape]:18s} {case:7s}  joints outside training position range: "
              f"{100 * info['frac_position_outside_training']:.0f} %", flush=True)
        for name, ms in info["models"].items():
            print(f"    {name:20s} EE RMSE {np.mean([x['ee_rmse_mm'] for x in ms]):8.2f} mm   "
                  f"feedforward torque RMSE {np.mean([x['feedforward_tau_rmse'] for x in ms]):.4f} N m",
                  flush=True)

(ROOT / "results" / "trajectories.json").write_text(json.dumps(res, indent=1))


# ---- table --------------------------------------------------------------------
def cell(ms, key, fmt):
    v = [x[key] for x in ms]
    return fmt.format(v[0]) if len(v) == 1 else fmt.format(np.mean(v)) + " (" + fmt.format(min(v)) + "-" + fmt.format(max(v)) + ")"


L = ["# Tracking of four paths\n",
     "Computed torque, KP = 49, KD = 14, 100 Hz, errors after the first loop. Learned models: mean of 3 seeds (min-max).\n"]
for case in CASES:
    L += [f"## {case} (period {CASES[case]} s)\n", "End-effector RMSE (mm)\n",
          "| Model | " + " | ".join(SHAPE_LABEL[s] for s in SHAPES) + " |",
          "|---|" + "---:|" * len(SHAPES)]
    for name in order:
        L.append(f"| {name} | " + " | ".join(cell(res[s][case]["models"][name], "ee_rmse_mm", "{:.3g}") for s in SHAPES) + " |")
    L += ["", "Feedforward torque RMSE along the reference (N m)\n",
          "| Model | " + " | ".join(SHAPE_LABEL[s] for s in SHAPES) + " |",
          "|---|" + "---:|" * len(SHAPES)]
    for name in order:
        L.append(f"| {name} | " + " | ".join(cell(res[s][case]["models"][name], "feedforward_tau_rmse", "{:.3g}") for s in SHAPES) + " |")
    L += ["", "Reference states outside the training data\n",
          "| | " + " | ".join(SHAPE_LABEL[s] for s in SHAPES) + " |", "|---|" + "---:|" * len(SHAPES),
          "| position outside training range | " + " | ".join(f"{100 * res[s][case]['frac_position_outside_training']:.0f} %" for s in SHAPES) + " |",
          "| speed above training maximum | " + " | ".join(f"{100 * res[s][case]['frac_speed_outside_training']:.0f} %" for s in SHAPES) + " |",
          ""]
(ROOT / "results" / "trajectories.md").write_text("\n".join(L))
print("\n".join(L))

# ---- fig11: paths at nominal speed ---------------------------------------------
fig, axes = plt.subplots(1, len(SHAPES), figsize=(14, 3.6))
axis_name = "xyz"
for ax, shape in zip(axes, SHAPES):
    i, j = SHAPE_PLANE[shape]
    r0 = runs[(shape, "Nominal", order[0])]
    m = refs[(shape, "Nominal")].settled(r0["t"])
    ax.plot(1e3 * r0["ee_d"][m, i], 1e3 * r0["ee_d"][m, j], color=P.INK, lw=5, alpha=0.15, label="reference")
    for name in order[1:]:                       # the URDF model leaves the plot
        r = runs[(shape, "Nominal", name)]
        ax.plot(1e3 * r["ee"][m, i], 1e3 * r["ee"][m, j], **{**P.line_kw(name), "lw": 1.3})
    ax.set_title(SHAPE_LABEL[shape])
    ax.set_xlabel(f"{axis_name[i]} (mm)")
    ax.set_ylabel(f"{axis_name[j]} (mm)")
    ax.set_aspect("equal")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.1))
fig.suptitle("End-effector paths, nominal speed (errors are below 1 mm, so the learned paths overlap the reference)",
             y=1.18, x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig11_trajectory_paths")

# ---- fig12: tracking error per path ----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
x = np.arange(len(SHAPES))
w = 0.8 / len(order)
for ax, case in zip(axes, CASES):
    for k, name in enumerate(order):
        vals = [[m_["ee_rmse_mm"] for m_ in res[s][case]["models"][name]] for s in SHAPES]
        mean = np.array([np.mean(v) for v in vals])
        lo, hi = np.array([min(v) for v in vals]), np.array([max(v) for v in vals])
        xs = x + (k - (len(order) - 1) / 2) * w
        ax.bar(xs, mean, w * 0.9, color=P.STYLE[name]["color"], label=name)
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=P.INK, elinewidth=0.8, capsize=1.5)
    ax.set_yscale("log")
    ax.set_xticks(x, [SHAPE_LABEL[s] for s in SHAPES])
    ax.set_title(f"{case} (period {CASES[case]} s)")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("end-effector RMSE (mm)")
axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle("Computed-torque tracking of four paths (learned models: mean of 3 seeds, bars = min to max)",
             y=1.03, x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig12_trajectory_errors")

# ---- fig13: tracking error follows the feedforward torque error --------------------
fig, ax = plt.subplots(figsize=(6, 4.2))
mk = {"figure8": "o", "circle": "s", "square": "D", "horizontal_circle": "^"}
for shape in SHAPES:
    for case in CASES:
        for name in order[1:]:
            ms = res[shape][case]["models"][name]
            ax.scatter([x_["feedforward_tau_rmse"] for x_ in ms], [x_["ee_rmse_mm"] for x_ in ms],
                       color=P.STYLE[name]["color"], marker=mk[shape], s=22 if case == "Nominal" else 40,
                       alpha=0.8, edgecolors="none")
for name in order[1:]:
    ax.scatter([], [], color=P.STYLE[name]["color"], label=name)
for shape in SHAPES:
    ax.scatter([], [], color=P.MUTED, marker=mk[shape], label=SHAPE_LABEL[shape])
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("feedforward torque RMSE along the reference (N m)")
ax.set_ylabel("end-effector RMSE (mm)")
ax.set_title("Tracking error follows the model error on the path")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
fig.tight_layout()
P.save(fig, "fig13_feedforward_vs_tracking")
