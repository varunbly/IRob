"""DeLaN with a stick-slip friction law ("DeLaN + stick-slip friction", DeLaNSF).

Plain DeLaN's smooth friction F_c tanh(qd / 0.02) cannot represent MuJoCo's stick-slip
friction, which is why a free-form MLP beats it one step ahead with plenty of data. In the
data, MuJoCo's friction torque is exactly  clip(a qd_i + b qdd_i, -F_c, F_c)  per joint (soft
constraint). DeLaNSF learns this law (a, b, D, F_c >= 0 per joint) together with M(q) and V(q),
with exactly the same recipe as DeLaN (10,000 steps, same data sizes and seeds).

    python scripts/11_stick_slip_friction.py                # train what is missing, then evaluate (~30 min)
    python scripts/11_stick_slip_friction.py --sizes 50     # full data only, 3 seeds (~8 min)
    python scripts/11_stick_slip_friction.py --eval-only    # evaluate the weights that exist

Writes weights/delansf_*.pt, results/stick_slip_friction.json, results/stick_slip_friction.md,
figures/fig16_stick_slip_friction.png
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.control import make_reference, metrics, track  # noqa: E402
from omx.data import flat, load_split  # noqa: E402
from omx.evaluate import T, one_step, rmse, rollout, rollout_windows  # noqa: E402
from omx.lagrangian import AnalyticalArm, DeLaNSF  # noqa: E402
from omx.nets import WEIGHT_DIR, data_stats, load_blackbox, load_model, run_name, save_model, train_model  # noqa: E402
from omx.sim import ROOT, Arm  # noqa: E402

SF = "DeLaN + stick-slip friction"
SEEDS = [0, 1, 2]
ALL_SIZES = [1, 5, 15, 50]


def train_job(job):
    n_traj, seed, steps = job
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train, val = flat(load_split("train"), n_traj), flat(load_split("val"))
    stats = data_stats(train)
    meta = dict(kind="delansf", n_traj=n_traj, n_samples=int(train["q"].shape[0]), seed=seed, stats=stats,
                m_scale=float(np.mean(stats["tau"]) / np.mean(stats["qdd"])), v_scale=float(np.mean(stats["tau"])))
    model = DeLaNSF(m_scale=meta["m_scale"], v_scale=meta["v_scale"])
    t0 = time.time()
    best, hist = train_model(model, train, val, stats, steps=steps, seed=seed)
    meta.update(val_loss=best, train_seconds=round(time.time() - t0, 1), history=hist, steps=steps,
                n_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    name = run_name("delansf", n_traj, seed)
    save_model(model, name, meta)
    return f"{name:20s} val {best:.5f}  {meta['train_seconds']:6.1f} s  {meta['n_params']} params"


def have(n, s):
    return (WEIGHT_DIR / f"{run_name('delansf', n, s)}.pt").exists()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=ALL_SIZES, help="training trajectories")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)

    # ---------------------------------------------------------------- training
    if not args.eval_only:
        jobs = [(n, s, args.steps) for n in args.sizes for s in SEEDS if not have(n, s)]
        print(f"training {len(jobs)} networks", flush=True)
        if jobs:
            with Pool(args.procs) as pool:
                for line in pool.imap_unordered(train_job, jobs):
                    print(line, flush=True)

    sizes = [n for n in ALL_SIZES if all(have(n, s) for s in SEEDS)]
    assert 50 in sizes, "need delansf weights for 50 trajectories and seeds 0, 1, 2"
    print("evaluating sizes", sizes, flush=True)

    plt = P.plt
    P.setup()
    arm = Arm()
    train_all, test, fast = load_split("train"), load_split("test"), load_split("test_fast")
    v_max = np.abs(flat(train_all)["qd"]).max(0)
    ff = flat(fast)
    out_mask = (np.abs(ff["qd"]) > v_max).any(-1)
    SETS = {"test": flat(test), "outside": {k: v[out_mask] for k, v in ff.items()}}

    def learned(n, s):
        return {"Black-box MLP (10k)": load_blackbox(n, s, small=True),
                "DeLaN": load_model("delan", n, s), SF: load_model("delansf", n, s)}

    NAMES = ["Black-box MLP (10k)", "DeLaN", SF]
    res = {"one_step": {}, "rollout_2s": {}, "tracking": {}, "sizes": sizes}

    # ---- one-step errors for every size and seed
    for n in sizes:
        for s in SEEDS:
            for name, model in learned(n, s).items():
                for sname, d in SETS.items():
                    e_fwd, e_inv = one_step(model, d)
                    res["one_step"].setdefault(name, {}).setdefault(str(n), {}).setdefault(sname, []).append(
                        dict(tau=rmse(e_inv), qdd=rmse(e_fwd)))
    full = AnalyticalArm(arm.m).eval()
    res["one_step_analytical"] = {}
    for sname, d in SETS.items():
        e_fwd, e_inv = one_step(full, d)
        res["one_step_analytical"][sname] = dict(tau=rmse(e_inv), qdd=rmse(e_fwd))
    print("one-step done", flush=True)

    # ---- rollouts and closed loop, full data
    windows = {sname: rollout_windows(data, 200) for sname, data in (("test", test), ("fast", fast))}
    refs = {"Figure-8": make_reference(arm, 3.5), "Figure-8 fast": make_reference(arm, 1.8),
            "Square": make_reference(arm, 3.5, shape="square")}
    for s in SEEDS:
        for name, model in learned(50, s).items():
            for sname, (q0, qd0, tau, q_true, _) in windows.items():
                q_hat, _, alive = rollout(model, q0, qd0, tau)
                res["rollout_2s"].setdefault(name, {}).setdefault(sname, []).append(
                    rmse(q_hat[:, 200] - q_true[:, 200]))
            for case, ref in refs.items():
                res["tracking"].setdefault(name, {}).setdefault(case, []).append(
                    metrics(track(arm, model, ref), ref)["ee_rmse_mm"])
    res["tracking_analytical"] = {case: metrics(track(arm, full, ref), ref)["ee_rmse_mm"] for case, ref in refs.items()}
    print("rollouts and tracking done", flush=True)

    # ---- friction: the law in the data, and what the models learned
    v = test["valid"].reshape(-1)
    get = lambda k: test[k].reshape(-1, 4)[v]
    qd_t, qdd_t, fric_true = get("qd"), get("qdd"), -get("fric")     # friction torque in the tau equation
    law = []
    for j in range(4):                                  # fit f = a qd + b qdd on the sticking samples
        b_ = np.abs(fric_true[:, j]) < 0.995 * np.abs(fric_true[:, j]).max()
        X = np.c_[qd_t[b_, j], qdd_t[b_, j]]
        coef = np.linalg.lstsq(X, fric_true[b_, j], rcond=None)[0]
        pred = X @ coef
        r2 = 1 - ((fric_true[b_, j] - pred) ** 2).sum() / ((fric_true[b_, j] - fric_true[b_, j].mean()) ** 2).sum()
        law.append(dict(a=float(coef[0]), b=float(coef[1]), r2=float(r2), stick_fraction=float(b_.mean())))
    res["friction_law_in_data"] = law
    sf_models = [load_model("delansf", 50, s) for s in SEEDS]
    res["friction_learned"] = [dict(a=m.stick_a.detach().tolist(), b=m.stick_b.detach().tolist(),
                                    F_c=m.coulomb.detach().tolist(), D=m.viscous.detach().tolist()) for m in sf_models]
    delan0 = load_model("delan", 50, 0)
    with torch.no_grad():
        f_delan = delan0.friction(T(qd_t)).numpy()
        f_sf = sf_models[0].friction_sf(T(qd_t), T(qdd_t)).numpy()
    res["friction_rmse"] = {"DeLaN (tanh)": rmse(f_delan - fric_true), SF: rmse(f_sf - fric_true)}
    (ROOT / "results" / "stick_slip_friction.json").write_text(json.dumps(res, indent=1))

    # ---------------------------------------------------------------- tables
    def med(x):
        return float(np.median(x))

    L = ["# DeLaN with a stick-slip friction law\n", "Median of 3 seeds (tracking: mean).\n",
         "## Friction law\n",
         "In the sticking samples MuJoCo's friction torque is f = a qd + b qdd (least squares on the test set):\n",
         "| Joint | sticking samples | a (data) | b (data) | R^2 | a (learned, mean) | b (learned, mean) | F_c (learned) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for j in range(4):
        la = np.mean([fl["a"][j] for fl in res["friction_learned"]])
        lb = np.mean([fl["b"][j] for fl in res["friction_learned"]])
        lc = np.mean([fl["F_c"][j] for fl in res["friction_learned"]])
        L.append(f"| {j + 1} | {100 * law[j]['stick_fraction']:.1f} % | {law[j]['a']:.1f} | {law[j]['b']:.3f} | "
                 f"{law[j]['r2']:.4f} | {la:.1f} | {lb:.3f} | {lc:.4f} |")
    L += ["", "Friction torque against MuJoCo's, test set, seed 0 (N m RMSE): "
          + ", ".join(f"{k} {val:.4f}" for k, val in res["friction_rmse"].items()) + "\n",
          "## One-step torque RMSE (N m)\n",
          "| Model | " + " | ".join(f"{n * 800:,} samples" for n in sizes) + " | beyond training speed (40,000) |",
          "|---|" + "---:|" * (len(sizes) + 1)]
    for name in NAMES:
        row = [f"{med([e['tau'] for e in res['one_step'][name][str(n)]['test']]):.4f}" for n in sizes]
        row.append(f"{med([e['tau'] for e in res['one_step'][name]['50']['outside']]):.4f}")
        L.append(f"| {name} | " + " | ".join(row) + " |")
    a = res["one_step_analytical"]
    L.append("| Analytical (full) | " + " | ".join(f"{a['test']['tau']:.4f}" for _ in sizes) + f" | {a['outside']['tau']:.4f} |")
    L += ["", "## One-step acceleration RMSE, 40,000 samples (rad/s^2)\n",
          "| Model | test | beyond training speed |", "|---|---:|---:|"]
    for name in NAMES:
        L.append(f"| {name} | {med([e['qdd'] for e in res['one_step'][name]['50']['test']]):.3f} | "
                 f"{med([e['qdd'] for e in res['one_step'][name]['50']['outside']]):.3f} |")
    L.append(f"| Analytical (full) | {a['test']['qdd']:.3f} | {a['outside']['qdd']:.3f} |")
    L += ["", "## Rollout RMSE at 2 s (rad) and tracking RMSE (mm), 40,000 samples\n",
          "| Model | rollout, test | rollout, fast | " + " | ".join(f"tracking, {c}" for c in refs) + " |",
          "|---|---:|---:|" + "---:|" * len(refs)]
    for name in NAMES:
        L.append(f"| {name} | {med(res['rollout_2s'][name]['test']):.3f} | {med(res['rollout_2s'][name]['fast']):.3f} | "
                 + " | ".join(f"{np.mean(res['tracking'][name][c]):.3g}" for c in refs) + " |")
    L.append("| Analytical (full) | - | - | " + " | ".join(f"{res['tracking_analytical'][c]:.3g}" for c in refs) + " |")
    (ROOT / "results" / "stick_slip_friction.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    ax = axes[0]
    j = 1                                                # joint 2
    idx = np.flatnonzero(np.abs(qd_t[:, j]) < 0.05)
    ax.plot(qd_t[idx, j], fric_true[idx, j], "o", ms=3, color=P.STYLE["MuJoCo"]["color"], alpha=0.35, label="MuJoCo")
    ax.plot(qd_t[idx, j], f_delan[idx, j], ".", ms=3, color=P.STYLE["DeLaN"]["color"], alpha=0.7, label="DeLaN (tanh)")
    ax.plot(qd_t[idx, j], f_sf[idx, j], ".", ms=3, color=P.STYLE[SF]["color"], alpha=0.7, label=SF)
    ax.set_xlabel("joint 2 velocity (rad/s)")
    ax.set_ylabel("friction torque (N m)")
    ax.set_title("Friction near zero velocity, joint 2")
    ax.legend(markerscale=3, fontsize=8)

    ax = axes[1]
    ns = [n * 800 for n in sizes]
    for name in NAMES:
        vals = np.array([[e["tau"] for e in res["one_step"][name][str(n)]["test"]] for n in sizes])
        ax.fill_between(ns, vals.min(1), vals.max(1), color=P.STYLE[name]["color"], alpha=0.12, lw=0)
        ax.plot(ns, np.median(vals, 1), **P.line_kw(name, markers=True))
    ax.axhline(a["test"]["tau"], **P.line_kw("Analytical (full)"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("training samples")
    ax.set_ylabel("torque RMSE, test (N m)")
    ax.set_title("One-step torque error")
    ax.legend(fontsize=8)

    ax = axes[2]
    cases = list(refs)
    x = np.arange(len(cases))
    names = ["Analytical (full)"] + NAMES
    w = 0.8 / len(names)
    for k, name in enumerate(names):
        if name == "Analytical (full)":
            mean = np.array([res["tracking_analytical"][c] for c in cases])
            lo = hi = mean
        else:
            vals = [res["tracking"][name][c] for c in cases]
            mean = np.array([np.mean(v_) for v_ in vals])
            lo, hi = np.array([min(v_) for v_ in vals]), np.array([max(v_) for v_ in vals])
        xs = x + (k - (len(names) - 1) / 2) * w
        ax.bar(xs, mean, w * 0.9, color=P.STYLE[name]["color"], label=name)
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=P.INK, elinewidth=0.8, capsize=1.5)
    ax.set_yscale("log")
    ax.set_xticks(x, cases)
    ax.set_ylabel("end-effector RMSE (mm)")
    ax.set_title("Computed-torque tracking")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7)
    fig.suptitle("DeLaN with a learned stick-slip friction law, f = clip(a qd + b qdd, F_c)",
                 y=1.03, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    P.save(fig, "fig16_stick_slip_friction")
