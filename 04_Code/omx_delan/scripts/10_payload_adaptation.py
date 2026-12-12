"""Payload adaptation: can a few seconds of data with an unknown 100 g payload fix the models?

Without adaptation every model has about 20 mm tracking error with the payload, because none
of them knows the extra gravity torque. Here each learned model is fine-tuned on ONE 8 s
excitation trajectory recorded with the payload, and then tracks all four paths (none of which
is in the adaptation data):

  * DeLaN, V(q) only:  only the potential-energy network is updated (the payload changes the
                       gravity torque, which is dV/dq); M(q) and friction stay fixed
  * DeLaN, all:        every DeLaN parameter is updated
  * MLPs:              the whole inverse network is updated (it has no separate gravity part)

The analytical model with the payload included is the best achievable reference.

    python scripts/10_payload_adaptation.py

Writes results/payload_adaptation.json, results/payload_adaptation.md, figures/fig14_payload_adaptation.png
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.control import SHAPE_LABEL, SHAPES, make_reference, metrics, track  # noqa: E402
from omx.data import flat, generate_split, load_split  # noqa: E402
from omx.evaluate import one_step, rmse  # noqa: E402
from omx.lagrangian import AnalyticalArm  # noqa: E402
from omx.nets import BlackBoxPair, data_stats, load_model, train_model  # noqa: E402
from omx.sim import ROOT, Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
plt = P.plt
P.setup()
SEEDS = [0, 1, 2]
PAYLOAD = 0.1          # kg
PERIOD = 3.5           # s, nominal speed
STEPS, LR = 1000, 5e-4 # fine-tuning

nominal = Arm()
arm_p = Arm(payload_mass=PAYLOAD)
stats = data_stats(flat(load_split("train")))   # same loss scaling as in the original training
print("recording payload data ...", flush=True)
adapt = flat(generate_split(arm_p, 1, 8.0, seed=10)[0])     # 8 s, used for fine-tuning
val = flat(generate_split(arm_p, 1, 8.0, seed=11)[0])       # 8 s, used to pick the best step
test_p = flat(generate_split(arm_p, 3, 8.0, seed=12)[0])    # 24 s, held-out one-step test
print(f"adaptation samples: {len(adapt['q'])}, validation: {len(val['q'])}, test: {len(test_p['q'])}")


def finetune(model, part, seed):
    """Copy of `model` with only `part` ("V" or "all") trainable, fine-tuned on the payload data."""
    model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in (model.net_V.parameters() if part == "V" else model.parameters()):
        p.requires_grad_(True)
    torch.manual_seed(seed)
    t0 = time.time()
    train_model(model, adapt, val, stats, steps=STEPS, lr=LR, seed=seed, eval_every=100)
    return model, time.time() - t0


VARIANTS = [  # name, colour, hatch
    ("Analytical (full)", P.STYLE["Analytical (full)"]["color"], ""),
    ("Analytical, payload known", P.STYLE["Analytical (full)"]["color"], "///"),
    ("Black-box MLP (10k)", P.STYLE["Black-box MLP (10k)"]["color"], ""),
    ("Black-box MLP (10k), adapted", P.STYLE["Black-box MLP (10k)"]["color"], "///"),
    ("Black-box MLP, adapted", P.STYLE["Black-box MLP"]["color"], "///"),
    ("DeLaN", P.STYLE["DeLaN"]["color"], ""),
    ("DeLaN, adapted V(q) only", P.STYLE["DeLaN"]["color"], "///"),
    ("DeLaN, adapted all", P.STYLE["DeLaN"]["color"], "xxx"),
]

models = {}   # seed -> name -> model
fit_time = {}
for seed in SEEDS:
    m = {}
    if seed == SEEDS[0]:
        m["Analytical (full)"] = AnalyticalArm(nominal.m).eval()
        m["Analytical, payload known"] = AnalyticalArm(arm_p.m).eval()
    for tag, name in (("mlps", "Black-box MLP (10k)"), ("mlp", "Black-box MLP")):
        fwd, inv = load_model(f"{tag}_forward", 50, seed), load_model(f"{tag}_inverse", 50, seed)
        if tag == "mlps":
            m[name] = BlackBoxPair(fwd, inv)
        inv_a, dt = finetune(inv, "all", seed)
        m[name + ", adapted"] = BlackBoxPair(fwd, inv_a)   # tracking uses the inverse network
        fit_time.setdefault(name + ", adapted", []).append(dt)
    delan = load_model("delan", 50, seed)
    m["DeLaN"] = delan
    for part, name in (("V", "DeLaN, adapted V(q) only"), ("all", "DeLaN, adapted all")):
        m[name], dt = finetune(delan, part, seed)
        fit_time.setdefault(name, []).append(dt)
    models[seed] = m
    print(f"seed {seed}: fine-tuning done", flush=True)

res = {"payload_kg": PAYLOAD, "adaptation_samples": int(len(adapt["q"])), "steps": STEPS, "lr": LR,
       "fit_seconds": {k: float(np.mean(v)) for k, v in fit_time.items()}, "one_step_tau_rmse": {}, "tracking": {}}

# one-step torque error on held-out payload data
for name, *_ in VARIANTS:
    res["one_step_tau_rmse"][name] = [rmse(one_step(models[s][name], test_p)[1])
                                      for s in SEEDS if name in models[s]]

# closed loop with the payload, all four paths
for shape in SHAPES:
    ref = make_reference(nominal, PERIOD, shape=shape)   # the reference does not know the payload
    res["tracking"][shape] = {}
    for name, *_ in VARIANTS:
        res["tracking"][shape][name] = [metrics(track(arm_p, models[s][name], ref), ref)
                                        for s in SEEDS if name in models[s]]
    print(f"{SHAPE_LABEL[shape]} done", flush=True)

(ROOT / "results" / "payload_adaptation.json").write_text(json.dumps(res, indent=1))


def fmt(v):
    return f"{v[0]:.3g}" if len(v) == 1 else f"{np.mean(v):.3g} ({min(v):.2g}-{max(v):.2g})"


L = [f"# Payload adaptation ({1000 * PAYLOAD:.0f} g, {res['adaptation_samples']} samples = 8 s of data, "
     f"{STEPS} fine-tuning steps)\n",
     "| Model | One-step torque RMSE, payload test (N m) | " + " | ".join(f"EE RMSE {SHAPE_LABEL[s]} (mm)" for s in SHAPES)
     + " | Fine-tuning time (s) |",
     "|---|---:|" + "---:|" * len(SHAPES) + "---:|"]
for name, *_ in VARIANTS:
    row = [name, fmt(res["one_step_tau_rmse"][name])]
    row += [fmt([x["ee_rmse_mm"] for x in res["tracking"][s][name]]) for s in SHAPES]
    row.append(f"{res['fit_seconds'][name]:.0f}" if name in res["fit_seconds"] else "-")
    L.append("| " + " | ".join(row) + " |")
(ROOT / "results" / "payload_adaptation.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ---- figure ------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4))
x = np.arange(len(SHAPES))
w = 0.8 / len(VARIANTS)
for k, (name, color, hatch) in enumerate(VARIANTS):
    vals = [[m_["ee_rmse_mm"] for m_ in res["tracking"][s][name]] for s in SHAPES]
    mean = np.array([np.mean(v) for v in vals])
    lo, hi = np.array([min(v) for v in vals]), np.array([max(v) for v in vals])
    xs = x + (k - (len(VARIANTS) - 1) / 2) * w
    ax.bar(xs, mean, w * 0.9, color=color, hatch=hatch, edgecolor="white", linewidth=0.5, label=name)
    ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=P.INK, elinewidth=0.8, capsize=1.5)
ax.set_yscale("log")
ax.set_xticks(x, [SHAPE_LABEL[s] for s in SHAPES])
ax.set_ylabel("end-effector RMSE (mm)")
ax.grid(axis="x", visible=False)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.set_title(f"Tracking with an unknown {1000 * PAYLOAD:.0f} g payload, before and after fine-tuning on 8 s of data "
             "(hatched = adapted)")
fig.tight_layout()
P.save(fig, "fig14_payload_adaptation")
