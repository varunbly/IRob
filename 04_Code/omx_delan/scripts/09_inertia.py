"""How well does DeLaN learn the configuration-dependent part of the inertia matrix?

The rotor armature (0.1 kg m^2 per joint) is about 95 % of the diagonal of M(q), so the
relative error of the full M(q) hides the error of the part that depends on q. This script
subtracts the armature and compares the link part  M(q) - diag(armature)  with MuJoCo.

    python scripts/09_inertia.py

Writes results/inertia.json and figures/fig07b_inertia_without_armature.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.data import flat, load_split  # noqa: E402
from omx.evaluate import T  # noqa: E402
from omx.nets import load_model  # noqa: E402
from omx.sim import ROOT, Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
plt = P.plt
P.setup()
SIZES, SEEDS = [1, 5, 15, 50], [0, 1, 2]

arm = Arm()
test = flat(load_split("test"))
q = test["q"][::4][:3000]
M_true = np.array([arm.query(qi)["M"] for qi in q])
A = np.diag(arm.m.dof_armature)
link_true = M_true - A


def rel(a, b):
    return float((np.linalg.norm(a - b, axis=(1, 2)) / np.linalg.norm(b, axis=(1, 2))).mean())


res = {"n_states": int(len(q)), "armature": arm.m.dof_armature.tolist(), "sizes": {}}
M_hat = {}
for n in SIZES:
    rows = []
    for s in SEEDS:
        with torch.no_grad():
            Mh = load_model("delan", n, s).mass_matrix(T(q)).numpy()
        if n == 50:
            M_hat[s] = Mh
        rows.append(dict(full_rel_err=rel(Mh, M_true), link_rel_err=rel(Mh - A, link_true)))
    res["sizes"][str(n)] = rows
    print(f"{n * 800:6d} samples: full M error {100 * np.median([r['full_rel_err'] for r in rows]):5.1f} %   "
          f"link part error {100 * np.median([r['link_rel_err'] for r in rows]):5.1f} %")

d_true = link_true.diagonal(axis1=1, axis2=2).mean(0)
d_hat = np.array([(M_hat[s] - A).diagonal(axis1=1, axis2=2).mean(0) for s in SEEDS])
res["link_diag_mean_true"] = d_true.tolist()
res["link_diag_mean_learned_per_seed"] = d_hat.tolist()
res["link_diag_rel_err_per_joint"] = ((d_hat.mean(0) - d_true) / d_true).tolist()
(ROOT / "results" / "inertia.json").write_text(json.dumps(res, indent=1))
print("link-part diagonal, mean over states (kg m^2):")
for j in range(4):
    print(f"  joint {j + 1}: MuJoCo {d_true[j]:.4f}   DeLaN {d_hat[:, j].mean():.4f}   "
          f"error {100 * (d_hat[:, j].mean() - d_true[j]) / d_true[j]:+.0f} %")

# ---- figure ------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
c = P.STYLE["DeLaN"]["color"]
ax = axes[0]
iu = np.triu_indices(4)
lt, lh = link_true[:, iu[0], iu[1]], (M_hat[0] - A)[:, iu[0], iu[1]]
diag = iu[0] == iu[1]
ax.plot(lt[:, diag].ravel(), lh[:, diag].ravel(), ".", ms=2, color=c, rasterized=True, label="diagonal")
ax.plot(lt[:, ~diag].ravel(), lh[:, ~diag].ravel(), ".", ms=2, color="#9ec5f4", rasterized=True, label="off-diagonal")
lim = [min(lt.min(), lh.min()) - 0.001, max(lt.max(), lh.max()) + 0.001]
ax.plot(lim, lim, color=P.INK, lw=1)
ax.set_xlabel("MuJoCo  M - armature  (kg m$^2$)")
ax.set_ylabel("DeLaN  M - armature  (kg m$^2$)")
ax.set_title("Link part of M(q), seed 0")
ax.legend(markerscale=5)

ax = axes[1]
x = np.arange(4)
ax.bar(x - 0.18, d_true, 0.34, color=P.STYLE["MuJoCo"]["color"], label="MuJoCo")
ax.bar(x + 0.18, d_hat.mean(0), 0.34, color=c, label="DeLaN (mean of 3 seeds)")
ax.set_xticks(x, [f"Joint {j + 1}" for j in x])
ax.set_ylabel("mean diagonal entry (kg m$^2$)")
ax.set_title("Link part of the diagonal")
ax.grid(axis="x", visible=False)
ax.legend()

ax = axes[2]
ns = [n * 800 for n in SIZES]
for key, label, kw in (("full_rel_err", "full M(q)", dict(color=c, ls="--")),
                       ("link_rel_err", "link part, M - armature", dict(color=c, ls="-"))):
    v = np.array([[r[key] for r in res["sizes"][str(n)]] for n in SIZES]) * 100
    ax.fill_between(ns, v.min(1), v.max(1), color=c, alpha=0.12, lw=0)
    ax.plot(ns, np.median(v, 1), marker="o", label=label, **kw)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(ns, [f"{n:,}" for n in ns])
ax.minorticks_off()
ax.set_xlabel("training samples")
ax.set_ylabel("relative error (%)")
ax.set_title("Inertia error against data")
ax.legend()
fig.suptitle("DeLaN's inertia matrix with the rotor armature removed (3,000 test states)",
             y=1.04, x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig07b_inertia_without_armature")
