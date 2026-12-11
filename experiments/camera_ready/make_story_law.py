"""cr_story_law: one collapse-bagging law across scales; reads results/*.json only (no new numbers).
(a) kept variance of the WEIGHT average vs rho-bar, with the law (1+(k-1)rho)/k (function average); k inferred per point as
    k=(1-rho)/(law-rho) and checked to be an integer. (b) certified floor sqrt(law)-Delta/sigma vs kept standard deviation."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from style_cr import setup, tag, save, FULL, PAL, ROOT

J = lambda n: json.loads((ROOT / "results" / f"{n}.json").read_text())
LA, CL, SG, FR, PS, TL = (J(n) for n in ("law_across", "coupling_law", "sg2_indep", "floor_real", "priming_soup", "theorem_law"))
DOM = ["ffhq", "cat", "dog", "wild", "metfaces"]
# each point: (rho, law, weight, gap or None, floor or None)
def pt(d, p, **kw): return (d[f"{p}.rho"], d[f"{p}.law"], d[f"{p}.weight"], d.get(f"{p}.gap"), d.get(f"{p}.floor"))
fam = {
 "std": ("Standard generators, trained apart", PAL["standard"], "o",
         [pt(LA, f"{d}/std") for d in DOM] + [(TL["CIFAR/std MLP independent-init/k4.rho"], TL["CIFAR/std MLP independent-init/k4.pred"],
                                                  TL["CIFAR/std MLP independent-init/k4.wmeas"], None, None)]),
 "sg2": ("Public StyleGAN2 generators", PAL["standard"], "X", [
         (SG[f"group/{g}.rho"], SG[f"group/{g}.law"], SG[f"group/{g}.weight"], FR[f"{g}.gap"], FR[f"{g}.floor"]) for g in ("AB", "AD", "ADCE")]),
 "ft": ("Fine-tunes of one parent (Drifting-B, 133M)", PAL["orange"], "^", [pt(CL, f"ordinary-{r}") for r in ("iid4", "niid4", "dog4")]),
 "soup": ("Priming soup (Drifting-B)", PAL["pink"], "P", [pt(PS, "b160")]),
 "tan": ("Tangent updates (133M)", PAL["green"], "D", [pt(CL, f"tangent-{r}") for r in ("iid4", "iid8", "niid4")]),
 "clrg": ("CLRG", PAL["clrg"], "s", [pt(LA, f"{d}/clrg") for d in DOM] + [(TL["CIFAR/CLRG (ours)/k4.rho"], TL["CIFAR/CLRG (ours)/k4.pred"],
                                                                         TL["CIFAR/CLRG (ours)/k4.wmeas"], None, None)]),
}
setup(); plt.rcParams.update({"savefig.bbox": "standard", "savefig.pad_inches": 0})  # exact 7.0 in width
fig = plt.figure(figsize=(FULL, 3.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.28, left=0.065, right=0.993, top=0.93, bottom=0.30)
a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
r = np.linspace(0, 1, 200)
ks = {}
for k, ls in ((8, ":"), (4, "-")):
    a.plot(r, (1 + (k - 1) * r) / k, ls, color=PAL["black"], lw=0.9, zorder=1)
for k in (2, 4, 8):
    a.text(0.19, (1 + (k - 1) * 0.19) / k + (-0.03 if k == 8 else 0.025), rf"$k={k}$", fontsize=8.5, ha="center", va="top" if k == 8 else "bottom", zorder=4)
a.plot(r, (1 + r) / 2, "--", color=PAL["grey"], lw=0.9, zorder=1)
handles, minslack = [], 1.0
ins = a.inset_axes([0.47, 0.17, 0.50, 0.36]); ins.grid(True, lw=0.3)
for k in (2, 4, 8):
    ins.plot(r, (1 + (k - 1) * r) / k, ":" if k == 8 else ("--" if k == 2 else "-"), color=PAL["black"] if k != 2 else PAL["grey"], lw=0.8, zorder=1)
for key, (name, col, mk, pts) in fam.items():
    for rho, law, w, gap, fl in pts:
        k = (1 - rho) / (law - rho); assert abs(k - round(k)) < 0.08, (key, rho, law, k)
        for ax_ in (a, ins):
            ax_.plot([rho, rho], [w, law], color=col, lw=0.5, alpha=0.6, zorder=2)
    for ax_, sz in ((a, 20), (ins, 16)):
        h = ax_.scatter([p[0] for p in pts], [p[2] for p in pts], s=sz, marker=mk, color=col, edgecolor="white", linewidth=0.4, zorder=3, label=name)
    handles.append(h)
    bp = [(max(p[4] if p[4] is not None else np.sqrt(p[1]) - p[3], 0), np.sqrt(p[2])) for p in pts if p[3] is not None]
    if bp:
        b.scatter(*zip(*bp), s=20, marker=mk, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        minslack = min(minslack, min(y - x for x, y in bp))
ins.set_xlim(0.86, 1.0); ins.set_ylim(0.9, 1.02); ins.tick_params(labelsize=8.5, length=2)
ins.set_xticks([0.9, 0.95, 1.0]); ins.set_yticks([0.9, 0.95]); ins.spines[["top", "right"]].set_visible(True)
_, cons = a.indicate_inset_zoom(ins, edgecolor=PAL["grey"], lw=0.5)
for c_ in cons: c_.set_visible(False)
a.set_xlim(-0.04, 1.04); a.set_ylim(-0.04, 1.06)
a.set_xlabel(r"Mean pairwise correlation $\bar\rho$"); a.set_ylabel(r"Variance kept by the weight average")
b.plot([0, 1.05], [0, 1.05], color=PAL["black"], lw=0.9, zorder=1)
b.set_xlim(-0.04, 1.04); b.set_ylim(-0.04, 1.06)
b.set_xlabel(r"Certified floor $\sqrt{\mathrm{law}}-\Delta/\sigma$"); b.set_ylabel(r"Std.\ dev.\ kept by the weight average")
tag(a, "a"); tag(b, "b")
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, columnspacing=1.2, handletextpad=0.3, bbox_to_anchor=(0.5, 0.0))
save(fig, "cr_story_law")
print("min (kept sd - floor) over points with a gap:", round(minslack, 4))
