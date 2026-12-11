#!/usr/bin/env python3
"""Cross-scale check of the collapse law in the StyleGAN2 W-space runs (sg2w_models/*): for 4 members on identical noise,
rho_bar, the law (1+3 rho)/4 and the variance ratio of the weight average. Writes results/law_across.json."""
import itertools, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_eval import load_gen, avg_state  # noqa: E402
DEV = "cuda"
eps = torch.randn(4000, 512, generator=torch.Generator().manual_seed(4242)).to(DEV)
L, O = torch.zeros(4000, dtype=torch.long, device=DEV), torch.ones(4000, device=DEV)
for run, dom in (("sg2w_models/ffhq", "ffhq"), ("sg2w_models/cat", "cat"), ("sg2w_models/dog", "dog"), ("sg2w_models/wild", "wild"), ("sg2w_models/metfaces", "metfaces")):
    for arm in ("std", "resmlp", "clrg"):
        gs = [load_gen(ROOT / "outputs/selection" / run / arm / f"refdi_ds{i}" / "ckpt_final.pt", DEV)[0] for i in range(4)]
        avg = load_gen(ROOT / "outputs/selection" / run / arm / "refdi_ds0" / "ckpt_final.pt", DEV)[0]
        avg.load_state_dict(avg_state([{k: v.clone() for k, v in g.state_dict().items()} for g in gs]))
        with torch.no_grad():
            M = [(lambda x: (x - x.mean(0)).double())(g(eps, L, O)) for g in gs]
            A = (lambda x: (x - x.mean(0)).double())(avg(eps, L, O))
        v = float(np.mean([float(m.pow(2).mean()) for m in M]))
        rho = float(np.mean([float((a * b).mean() / (a.pow(2).mean() * b.pow(2).mean()).sqrt()) for a, b in itertools.combinations(M, 2)]))
        fun = sum(M) / 4
        rec = {"domain": dom, "arm": arm, "rho": rho, "law": (1 + 3 * rho) / 4, "fun": float(fun.pow(2).mean()) / v, "weight": float(A.pow(2).mean()) / v,
               "gap": float((A - fun).pow(2).mean().sqrt()) / v ** 0.5}
        record("law_across", f"{dom}/{arm}", rho=rec["rho"], law=rec["law"], weight=rec["weight"], gap=rec["gap"])
        print(json.dumps(rec), flush=True)
