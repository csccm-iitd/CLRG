"""Per-draw mean/std for Table A11 (DP moments). Same runs/protocol as experiments/selection/dp_reference.py,
but records to the NEW group results/cr_dp_std.json (dp_reference.json is untouched).
std = np.std (ddof=0) across the independent noise draws, as printed by dp_reference.py;
for the non-private row (one run) the std is over the 25 bootstrapped 4-model subsets, ref has no std."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/selection"))
import dp_reference as D  # imports record, merge_stats, AE, ARMS (no side effects)
from record import record

for lab, runs in D.ARMS.items():
    runs = [r for r in runs if r.exists()]
    rows = [D.merge_stats(r, D.AE["d64"]) for r in runs]
    key = lab.strip()
    for m in ["ref", "end", "merge", "ret", "var"]:
        vals = [r[m][0] if isinstance(r[m], tuple) else r[m] for r in rows]
        record("cr_dp_std", key, **{f"{m}_mean": np.mean(vals)})
        if len(rows) > 1:
            record("cr_dp_std", key, **{f"{m}_std": np.std(vals), f"{m}_std_ddof1": np.std(vals, ddof=1)})
            record("cr_dp_std", key, **{f"{m}_draws": 0} ) if False else None
            for i, v in enumerate(vals): record("cr_dp_std", key, **{f"{m}_draw{i}": v})
        elif isinstance(rows[0][m], tuple):
            record("cr_dp_std", key, **{f"{m}_std": rows[0][m][1]})
    print(key, len(rows), flush=True)
ref = json.load(open(ROOT / "results/dp_reference.json"))
new = json.load(open(ROOT / "results/cr_dp_std.json"))
bad = [(k, v, new.get(k.replace('.', '_mean.')) ) for k, v in ref.items()]
for k, v in ref.items():
    lab, m = k.rsplit(".", 1)
    n = new[f"{lab}.{m}_mean"]
    print(f"{k:28s} ref={v:.6f} new={n:.6f} diff={n-v:.2e}")
