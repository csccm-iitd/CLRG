"""T1/T2: record derived numbers into the NEW group results/cr_t1_derived.json via tools/record.py.
  (a) floor = sqrt(law) - gap and kept_sd = sqrt(weight) for every coupling_law.json entry (weight/fun are VARIANCE ratios,
      experiments/backbone/coupling_law.py; the floor bounds the kept standard deviation)
  (b) group shares from the logs of experiments/backbone/group_shares.py (own-group share, TV, min/real)
Usage: python experiments/camera_ready/t1_record_derived.py"""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "tools"))
from record import record  # noqa: E402

c = json.loads((ROOT / "results/coupling_law.json").read_text())
for name in sorted({k.rsplit(".", 1)[0] for k in c}):
    record("cr_t1_derived", name, floor=np.sqrt(c[f"{name}.law"]) - c[f"{name}.gap"], kept_sd=np.sqrt(c[f"{name}.weight"]),
           fun_sd=np.sqrt(c[f"{name}.fun"]))

ps = json.loads((ROOT / "results/priming_soup.json").read_text())
record("cr_t1_derived", "priming/b160", kept_sd=np.sqrt(ps["b160.weight"]), fun_sd=np.sqrt(ps["b160.fun"]))
for arm in ("released", "ours", "soup"):   # mean / sample std (ddof=1) over the 3 evaluation draws s1..s3 (same models, different sampling seed)
    v = [ps[f"{arm}.fid_s{i}"] for i in (1, 2, 3)]
    record("cr_t1_derived", f"priming/{arm}", fid_mean=np.mean(v), fid_std=np.std(v, ddof=1))

LOG = Path(__file__).resolve().parent / "logs"
for dom, n in (("cat", 4), ("dog", 4)):
    real = None
    for line in (LOG / f"group_shares_{dom}.log").read_text().splitlines():
        if line.startswith("real ("):
            real = np.array(json.loads(re.search(r"\[.*\]", line).group(0)))
        m = re.match(r"(\S+)\.npz\s+shares (\[.*?\])\s+TV ([\d.]+)\s+min/real ([\d.]+)", line)
        if m:
            sh = np.array(json.loads(m.group(2))); run = m.group(1)
            g = re.search(r"_c(\d)$", run)
            vals = dict(tv=float(m.group(3)), min_over_real=float(m.group(4)))
            if g:
                vals["own_share"] = sh[int(g.group(1))]
            record("cr_t1_derived", f"shares/{dom}/{run}", **vals)
