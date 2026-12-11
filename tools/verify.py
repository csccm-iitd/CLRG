#!/usr/bin/env python3
"""Check results/*.json against results/expected.json. A number passes if |value - expected| <= tol.
Default tol: 1% of |expected| with a floor of 0.01; expected.json may set "tol" per key.
  verify.py            compare and print a pass/fail summary (exit code 1 on any failure)
  verify.py --freeze   write expected.json from the current results (only after a reviewed regeneration)
"""
import json, sys
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
cur = {}
for f in sorted(RES.glob("*.json")):
    if f.name != "expected.json":
        cur.update({f"{f.stem}/{k}": v for k, v in json.loads(f.read_text()).items()})
E = RES / "expected.json"
if "--freeze" in sys.argv:
    E.write_text(json.dumps({k: {"value": v} for k, v in cur.items()}, indent=0, sort_keys=True) + "\n")
    print(f"froze {len(cur)} numbers"); sys.exit(0)
exp = json.loads(E.read_text()); bad, missing = [], []
for k, e in exp.items():
    if k not in cur:
        missing.append(k); continue
    tol = e.get("tol", max(0.01, abs(e["value"]) * 0.01))
    if abs(cur[k] - e["value"]) > tol:
        bad.append((k, e["value"], cur[k], tol))
for k, a, b, t in bad:
    print(f"FAIL {k}: expected {a}, got {b} (tol {t:.3f})")
for k in missing:
    print(f"MISSING {k}")
print(f"{len(exp) - len(bad) - len(missing)}/{len(exp)} numbers reproduced")
sys.exit(1 if bad or missing else 0)
