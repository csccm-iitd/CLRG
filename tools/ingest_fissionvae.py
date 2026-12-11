#!/usr/bin/env python3
"""FissionVAE / FedVAE / one-round CLRG communication curves (Wjjj-Q1): their FIDs are computed during training
(experiments/selection/fissionvae.py), so this reads the training logs into results/fissionvae.json instead of re-evaluating."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record import record
D = Path(__file__).resolve().parents[1] / "outputs/selection/fissionvae"
for run in sorted(p for p in D.iterdir() if (p / "log.jsonl").exists()):
    for line in (run / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        record("fissionvae", f"{run.name}/r{r['round']}", fid=r["fid"], kid=r["kid"], upload_mb=r["upload_MB_per_client"])
for tag in ("clrg", "clrg_pub100"):
    for f in sorted((D / tag).glob("*.json")):
        r = json.loads(f.read_text())
        record("fissionvae", f"{tag}/{f.stem}", fid=r["fid"], kid=r["kid"], upload_mb=r["upload_MB_per_client"], ae_floor_fid=r["ae_floor_fid"])
