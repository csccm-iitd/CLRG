"""Decode the Drift-B contributor latents (cr_contrib_sample.sh) into tiles for cr_appx_drift_contributors. Run from the repo root."""
import sys; from pathlib import Path; import numpy as np; from PIL import Image
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / "experiments" / "backbone")); from decode_latents import decode
O = ROOT / "outputs/camera_ready/contrib"; out = {}; rows = []
for lab, own in ((281, "own_cat"), (207, "own_dog"), (291, "own_wild")):
    row = []
    for n in ("pre", own, "c3_coef1", "c3_coef05"):
        z = np.load(O / f"{n}.npz"); im = decode(z["z"].astype(np.float32)[z["y"] == lab][:4]); out[f"{n}_{lab}"] = im
        row.append(np.concatenate(list(im), 1)); row.append(np.full((im.shape[1], 12, 3), 255, np.uint8))
    rows.append(np.concatenate(row, 1))
np.savez(O / "tiles.npz", **out)
Image.fromarray(np.concatenate(rows, 0)).resize((np.concatenate(rows, 0).shape[1] // 3, np.concatenate(rows, 0).shape[0] // 3)).save(O / "sheet.png")
print({k: v.shape for k, v in out.items()})
