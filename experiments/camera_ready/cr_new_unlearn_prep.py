"""Client partition for the "exact unlearning by subtraction" result. Reads unlearn_cat/lum_train.npy (luminance of the decoded first
N training W codes, cr_new_unlearn_attr.py). Dark cats = luminance below the 15th percentile (threshold saved in partition.json).
Client 3 owns all dark-cat codes; clients 0..2 own the thirds i:3 of the remaining codes. Writes unlearn_cat/idx_client{0..3}.npy
(training indices, the --train-idx format of merge_mmd_train.py) and partition.json."""
import json
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[2] / "outputs/camera_ready/new_results/unlearn_cat"
lum = np.load(O / "lum_train.npy"); thr = float(np.percentile(lum, 15))
dark = np.where(lum < thr)[0]; rest = np.where(lum >= thr)[0]
idx = [rest[i::3] for i in range(3)] + [dark]
for i, ix in enumerate(idx):
    np.save(O / f"idx_client{i}.npy", ix.astype(np.int64))
info = dict(n_decoded=int(len(lum)), threshold=thr, sizes=[int(len(ix)) for ix in idx],
            test_dark_share=float((np.load(O / "lum_test.npy") < thr).mean()))
(O / "partition.json").write_text(json.dumps(info, indent=1)); print(info)
