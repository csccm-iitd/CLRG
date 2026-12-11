"""Sub-group proxy for the "exact unlearning by subtraction" result: luminance of the decoded AFHQ-cat W codes.
Decodes the first N (default 24000) training W codes with the frozen StyleGAN2-ADA AFHQ-cat synthesis network and stores the mean
luminance (0.299R+0.587G+0.114B, images in [0,1]) of the central 50% crop -> outputs/camera_ready/new_results/unlearn_cat/lum_train.npy
(float32 [N]); same for the first 2000 held-out codes -> lum_test.npy.  Usage: CUDA_VISIBLE_DEVICES=1 python cr_new_unlearn_attr.py [N]
"""
import os, sys
os.environ["SG_MODEL"] = "afhqcat"
import numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "selection"))
from stylegan_latents import decode, OUT as AE  # noqa: E402
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
O = ROOT / "outputs/camera_ready/new_results/unlearn_cat"; O.mkdir(parents=True, exist_ok=True)
WL = torch.tensor([0.299, 0.587, 0.114])[None, :, None, None]


def lum(img):   # img [b,3,H,W] in [0,1] -> mean luminance of the central 50% crop
    H, W = img.shape[-2:]
    return (img[:, :, H // 4: 3 * H // 4, W // 4: 3 * W // 4] * WL).sum(1).mean((1, 2))


for split, n in (("test", 2000), ("train", N)):
    z = torch.from_numpy(np.load(AE / f"{split}_latents.npy")[:n]).float()
    out = []
    for i in range(0, n, 256):
        out.append(lum(decode(z[i:i + 256], bs=64)))
        if i % 4096 == 0:
            print(split, i, flush=True)
    np.save(O / f"lum_{split}.npy", torch.cat(out).numpy().astype(np.float32))
    print("wrote", O / f"lum_{split}.npy", flush=True)
