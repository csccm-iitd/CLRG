"""Images for the explainer video: 4 cats from model 1, model 2 and the weight average of 4, for standard and CLRG
generators in the AFHQ-cat StyleGAN2 latent space (sg2w_models/cat); same noise everywhere. Writes video/assets/*.png."""
import os, sys
os.environ.setdefault("SG_MODEL", "afhqcat")
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))
from make_coupling_figure import panels  # noqa: E402
OUT = Path(__file__).resolve().parent / "assets"
eps = torch.randn(4, 512, generator=torch.Generator().manual_seed(11)).to("cuda")
for arm in ("std", "clrg"):
    for name, ims in zip(("m1", "m2", "avg"), panels(arm, eps)):
        for i, im in enumerate(ims):
            Image.fromarray((im * 255).round().clip(0, 255).astype("uint8")).resize((384, 384), Image.LANCZOS).save(OUT / f"{arm}_{name}_{i}.png")
print("wrote", len(list(OUT.glob("*.png"))), "images")
