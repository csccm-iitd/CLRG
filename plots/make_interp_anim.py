"""Project-page animations: walk the weights from model 1 to model 2, theta(a) = (1-a) theta_1 + a theta_2, same noise.

cats : AFHQ-cat StyleGAN2 W-space generators (sg2w_models/cat, members 0 and 1). Row 1 standard MLPs (collapse at a = 1/2),
       row 2 CLRG (unchanged). Decoded by the frozen AFHQ-cat StyleGAN2.
sg2  : row 1 two public StyleGAN2 FFHQ-256 generators trained independently (ffhq256, ffhq140k-paper256-ada), all G_ema
       weights interpolated; row 2 CLRG in that StyleGAN2's W space, frozen decoder.
Writes outputs/figures/anim/{name}.webp (lossless colour) and .gif, plus a 5-frame static strip .png (a = 0, .25, .5, .75, 1).
Usage: SG_MODEL=afhqcat make_interp_anim.py cats | make_interp_anim.py sg2
"""
import copy
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

from style import ROOT

sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(ROOT / "experiments" / "selection"))
from merge_eval import load_gen  # noqa: E402

DEV = "cuda"
OUT = ROOT / "outputs" / "figures" / "anim"
STEPS, NS, PX, PAD = 25, 4, 192, 6                    # frames per sweep, samples per row, tile size, gap
BLUE, RED = (0, 114, 178), (213, 94, 0)


def lerp(sds, a):
    return {k: ((1 - a) * sds[0][k].float() + a * sds[1][k].float()) if sds[0][k].is_floating_point() else sds[0][k]
            for k in sds[0]}


def rows_cats():
    from stylegan_latents import decode
    eps = torch.randn(NS, 512, generator=torch.Generator().manual_seed(11)).to(DEV)
    arms = []
    for arm in ("std", "clrg"):
        gs = [load_gen(ROOT / f"outputs/selection/sg2w_models/cat/{arm}/refdi_ds{i}/ckpt_final.pt", DEV)[0] for i in (0, 1)]
        arms.append((copy.deepcopy(gs[0]), [{k: v.clone() for k, v in g.state_dict().items()} for g in gs]))

    def frame(a):
        out = []
        for g, sds in arms:
            g.load_state_dict(lerp(sds, a))
            with torch.no_grad():
                w = g(eps, torch.zeros(NS, dtype=torch.long, device=DEV), torch.ones(NS, device=DEV))
            out.append(decode(w))
        return out
    return frame, [RED, BLUE]


def rows_sg2():
    """Row 1: two public StyleGAN2 FFHQ generators, all weights interpolated. Row 2: two CLRG generators in that StyleGAN2's
    W space (sg2w_models/ffhq, members 0 and 1): only CLRG's weights are interpolated; the decoder stays frozen."""
    from sg2_indep_merge import load, NAMES
    from stylegan_latents import decode
    G = [load(NAMES[k]) for k in ("A", "B")]; g = copy.deepcopy(G[0])
    sds = [{k: v.clone() for k, v in x.state_dict().items()} for x in G]
    z = torch.randn(NS, 512, generator=torch.Generator().manual_seed(3)).to(DEV)
    cs = [load_gen(ROOT / f"outputs/selection/sg2w_models/ffhq/clrg/refdi_ds{i}/ckpt_final.pt", DEV)[0] for i in (0, 1)]
    c = copy.deepcopy(cs[0]); cds = [{k: v.clone() for k, v in x.state_dict().items()} for x in cs]
    eps = torch.randn(NS, 512, generator=torch.Generator().manual_seed(11)).to(DEV)

    def frame(a):
        g.load_state_dict(lerp(sds, a)); c.load_state_dict(lerp(cds, a))
        with torch.no_grad():
            x = ((g(z, None, truncation_psi=1, noise_mode="const") + 1) / 2).clamp(0, 1).cpu()
            w = c(eps, torch.zeros(NS, dtype=torch.long, device=DEV), torch.ones(NS, device=DEV))
        return [x, decode(w)]
    return frame, [RED, BLUE]


def compose(rows, a, colors):
    W = NS * PX + (NS - 1) * PAD + 2 * PAD; H = len(rows) * (PX + PAD) + PAD + 22
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    for r, x in enumerate(rows):
        for j in range(NS):
            t = (x[j].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            im.paste(Image.fromarray(t).resize((PX, PX), Image.LANCZOS), (PAD + j * (PX + PAD), PAD + r * (PX + PAD)))
    y = H - 14; x0, x1 = PAD + 30, W - PAD - 30                       # progress bar: model 1 -> model 2
    d.line([(x0, y), (x1, y)], fill=(170, 170, 170), width=3)
    xm = x0 + a * (x1 - x0); c = colors[0] if abs(a - 0.5) < 0.26 else (60, 60, 60)
    d.ellipse([xm - 7, y - 7, xm + 7, y + 7], fill=c)
    d.text((PAD, y - 6), "1", fill=(60, 60, 60)); d.text((W - PAD - 8, y - 6), "2", fill=(60, 60, 60))
    return im


def main():
    name = sys.argv[1]
    frame, colors = {"cats": rows_cats, "sg2": rows_sg2}[name]()
    al = list(np.linspace(0, 1, STEPS)); al = al + al[::-1][1:-1]          # ping-pong
    frames = [compose(frame(float(a)), float(a), colors) for a in al]
    OUT.mkdir(parents=True, exist_ok=True)
    hold = [400 if a in (0.0, 1.0) else (700 if abs(a - 0.5) < 1e-9 else 80) for a in al]
    frames[0].save(OUT / f"interp_{name}.webp", save_all=True, append_images=frames[1:], duration=hold, loop=0, lossless=True)
    frames[0].save(OUT / f"interp_{name}.gif", save_all=True, append_images=frames[1:], duration=hold, loop=0)
    strip = [compose(frame(a), a, colors) for a in (0.0, 0.25, 0.5, 0.75, 1.0)]
    S = Image.new("RGB", (5 * strip[0].width + 4 * 12, strip[0].height), "white")
    for i, f in enumerate(strip):
        S.paste(f, (i * (f.width + 12), 0))
    S.save(OUT / f"interp_{name}_strip.png")
    print("wrote", OUT / f"interp_{name}.webp")


if __name__ == "__main__":
    main()
