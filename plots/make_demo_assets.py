"""Project-page contributor demo: decode the 16 subset samples (scripts/backbone/sample_demo_subsets.sh) to images, and
make an animation that switches contributors on and off (same noise throughout).

Writes outputs/figures/demo/s{mask:02d}_{i}.webp (one image per subset and sample; mask bit c = client c on:
0 dark, 1 tabby, 2 bicolour, 3 light) for the interactive page, and demo/toggle.webp/.gif: a sequence of subsets
with four indicator chips below the images.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

from style import ROOT

sys.path.insert(0, str(ROOT / "experiments" / "backbone"))
from decode_latents import decode  # noqa: E402

SRC = ROOT / "outputs" / "backbone" / "runs" / "demo_subsets"
OUT = ROOT / "outputs" / "figures" / "demo"
NAMES = ["dark", "tabby", "bicolour", "light"]
COLS = [(204, 121, 167), (230, 159, 0), (0, 158, 115), (0, 114, 178)]
SHOW, PX, PAD = [0, 1, 2, 3], 224, 6                 # samples shown in the animation
SEQ = [0, 1, 3, 7, 15, 14, 12, 8, 0, 4, 6, 15]       # subsets: add one by one, remove one by one, ...
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSerif.ttf"), 17)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ims = {}
    for m in range(16):
        x = decode(np.load(SRC / f"s{m:02d}.npz")["z"].astype(np.float32))
        ims[m] = x
        for i, im in enumerate(x):
            Image.fromarray(im).save(OUT / f"s{m:02d}_{i}.webp", lossless=True)
    frames = []
    for m in SEQ:
        W = len(SHOW) * PX + (len(SHOW) + 1) * PAD; H = PX + 2 * PAD + 34
        f = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(f)
        for j, i in enumerate(SHOW):
            f.paste(Image.fromarray(ims[m][i]).resize((PX, PX), Image.LANCZOS), (PAD + j * (PX + PAD), PAD))
        cw = (W - 5 * PAD) // 4
        for c in range(4):                            # contributor chips: filled = on
            x0 = PAD + c * (cw + PAD); y0 = PX + 2 * PAD + 4
            on = (m >> c) & 1
            d.rounded_rectangle([x0, y0, x0 + cw, y0 + 26], 6, fill=COLS[c] if on else "white", outline=COLS[c], width=2)
            d.text((x0 + cw // 2, y0 + 13), NAMES[c], fill="white" if on else COLS[c], anchor="mm", font=FONT)
        frames.append(f)
    dur = [1300] * len(frames)
    frames[0].save(OUT / "toggle.webp", save_all=True, append_images=frames[1:], duration=dur, loop=0, lossless=True)
    frames[0].save(OUT / "toggle.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0)
    S = Image.new("RGB", (frames[0].width, 5 * frames[0].height), "white")
    for k, m in enumerate([0, 1, 3, 7, 15]):
        S.paste(frames[SEQ.index(m)], (0, k * frames[0].height))
    S.save(OUT / "toggle_strip.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
