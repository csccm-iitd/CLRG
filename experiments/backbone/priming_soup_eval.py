#!/usr/bin/env python3
"""Does an independently post-trained Priming B-160 average with the released one?

Arms: the released post-trained B-160 (EMA 0.999), an independent post-training of the same released prime
(--ours, a checkpoint of third_party/priming/posttrain.py with the seed-2 config in patches/; EMA 0.999), and their
weight average (soup).
  coupling: same class labels and identical noise for every arm; rho between the two members' centred outputs (64 px),
            the law (1+rho)/2, and the variance kept by the output average and by the soup.
  fid:      the official evaluation (third_party/priming/eval.py, paper protocol) on N images, one seed, per arm.
Usage (third_party/priming as cwd):
  python ../../experiments/backbone/priming_soup_eval.py coupling --ours CKPT --n 2000
  python ../../experiments/backbone/priming_soup_eval.py fid --ours CKPT --arm soup --num-images 10000 --output-dir OUT
"""
import argparse, os, sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F  # noqa: E402

D = Path(os.environ.get("CLRG_DATA", "")) / "priming"
RELEASED = D / "checkpoints/priming_b_160.pth"
OURS = None                     # set from --ours
GROUP, KEY = "priming_soup", None   # --group/--key: record elsewhere (e.g. an FID-over-training curve)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))


def build(arm, device="cuda"):
    import utils.checkpoint as ck
    load = lambda p, terminal: ck.load_released_model("priming_b_160", checkpoint=p, device=device, verify_release=False, terminal=terminal)
    if arm == "released":
        return load(RELEASED, True)
    if arm == "ours":
        return load(OURS, False)
    (a, args), (b, _) = load(RELEASED, True), load(OURS, False)
    sb = b.state_dict()
    a.load_state_dict({k: (v.float() + sb[k].float()).div(2).to(v.dtype) if v.is_floating_point() else v for k, v in a.state_dict().items()})
    return a, args


@torch.inference_mode()
def coupling(n, batch=50):
    from eval import sample_images
    from record import record
    out = {}
    for arm in ("released", "ours", "soup"):
        model, args = build(arm); xs = []
        for i in range(0, n, batch):
            labels = (torch.arange(i, i + batch, device="cuda") % 1000).long()
            torch.manual_seed(1000 + i)
            xs.append(F.avg_pool2d(sample_images(model, labels, args).float(), 4).reshape(batch, -1).double().cpu())
        x = torch.cat(xs); out[arm] = x - x.mean(0); del model; torch.cuda.empty_cache()
    a, b, s = out["released"], out["ours"], out["soup"]
    v = 0.5 * float((a ** 2).mean() + (b ** 2).mean())
    rho = float((a * b).mean() / ((a ** 2).mean() * (b ** 2).mean()).sqrt())
    fun = (a + b) / 2
    rec = dict(rho=rho, law=(1 + rho) / 2, fun=float((fun ** 2).mean()) / v, weight=float((s ** 2).mean()) / v,
               gap=float(((s - fun) ** 2).mean().sqrt()) / v ** 0.5)
    rec["floor"] = rec["law"] ** 0.5 - rec["gap"]
    record("priming_soup", "b160", **rec)
    print(" ".join(f"{k} {v:.4f}" for k, v in rec.items()), flush=True)


def fid(arm, rest):
    import eval as ev
    import utils.checkpoint as ck
    model, args = build(arm, device="cpu")
    ck.load_released_model = lambda *a, **k: (model.to(k.get("device", "cuda")).eval().requires_grad_(False), args)
    ckpt = {"released": RELEASED, "ours": OURS, "soup": OURS}[arm]
    ev.main(["--model", "priming_b_160", "--checkpoint", str(ckpt)] + rest)
    ingest(arm, Path(rest[rest.index("--output-dir") + 1]))


def ingest(arm, out):
    """Record the official FID and FDr5 written by eval.py under `out`: the mean over seeds, and each seed."""
    import json
    from record import record
    rs = [json.loads(f.read_text()) for f in sorted(out.glob("*/n*_seed*/results.json"))]
    rec = {k: sum(r[k] for r in rs) / len(rs) for k in ("fid", "fdr5")}
    rec.update({f"{k}_s{r['seed']}": r[k] for r in rs for k in ("fid", "fdr5")})
    record(GROUP, KEY or arm, n_seeds=len(rs), **rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["coupling", "fid", "ingest"]); p.add_argument("--n", type=int, default=2000)
    p.add_argument("--arm", default="soup", choices=["released", "ours", "soup"])
    p.add_argument("--ours", type=Path, help="independent post-training checkpoint")
    p.add_argument("--output-dir", type=Path, help="ingest mode: the --output-dir of an earlier fid run")
    p.add_argument("--group", default="priming_soup"); p.add_argument("--key", help="record key (default: the arm)")
    a, rest = p.parse_known_args()
    globals().update(OURS=a.ours, GROUP=a.group, KEY=a.key)
    if a.mode == "ingest":
        ingest(a.arm, a.output_dir)
    elif a.mode == "coupling":
        coupling(a.n)
    else:
        fid(a.arm, rest + ["--output-dir", str(a.output_dir)])
