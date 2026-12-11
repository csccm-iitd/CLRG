"""Exact-merge readout heads on a frozen Drift-B backbone.

    G_W(eps, c) = G_0(eps, c) + U( h(eps, c) dW_c + db_c )

G_0 is the official pretrained Drift-B (frozen), h the frozen input of its final linear readout
(768-d per token), U the fixed token -> latent rearrangement. Only the per-class deltas (dW_c, db_c)
train, so G is affine in them: averaging clients' deltas == averaging their generators, exactly.
Training uses the official drifting loss on frozen MAE features (no negatives, CFG 1).

  train:  --domain cat --label 281 --out runs/cat_s0 [--data-frac 0:1] [--seed 0]
  sample: --sample runs/a.npz [runs/b.npz ...] --weights 0.5 0.5 --labels 281 207 --n 16 --out x.npz
"""
from __future__ import annotations
import argparse, json, os, sys, time
from functools import partial
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp, optax
import flax.linen as nn
from flax import serialization
from einops import rearrange

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "drifting"))
from models.generator import build_generator_from_config  # noqa: E402
from models.mae_model import build_activation_function  # noqa: E402
from drift_loss import drift_loss  # noqa: E402
from utils.hsdp_util import set_global_mesh  # noqa: E402

ART = Path(os.environ.get("CLRG_DATA", "data")) / "drifting/models"
LAT = ROOT / "outputs/backbone/latents"
ACT_KW = dict(patch_mean_size=[2, 4], patch_std_size=[2, 4], use_std=True, use_mean=True, every_k_block=2)
R_LIST = (0.2, 0.05, 0.02)
NC, HID, OUTD = 1000, 768, 16


def load_backbone(name="latent_B_sota", fp32=False):
    meta = json.loads((ART / f"gen/jax/{name}/metadata.json").read_text())
    cfg = dict(meta["model_config"])
    if fp32:                       # exact linearisation needs fp32 tangents (bf16 rounding ~ effect size)
        cfg.update(use_bf16=False, attn_fp32=True)
    model = build_generator_from_config(cfg)
    params = serialization.msgpack_restore((ART / f"gen/jax/{name}/ema_params.msgpack").read_bytes())
    return model, params


def make_generate(model):
    """generate(params, delta, labels, rng) = G_0 + U(sum_l h_l dW_l[c] + db[c]).

    Two passes, so that exactness holds by construction: (1) the untouched pretrained model gives
    G_0 bit-for-bit; (2) a capture-only pass records the frozen features (final-readout input h, and
    with a 4-d delta also every block output, RMS-normalised). Capturing changes XLA fusion of the
    bf16 backbone, so features are never added inside that pass. U drops the class tokens and
    unpatchifies exactly as the model's own output path does (a fixed linear map)."""
    cfg = model
    p, C, S, ncls = cfg.patch_size, cfg.out_channels, cfg.input_size, cfg.n_cls_tokens

    def unpatchify(x):                                    # [B, T, p*p*C] -> [B, S, S, C]
        x = x[:, ncls:, :]
        B, g = x.shape[0], S // p
        x = x.reshape(B, g, g, p, p, C)
        return jnp.transpose(x, (0, 1, 3, 2, 4, 5)).reshape(B, S, S, C)

    def run(params, labels, rng):
        return model.apply({"params": params}, c=labels, cfg_scale=1.0, train=False,
                           rngs={"noise": rng})["samples"].astype(jnp.float32)

    def features(params, labels, rng, multi):
        feats = {"blocks": [], "h": None}

        def interceptor(next_fun, args, kwargs, ctx):
            out = next_fun(*args, **kwargs)
            if ctx.method_name != "__call__":
                return out
            name = ctx.module.name or ""
            if multi and name.startswith("blocks_"):
                f = out.astype(jnp.float32)
                feats["blocks"].append(f * jax.lax.rsqrt((f * f).mean(-1, keepdims=True) + 1e-6))
            if name == "TorchLinear_1" and ctx.module.parent is not None \
                    and type(ctx.module.parent).__name__ == "FinalLayer":
                feats["h"] = args[0].astype(jnp.float32)
            return out
        with nn.intercept_methods(interceptor):
            run(params, labels, rng)
        H = jnp.stack(feats["blocks"] + [feats["h"]], 1) if multi else feats["h"]
        return jax.lax.stop_gradient(H)                   # [B, L+1, T, 768] or [B, T, 768]

    def generate(params, delta, labels, rng):
        multi = delta["W"].ndim == 4
        g0 = jax.lax.stop_gradient(run(params, labels, rng))
        # barrier: stop XLA from CSE-merging the capture pass with the pristine G_0 pass
        H = features(jax.lax.optimization_barrier(params), labels, rng, multi)
        eq = "bltd,bldk->btk" if multi else "btd,bdk->btk"
        add = jnp.einsum(eq, H, delta["W"][labels]) + delta["b"][labels][:, None, :]
        return g0 + unpatchify(add)
    return generate


DEPTH = 12


def zero_delta(multi=False, classes=NC):
    shape = (classes, DEPTH + 1, HID, OUTD) if multi else (classes, HID, OUTD)
    return {"W": jnp.zeros(shape, jnp.float32), "b": jnp.zeros((classes, OUTD), jnp.float32)}


def train(a):
    set_global_mesh(1)
    model, params = load_backbone()
    gen = make_generate(model)
    act_fn, fparams = build_activation_function(mae_path=str(ART / f"mae/jax/{a.mae}"))
    feat = partial(act_fn, fparams, **ACT_KW)
    z = np.load(LAT / f"{a.domain}.npy").astype(np.float32)
    lo, hi = (float(v) for v in a.data_frac.split(":"))
    rng_np = np.random.default_rng(1234)                      # fixed split shared by all clients
    perm = rng_np.permutation(len(z)); z = z[perm[int(lo * len(z)):int(hi * len(z))]]
    z = jnp.asarray(z)
    print(f"{a.domain}: {len(z)} latents, label {a.label}", flush=True)
    delta = zero_delta(a.multi)
    opt = optax.adam(optax.warmup_constant_schedule(0.0, a.lr, 100), b1=0.9, b2=0.95)
    # only the owned class row receives gradient; Adam state for the rest stays exactly zero
    st = opt.init(delta)

    @jax.jit
    def step(delta, st, rng):
        r1, r2 = jax.random.split(rng)
        labels = jnp.full((a.gen,), a.label, jnp.int32)
        pos = z[jax.random.choice(r2, len(z), (a.pos,), replace=False)]

        def loss_fn(d):
            x = gen(params, d, labels, r1)
            fg, fp = feat(x), jax.lax.stop_gradient(feat(pos))
            tot = 0.0
            for k in fg:
                g_ = rearrange(fg[k][None], "b x f d -> (b f) x d")
                p_ = rearrange(fp[k][None], "b x f d -> (b f) x d")
                l, _ = drift_loss(gen=g_, fixed_pos=p_, R_list=R_LIST)
                tot = tot + l.mean()
            return tot
        loss, g = jax.value_and_grad(loss_fn)(delta)
        g = optax.clip_by_global_norm(2.0).update(g, None)[0]
        up, st = opt.update(g, st, delta)
        return optax.apply_updates(delta, up), st, loss

    key = jax.random.PRNGKey(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(a.steps):
        key, k = jax.random.split(key)
        delta, st, loss = step(delta, st, k)
        if it % 100 == 0 or it == a.steps - 1:
            print(f"[{it}/{a.steps}] loss {float(loss):.4f} |dW| {float(jnp.linalg.norm(delta['W'][a.label])):.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    np.savez(out / "delta.npz", W=np.asarray(delta["W"][a.label]), b=np.asarray(delta["b"][a.label]),
             label=a.label, domain=a.domain, n=len(z), args=json.dumps(vars(a)))
    print("wrote", out / "delta.npz")


def sample(a):
    """Merge client deltas with --weights (per class: count-weighted average of the clients that own
    it; a class owned by nobody keeps the pretrained head) and sample --n latents per label."""
    set_global_mesh(1)
    model, params = load_backbone()
    gen = jax.jit(make_generate(model))
    multi = np.load(a.sample[0])["W"].ndim == 3
    W = np.zeros((NC, DEPTH + 1, HID, OUTD) if multi else (NC, HID, OUTD), np.float32)
    b = np.zeros((NC, OUTD), np.float32); tot = np.zeros(NC)
    ws = a.weights or [1.0] * len(a.sample)
    for f, w in zip(a.sample, ws):
        d = np.load(f); c = int(d["label"]); W[c] += w * d["W"]; b[c] += w * d["b"]; tot[c] += w
    nz = tot > 0; W[nz] /= tot[nz].reshape(-1, *[1] * (W.ndim - 1)); b[nz] /= tot[nz, None]
    delta = {"W": jnp.asarray(W), "b": jnp.asarray(b)}
    labels = jnp.asarray(np.repeat(a.labels, a.n).astype(np.int32))
    zs = []
    for i in range(0, len(labels), 64):
        zs.append(np.asarray(gen(params, delta, labels[i:i + 64], jax.random.PRNGKey(a.seed + i))))
    np.savez(a.out, z=np.concatenate(zs), y=np.asarray(labels))
    print("wrote", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--domain"); p.add_argument("--label", type=int); p.add_argument("--out", required=True)
    p.add_argument("--data-frac", default="0:1"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gen", type=int, default=32); p.add_argument("--pos", type=int, default=64)
    p.add_argument("--mae", default="mae_latent_256")
    p.add_argument("--multi", action="store_true", help="read out from every block, not only the last")
    p.add_argument("--sample", nargs="*"); p.add_argument("--weights", nargs="*", type=float)
    p.add_argument("--labels", nargs="*", type=int); p.add_argument("--n", type=int, default=16)
    a = p.parse_args()
    sample(a) if a.sample else train(a)
