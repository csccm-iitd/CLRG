"""Tangent-space (linearised) fine-tuning of the frozen Drift-B backbone.

    G_lin(eps, c; delta) = G(eps, c; theta_0) + J_theta G(eps, c; theta_0) . delta

delta has the shape of all 132.7M parameters, yet G_lin is affine in delta, so
  * merging clients = summing / averaging their deltas, exactly in function space;
  * unlearning a client = subtracting its delta, exactly.
Training uses the official drifting loss on frozen MAE features (no negatives, CFG 1).

  train:  --domain cat --label 281 --out runs/tan_cat
  sample: --sample runs/tan_cat/delta.msgpack [...] --coef 1 1 --labels 281 207 --out x.npz
"""
from __future__ import annotations
import argparse, json, sys, time
from functools import partial
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp, optax
from flax import serialization
from einops import rearrange

# A100 runs fp32 matmuls as TF32 by default (10-bit mantissa): enough to break exact affinity.
jax.config.update("jax_default_matmul_precision", "highest")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drift_readout import load_backbone, ART, LAT, ACT_KW, R_LIST  # noqa: E402
from models.mae_model import build_activation_function  # noqa: E402
from drift_loss import drift_loss  # noqa: E402
from utils.hsdp_util import set_global_mesh  # noqa: E402


def make_lin(model, nonlinear=False):
    def run(params, labels, rng):
        return model.apply({"params": params}, c=labels, cfg_scale=1.0, train=False,
                           rngs={"noise": rng})["samples"].astype(jnp.float32)

    def lin(params, delta, labels, rng):
        if nonlinear:       # control: ordinary fine-tuning, G(theta_0 + delta); averaging deltas = weight soup
            return run(jax.tree.map(jnp.add, params, delta), labels, rng)
        g0 = jax.lax.stop_gradient(run(params, labels, rng))          # pristine base pass
        _, jd = jax.jvp(lambda p: run(p, labels, rng), (jax.lax.optimization_barrier(params),), (delta,))
        return g0 + jd
    return lin, run


def zeros_like_f32(params):
    return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), params)


def train(a):
    set_global_mesh(1)
    model, params = load_backbone(fp32=True)
    params = jax.tree.map(jnp.asarray, params)
    lin, run = make_lin(model, a.nonlinear)
    act_fn, fparams = build_activation_function(mae_path=str(ART / f"mae/jax/{a.mae}"))
    feat = partial(act_fn, fparams, **ACT_KW)
    z = np.load(LAT / f"{a.domain}.npy").astype(np.float32)
    if a.group:             # non-IID client: only images of one appearance group (cat_modes.py)
        f, v = a.group.split(":"); z = z[np.load(LAT / f) == int(v)]
    lo, hi = (float(v) for v in a.data_frac.split(":"))
    perm = np.random.default_rng(1234).permutation(len(z)); z = jnp.asarray(z[perm[int(lo * len(z)):int(hi * len(z))]])
    print(f"{a.domain}: {len(z)} latents, label {a.label}", flush=True)
    if a.neighbours > 0:    # nearest classes in the pretrained class embedding (client-local information)
        E = np.asarray(params["Embed_0"]["embedding"], np.float32)
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        sims = E @ E[a.label]; sims[a.label] = -np.inf
        nbrs = jnp.asarray(np.argsort(-sims)[:a.neighbours], jnp.int32)
        print("locality neighbours:", np.asarray(nbrs).tolist(), flush=True)
    delta = zeros_like_f32(params)
    opt = optax.chain(optax.clip_by_global_norm(2.0),
                      optax.adam(optax.warmup_constant_schedule(0.0, a.lr, 100), b1=0.9, b2=0.95))
    st = opt.init(delta)

    @jax.jit
    def step(delta, st, rng):
        r1, r2 = jax.random.split(rng)
        labels = jnp.full((a.gen,), a.label, jnp.int32)
        pos = z[jax.random.choice(r2, len(z), (a.pos,), replace=False)]

        def loss_fn(d):
            if a.locality > 0:      # keep other classes' outputs unchanged: penalise J.delta on them
                r3, r4 = jax.random.split(r2)
                others = jax.random.randint(r3, (a.gen // 2,), 0, 1000)
                others = jnp.where(others == a.label, (others + 1) % 1000, others)
                if a.neighbours > 0:    # half of the penalised classes are the own class's neighbours
                    near = nbrs[jax.random.randint(jax.random.fold_in(r3, 1), (a.gen // 4,), 0, a.neighbours)]
                    others = others.at[:a.gen // 4].set(near)
                if a.nonlinear:
                    jd = lin(params, d, others, r4) - jax.lax.stop_gradient(run(params, others, r4))
                else:
                    _, jd = jax.jvp(lambda p_: run(p_, others, r4), (params,), (d,))
                loc = a.locality * jnp.mean(jd ** 2)
            else:
                loc = 0.0
            x = lin(params, d, labels, r1)
            fg, fp = feat(x), jax.lax.stop_gradient(feat(pos))
            tot = 0.0
            for k in fg:
                l, _ = drift_loss(gen=rearrange(fg[k][None], "b x f d -> (b f) x d"),
                                  fixed_pos=rearrange(fp[k][None], "b x f d -> (b f) x d"), R_list=R_LIST)
                tot = tot + l.mean()
            return tot + loc
        loss, g = jax.value_and_grad(loss_fn)(delta)
        up, st = opt.update(g, st, delta)
        return optax.apply_updates(delta, up), st, loss

    key = jax.random.PRNGKey(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(a.steps):
        key, k = jax.random.split(key)
        delta, st, loss = step(delta, st, k)
        if it % 100 == 0 or it == a.steps - 1:
            print(f"[{it}/{a.steps}] loss {float(loss):.4f} |delta| {float(optax.global_norm(delta)):.4f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    (out / "delta.msgpack").write_bytes(serialization.msgpack_serialize(jax.device_get(delta)))
    (out / "meta.json").write_text(json.dumps({**vars(a), "n": int(len(z))}))
    print("wrote", out / "delta.msgpack")


def sample(a):
    """Combine deltas linearly: delta = sum_i coef_i delta_i (sum = composition, mean = averaging,
    negative coefficient = exact unlearning), then sample --n latents per label."""
    set_global_mesh(1)
    model, params = load_backbone(fp32=True); params = jax.tree.map(jnp.asarray, params)
    lin, _ = make_lin(model, a.nonlinear); lin = jax.jit(lin)
    coef = a.coef or [1.0] * len(a.sample)
    delta = None
    for f, c in zip(a.sample, coef):
        d = serialization.msgpack_restore(Path(f).read_bytes())
        delta = jax.tree.map(lambda x: c * jnp.asarray(x), d) if delta is None else \
            jax.tree.map(lambda x, y: x + c * jnp.asarray(y), delta, d)
    if delta is None:
        delta = zeros_like_f32(params)
    labels = jnp.asarray(np.repeat(a.labels, a.n).astype(np.int32))
    zs = [np.asarray(lin(params, delta, labels[i:i + 32], jax.random.PRNGKey(a.seed + i)))
          for i in range(0, len(labels), 32)]
    np.savez(a.out, z=np.concatenate(zs), y=np.asarray(labels)); print("wrote", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--domain"); p.add_argument("--label", type=int); p.add_argument("--out", required=True)
    p.add_argument("--data-frac", default="0:1"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1500); p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--gen", type=int, default=32); p.add_argument("--pos", type=int, default=64)
    p.add_argument("--mae", default="mae_latent_256")
    p.add_argument("--locality", type=float, default=0.0,
                   help="weight of mean ||J delta||^2 on random non-owned classes (limits interference)")
    p.add_argument("--neighbours", type=int, default=0,
                   help="draw half of the locality classes from the K nearest classes in the class embedding")
    p.add_argument("--sample", nargs="*"); p.add_argument("--coef", nargs="*", type=float)
    p.add_argument("--group", default="", help="FILE:V, keep latents whose group (latents/FILE) is V")
    p.add_argument("--nonlinear", action="store_true", help="control: ordinary (non-tangent) fine-tuning")
    p.add_argument("--labels", nargs="*", type=int); p.add_argument("--n", type=int, default=16)
    a = p.parse_args()
    sample(a) if a.sample is not None else train(a)
