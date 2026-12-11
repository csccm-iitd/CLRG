"""Pre-flight checks for drift_readout.py (run before any long job).

1. zero delta reproduces the pretrained Drift-B samples (same rng);
2. exactness: generator with averaged deltas == average of generators (same rng), for 3 random deltas;
3. per-class isolation: a delta on class A leaves class B's samples unchanged.
"""
from __future__ import annotations
import sys
from pathlib import Path
import jax, jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drift_readout import load_backbone, make_generate, zero_delta, NC, HID, OUTD, DEPTH  # noqa: E402
from utils.hsdp_util import set_global_mesh  # noqa: E402


def main(multi=False):
    print('mode:', 'multi-block readout' if multi else 'final readout')
    set_global_mesh(1)
    model, params = load_backbone()
    gen = jax.jit(make_generate(model))
    labels = jnp.array([281, 207, 291, 281], jnp.int32)
    rng = jax.random.PRNGKey(3)
    # compare jit with jit: the official model draws different noise eagerly vs under jit
    base = jax.jit(lambda p: model.apply({"params": p}, c=labels, cfg_scale=1.0, train=False,
                                         rngs={"noise": rng})["samples"])(params)
    z0 = gen(params, zero_delta(multi), labels, rng)
    e1 = float(jnp.abs(z0 - base.astype(jnp.float32)).max())
    print(f"[1] zero delta vs pretrained: max|diff| = {e1:.2e}  (scale {float(jnp.abs(base).mean()):.3f})")

    k = jax.random.split(jax.random.PRNGKey(0), 3)
    shp = (NC, DEPTH + 1, HID, OUTD) if multi else (NC, HID, OUTD)
    ds = [{"W": 0.01 * jax.random.normal(kk, shp), "b": 0.01 * jax.random.normal(kk, (NC, OUTD))} for kk in k]
    avg = jax.tree.map(lambda *x: sum(x) / 3, *ds)
    z_avg = gen(params, avg, labels, rng)
    z_fun = sum(gen(params, d, labels, rng) for d in ds) / 3
    e2 = float(jnp.abs(z_avg - z_fun).max()); sep = float(jnp.abs(gen(params, ds[0], labels, rng) - z0).mean())
    print(f"[2] weight-avg vs function-avg: max|diff| = {e2:.2e}  (delta effect size {sep:.3f})")

    d = zero_delta(multi); d = {"W": d["W"].at[281].set(0.05), "b": d["b"]}
    z1 = gen(params, d, labels, rng)
    e3 = float(jnp.abs(z1[1:3] - z0[1:3]).max()); e3b = float(jnp.abs(z1[0] - z0[0]).mean())
    print(f"[3] isolation: other classes max|diff| = {e3:.2e}; owned class mean|diff| = {e3b:.3f}")
    # bf16 backbone: tolerance relative to signal
    ok = e1 < 1e-2 and e2 < 1e-3 * max(1.0, sep) * 10 and e3 < 1e-2 and e3b > 1e-2
    print("ALL PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if (main(False) and main(True)) else 1)
