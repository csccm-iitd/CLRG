"""Pre-flight checks for drift_tangent.py.

1. zero delta reproduces the pretrained samples;
2. exact affinity: G_lin(mean of 3 deltas) == mean of G_lin(delta_i), and G_lin(a+b) - G_lin(0) == (G_lin(a)-G_lin(0)) + (G_lin(b)-G_lin(0));
3. linearisation sanity: G_lin(t delta) ~ G(theta_0 + t delta) for small t (first-order agreement).
"""
from __future__ import annotations
import sys
from pathlib import Path
import jax, jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drift_tangent import make_lin, zeros_like_f32  # noqa: E402
from drift_readout import load_backbone  # noqa: E402
from utils.hsdp_util import set_global_mesh  # noqa: E402


def main():
    set_global_mesh(1)
    model, params = load_backbone(fp32=True); params = jax.tree.map(jnp.asarray, params)
    lin, run = make_lin(model); lin = jax.jit(lin); run = jax.jit(run)
    labels = jnp.array([281, 207, 291, 281], jnp.int32); rng = jax.random.PRNGKey(3)
    base = run(params, labels, rng)
    z0 = lin(params, zeros_like_f32(params), labels, rng)
    e1 = float(jnp.abs(z0 - base).max()); print(f"[1] zero delta vs pretrained: {e1:.2e}")
    leaves, tdef = jax.tree.flatten(params)
    ks = jax.random.split(jax.random.PRNGKey(0), 3)
    ds = [jax.tree.unflatten(tdef, [1e-2 * jnp.std(x) * jax.random.normal(jax.random.fold_in(k, i), x.shape)
                                    for i, x in enumerate(leaves)]) for k in ks]
    outs = [lin(params, d, labels, rng) for d in ds]
    avg = jax.tree.map(lambda *x: sum(x) / 3, *ds)
    e2 = float(jnp.abs(lin(params, avg, labels, rng) - sum(outs) / 3).max())
    eff = float(jnp.abs(outs[0] - z0).mean())
    sm = jax.tree.map(lambda x, y: x + y, ds[0], ds[1])
    e2b = float(jnp.abs((lin(params, sm, labels, rng) - z0) - ((outs[0] - z0) + (outs[1] - z0))).max())
    print(f"[2] affinity: avg {e2:.2e}, additivity {e2b:.2e} (effect size {eff:.3f})")
    full = run(jax.tree.map(lambda p, d: p + d, params, ds[0]), labels, rng)
    e3 = float(jnp.abs(full - outs[0]).mean()) / max(eff, 1e-9)
    print(f"[3] linearisation error / effect: {e3:.3f}  (small = first-order regime)")
    ok = e1 < 1e-3 and e2 < 0.05 * eff and e2b < 0.05 * eff
    print("ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
