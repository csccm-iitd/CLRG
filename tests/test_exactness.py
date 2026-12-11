"""The paper's structural claims, checked numerically (CPU, a few seconds).

- CLRG is affine in W: the weight average of k models is their function average, pointwise,
  for single-class and mixed-class batches (Theorem 3).
- The shared coordinates (frozen features, class embedding) are regenerated from the public seed,
  so independently built models agree on them without transmitting anything.
- Per-class heads compose exactly: disjoint clients' heads summed give each client's own map.
- Control: a standard MLP generator has no such identity.

Run: python -m pytest tests -q
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "selection"))
from merge_mmd_train import CLRG  # noqa: E402
from merge_eval import avg_state  # noqa: E402
from mnist.models import MLPGenerator  # noqa: E402

NC, D, FW = 4, 16, 256


def clrg(seed_w, *, scale=0.05):
    g = CLRG(num_classes=NC, noise_dim=D, latent_dim=D, feat_width=FW, feat_seed=0).double()
    pub = torch.Generator().manual_seed(7)   # the same public reference for every client
    mu = torch.randn(NC, D, dtype=torch.double, generator=pub)
    A = torch.eye(D, dtype=torch.double).repeat(NC, 1, 1) * 0.7
    g.set_reference_bures(mu, A)
    torch.manual_seed(1000 + seed_w)
    with torch.no_grad():
        g.W.normal_(0, scale)             # a "trained" head
    return g.eval()


def outputs(g, eps, labels):
    with torch.no_grad():
        return g(eps, labels)


@pytest.fixture
def batch():
    torch.manual_seed(0)
    eps = torch.randn(64, D, dtype=torch.double)
    mixed = torch.arange(64) % NC
    single = torch.full((64,), 2, dtype=torch.long)
    return eps, mixed, single


@pytest.mark.parametrize("k", [2, 4, 8])
def test_weight_average_is_function_average(batch, k):
    eps, mixed, single = batch
    models = [clrg(i) for i in range(k)]
    merged = clrg(99)
    merged.load_state_dict(avg_state([m.state_dict() for m in models]))
    for labels in (mixed, single):
        mean_out = torch.stack([outputs(m, eps, labels) for m in models]).mean(0)
        assert torch.allclose(outputs(merged, eps, labels), mean_out, atol=1e-12, rtol=0)


def test_shared_coordinates_need_no_transmission():
    a, b = clrg(0), clrg(1)
    for name in ("class_emb_w", "phi_w1", "phi_b1", "phi_w2", "phi_b2"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert not torch.equal(a.W, b.W)


def test_disjoint_class_heads_compose_exactly(batch):
    eps, _, _ = batch
    a, b = clrg(0), clrg(1)
    with torch.no_grad():
        a.W[2:] = 0                         # client A owns classes 0, 1
        b.W[:2] = 0                         # client B owns classes 2, 3
    merged = clrg(99)
    merged.load_state_dict({k: v + (b.state_dict()[k] if k == "W" else 0)
                            for k, v in a.state_dict().items()})
    for c, owner in ((0, a), (1, a), (2, b), (3, b)):
        labels = torch.full((64,), c, dtype=torch.long)
        assert torch.allclose(outputs(merged, eps, labels), outputs(owner, eps, labels), atol=1e-12, rtol=0)


def test_standard_mlp_has_no_such_identity(batch):
    eps, mixed, _ = batch
    models = []
    for s in range(2):
        torch.manual_seed(s)
        models.append(MLPGenerator(num_classes=NC, noise_dim=D, latent_dim=D, hidden_dim=128, num_layers=3)
                      .double().eval())
    merged = MLPGenerator(num_classes=NC, noise_dim=D, latent_dim=D, hidden_dim=128, num_layers=3).double().eval()
    merged.load_state_dict(avg_state([m.state_dict() for m in models]))
    omega = torch.ones(len(mixed), dtype=torch.double)
    with torch.no_grad():
        mean_out = torch.stack([m(eps, mixed, omega) for m in models]).mean(0)
        gap = (merged(eps, mixed, omega) - mean_out).norm() / mean_out.norm()
    assert gap > 0.1
