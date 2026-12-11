"""Residual generator with a per-class affine reference."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "references" / "base"))
from mnist.models import MLPGenerator  # noqa: E402

Tensor = torch.Tensor


class ResidualMLPGenerator(MLPGenerator):
    """G(eps, c, omega) = ref_mu[c] + ref_sigma[c] * eps + MLP(eps, c, omega).

    Default buffers (mu=0, sigma=1) give the identity reference; with data
    moments the reference is a per-class diagonal affine map. With
    zero_init=True the output layer starts at zero, so the initial map is the
    reference exactly. Requires noise_dim == latent_dim.
    """

    def __init__(self, *args, zero_init: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        dim = self.latent_dim
        self.register_buffer("ref_mu", torch.zeros(self.num_classes, dim))
        self.register_buffer("ref_sigma", torch.ones(self.num_classes, dim))
        if zero_init:
            last = self.mlp[-1]
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)

    def set_reference_moments(self, mu: Tensor, sigma: Tensor) -> None:
        self.ref_mu.copy_(mu)
        self.ref_sigma.copy_(sigma)

    def forward(self, noise: Tensor, class_labels: Tensor, omega: Tensor) -> Tensor:
        cls = class_labels.clamp_min(0)
        ref = self.ref_mu[cls] + self.ref_sigma[cls] * noise
        return ref + super().forward(noise, class_labels, omega)
