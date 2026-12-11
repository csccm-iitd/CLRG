"""Multi-bandwidth MMD trainer for the generator arms (mlp / resmlp / clrg)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnist.models import MLPGenerator  # noqa: E402
from generators import ResidualMLPGenerator  # noqa: E402


class BuresResidualMLPGenerator(MLPGenerator):
    """G(eps,c) = mu_c + A_c @ eps + net(eps,c), A_c = Sigma_c^{1/2} (the
    full-covariance Gaussian-OT / Bures map from N(0,I) to N(mu_c, Sigma_c)).
    Strictly richer canonical reference than the diagonal affine map: it also
    matches per-class second-order correlations, shrinking the residual so the
    map may stay pinned across inits at higher dimension."""

    def __init__(self, *args, zero_init: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        d = self.latent_dim
        self.register_buffer("ref_mu", torch.zeros(self.num_classes, d))
        self.register_buffer("ref_A", torch.eye(d).repeat(self.num_classes, 1, 1))
        if zero_init:
            torch.nn.init.zeros_(self.mlp[-1].weight)
            torch.nn.init.zeros_(self.mlp[-1].bias)

    def set_reference_bures(self, mu, A):
        self.ref_mu.copy_(mu)
        self.ref_A.copy_(A)

    def forward(self, noise, class_labels, omega):
        cls = class_labels.clamp_min(0)
        if bool((cls == cls[0]).all()):          # single-class call (all our uses): cheap matmul
            c = int(cls[0])
            ref = self.ref_mu[c] + noise @ self.ref_A[c].T
        else:
            A = self.ref_A[cls]
            ref = self.ref_mu[cls] + torch.bmm(A, noise.unsqueeze(-1)).squeeze(-1)
        return ref + super().forward(noise, class_labels, omega)


def bures_sqrt(cov):
    """Symmetric PSD square root of a covariance matrix via eigendecomposition."""
    w, V = torch.linalg.eigh(cov)
    return V @ torch.diag(w.clamp_min(0).sqrt()) @ V.T


class CLRG(nn.Module):
    """Canonical Linear-Residual Generator:

        G_W(eps, c) = mu_c + Sigma_c^{1/2} eps + W . phi(eps, c)

    phi is a frozen random-feature map (2-layer ReLU MLP) built from a public
    seed shared by all clients; the class embedding is frozen from the same
    seed; the reference is determined by the public per-class moments. The only
    trainable parameter is W (zero-initialised), so G_W is linear in the
    trainable parameters and weight averaging equals function averaging exactly.
    `num_layers` / `hidden_dim` are accepted and ignored (checkpoint-arg
    compatibility)."""

    def __init__(self, num_classes, noise_dim, latent_dim, feat_width=2048,
                 feat_seed=0, cemb_dim=32, **_ignore):
        super().__init__()
        self.num_classes = num_classes
        self.noise_dim = noise_dim
        self.latent_dim = latent_dim
        self.feat_width = feat_width
        self.feat_seed = feat_seed
        g = torch.Generator().manual_seed(feat_seed)
        din = noise_dim + cemb_dim
        # frozen shared features (buffers -> saved in state_dict, identical across seeds)
        self.register_buffer("class_emb_w", torch.randn(num_classes + 1, cemb_dim, generator=g))
        self.register_buffer("phi_w1", torch.randn(feat_width, din, generator=g) / din ** 0.5)
        self.register_buffer("phi_b1", torch.randn(feat_width, generator=g) * 0.1)
        self.register_buffer("phi_w2", torch.randn(feat_width, feat_width, generator=g) / feat_width ** 0.5)
        self.register_buffer("phi_b2", torch.randn(feat_width, generator=g) * 0.1)
        # deterministic Bures reference
        self.register_buffer("ref_mu", torch.zeros(num_classes, latent_dim))
        self.register_buffer("ref_A", torch.eye(latent_dim).repeat(num_classes, 1, 1))
        # THE ONLY trainable parameter (zero-init), PER-CLASS linear head:
        # class c's head is trained only by clients owning c -> exact disjoint
        # composition (non-IID) and exact averaging (IID). Still linear in params.
        self.W = nn.Parameter(torch.zeros(num_classes, latent_dim, feat_width))

    def set_reference_bures(self, mu, A):
        self.ref_mu.copy_(mu); self.ref_A.copy_(A)

    def phi(self, noise, cls):
        x = torch.cat([noise, self.class_emb_w[cls]], -1)
        h = torch.relu(x @ self.phi_w1.T + self.phi_b1)
        h = torch.relu(h @ self.phi_w2.T + self.phi_b2)
        return h

    def forward(self, noise, class_labels, omega=None):
        cls = class_labels.clamp_min(0)
        feat = self.phi(noise, cls)                       # [b, feat_width]
        if bool((cls == cls[0]).all()):
            c = int(cls[0])
            ref = self.ref_mu[c] + noise @ self.ref_A[c].T
            resid = feat @ self.W[c].T                     # [b, latent_dim]
        else:
            ref = self.ref_mu[cls] + torch.bmm(self.ref_A[cls], noise.unsqueeze(-1)).squeeze(-1)
            resid = torch.einsum("bf,bdf->bd", feat, self.W[cls])
        return ref + resid


def _theorem_b_selftest(device):
    """Assert weight-averaging == function-averaging for CLRG (Theorem 2)."""
    a = CLRG(10, 8, 8, feat_width=64, feat_seed=1).to(device)
    b = CLRG(10, 8, 8, feat_width=64, feat_seed=1).to(device)
    with torch.no_grad():
        a.W.normal_(); b.W.normal_()
        mu = torch.randn(10, 8, device=device); A = torch.randn(10, 8, 8, device=device)
        a.set_reference_bures(mu, A); b.set_reference_bures(mu, A)
        m = CLRG(10, 8, 8, feat_width=64, feat_seed=1).to(device)
        m.set_reference_bures(mu, A); m.W.copy_((a.W + b.W) / 2)
        e = torch.randn(32, 8, device=device); c = torch.randint(0, 10, (32,), device=device); om = torch.ones(32, device=device)
        lhs = m(e, c, om); rhs = (a(e, c, om) + b(e, c, om)) / 2
        err = float((lhs - rhs).abs().max())
    assert err < 1e-5, f"Theorem 2 FAILED: {err}"
    return err


def kmm(x, y, bws, gram=False):
    if gram:    # memory-light form for wide features (no n x n x d tensor)
        d2 = (x.pow(2).sum(-1)[:, None] + y.pow(2).sum(-1)[None] - 2 * x @ y.T).clamp_min(0)
    else:
        d2 = (x[:, None] - y[None]).pow(2).sum(-1)
    return sum(torch.exp(-d2 / (2 * h * h)) for h in bws) / len(bws)


def mmd2(x, y, bws, gram=False):
    return kmm(x, x, bws, gram).mean() - 2 * kmm(x, y, bws, gram).mean() + kmm(y, y, bws, gram).mean()


def image_features(ae_dir, dim, device):
    """latent -> frozen CIFAR AE decoder -> frozen ImageNet VGG16 -> spatially pooled relu2_2/3_3/4_3 (896-d)."""
    import torchvision
    from cifar_ae import CifarConvAE
    ae = CifarConvAE(latent_dim=dim).to(device).eval()
    sd = torch.load(ae_dir / "ae_final.pt", map_location=device, weights_only=False)
    ae.load_state_dict(sd["model"] if "model" in sd else sd)
    vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1").features[:23].to(device).eval()
    for m in (ae, vgg):
        m.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def f(z):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = (ae.decode(z).clamp(0, 1) - mean) / std
            out = []
            for i, layer in enumerate(vgg):
                h = layer(h)
                if i in (8, 15, 22):
                    out.append(h.float().mean((2, 3)))
        return torch.cat(out, 1)
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ae-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--init-seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--probe-seed", type=int, default=777)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--probe-every", type=int, default=100)
    p.add_argument("--n-probe", type=int, default=256)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--least-action", type=float, default=0.0,
                   help="CLRG only: + lam * E||W phi||^2 / E||z - mu_c||^2, the smallest correction to the reference "
                        "that fits the data (a canonical, unique-target head; independent heads should agree)")
    p.add_argument("--lr-decay", choices=["none", "cosine"], default="none",
                   help="cosine: decay to 0 after warmup (lower gradient noise at the end of training)")
    p.add_argument("--feat-kernel", type=float, default=0.0,
                   help="if >0: + w * MMD^2 on frozen ImageNet VGG16 features of decoded images (CIFAR AE in --ae-dir); "
                        "a stronger, image-level objective than the RBF kernel in raw latents")
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--generator", choices=["mlp", "resmlp", "clrg"], default="mlp")
    p.add_argument("--res-zero-init", action="store_true")
    p.add_argument("--res-ref", choices=["identity", "affine", "bures", "mean", "none"], default="identity",
                   help="CLRG reference: bures (default), affine=diagonal, mean=mu_c+eps, none=no reference")
    p.add_argument("--shared-moments", action="store_true",
                   help="build the reference from the pooled per-class moments (before --own-modes/--shard "
                   "filtering), i.e. one shared public reference for all clients")
    p.add_argument("--feat-width", type=int, default=2048, help="CLRG frozen-feature width")
    p.add_argument("--feat-seed", type=int, default=0, help="CLRG public feature seed (shared by all clients)")
    p.add_argument("--class-subsample", type=int, default=0)
    p.add_argument("--own-classes", type=str, default="",
                   help="comma list; client trains ONLY these class heads (non-IID "
                   "federated). Reference moments still built for ALL classes (public).")
    p.add_argument("--class-probs", type=str, default="",
                   help="comma list of per-class probs (Dirichlet non-IID); each step "
                   "trains --dir-active classes sampled ~ probs. Stored for count-weighted merge.")
    p.add_argument("--dir-active", type=int, default=2)
    p.add_argument("--train-idx", type=str, default="",
                   help=".npy of train indices this client owns; classes are then sampled "
                   "per step in proportion to the client's own class counts")
    p.add_argument("--shard", type=str, default="")
    p.add_argument("--mode-labels", type=str, default="", help="npy of per-sample mode id (same order as train_latents)")
    p.add_argument("--own-modes", type=str, default="", help="comma list; restrict each class's training data to these modes (same-class heterogeneity)")
    p.add_argument("--init-ckpt", type=str, default="", help="warm-start (FedAvg rounds)")
    p.add_argument("--dp-eps", type=float, default=0.0,
                   help="if >0: DP-noise the reference moments (Gaussian mechanism, "
                   "delta=1e-5, clip to 2x median norm, budget split mean/cov).")
    p.add_argument("--dp-noise-seed", type=int, default=7)
    p.add_argument("--last-reinit-seed", type=int, default=-1,
                   help="re-initialize only the final linear layer with this seed "
                   "(shared hidden init, independent head init). -1 = off.")
    p.add_argument("--train-last-only", action="store_true",
                   help="freeze all but the final linear layer (shared frozen trunk).")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_z = np.load(args.ae_dir / "train_latents.npy")
    train_y = np.load(args.ae_dir / "train_labels.npy")
    dim = train_z.shape[1]
    num_classes = int(train_y.max()) + 1
    latents = torch.from_numpy(train_z).float().to(device)
    class_indices = [np.where(train_y == c)[0] for c in range(num_classes)]
    pooled_indices = class_indices
    if args.own_modes and args.mode_labels:
        modes = np.load(args.mode_labels); own = set(int(m) for m in args.own_modes.split(","))
        class_indices = [idx[np.isin(modes[idx], list(own))] for idx in class_indices]
        print(f"mode-split: own modes {sorted(own)} -> {sum(len(i) for i in class_indices)} points", flush=True)
    if args.train_idx:                 # explicit client partition (e.g. Dirichlet, Hsu et al. 2019)
        keep = np.load(args.train_idx)
        class_indices = [idx[np.isin(idx, keep)] for idx in class_indices]
        print(f"train-idx: {sum(len(i) for i in class_indices)} points", flush=True)
    if args.shard:
        si, sn = (int(v) for v in args.shard.split(":"))
        class_indices = [idx[si::sn] for idx in class_indices]
        print(f"shard {si}:{sn} -> {sum(len(i) for i in class_indices)} points", flush=True)

    # multi-bandwidth from the global latent scale (median pairwise distance)
    # seeded: the bandwidths are part of the shared public specification (identical for every client)
    sub = latents[torch.randperm(len(latents), device=device, generator=torch.Generator(device=device).manual_seed(0))[:2000]]
    med = float(torch.cdist(sub, sub).median())
    bws = [med * f for f in (0.1, 0.25, 0.5, 1.0, 2.0)]
    print(f"dim={dim} classes={num_classes} med_pair={med:.3f} bws="
          f"{[round(b,2) for b in bws]}", flush=True)

    own_classes = [int(c) for c in args.own_classes.split(",")] if args.own_classes else None
    class_probs = None
    if args.class_probs:
        class_probs = np.array([float(x) for x in args.class_probs.split(",")], dtype=np.float64)
        class_probs /= class_probs.sum()

    probe_gen = torch.Generator(device="cpu").manual_seed(args.probe_seed)
    eps_probe = torch.randn(num_classes, args.n_probe, dim, generator=probe_gen).to(device)

    torch.manual_seed(args.init_seed)
    gk = dict(num_classes=num_classes, noise_dim=dim, latent_dim=dim,
              hidden_dim=args.hidden_dim, num_layers=args.num_layers)
    if args.generator == "clrg":
        err = _theorem_b_selftest(device)
        print(f"Theorem 2 self-test passed (max err {err:.1e}): weight-avg == function-avg", flush=True)
        gen = CLRG(num_classes=num_classes, noise_dim=dim, latent_dim=dim,
                   feat_width=args.feat_width, feat_seed=args.feat_seed).to(device)
        dp_gen = torch.Generator(device="cpu").manual_seed(args.dp_noise_seed)
        mu, A = [], []
        for idx in (pooled_indices if args.shared_moments else class_indices):
            zc = latents[torch.from_numpy(idx).to(device)]
            if args.dp_eps > 0:  # Gaussian mechanism on per-class moments
                Cn = float(zc.norm(dim=1).median() * 2)
                zc = zc * (Cn / zc.norm(dim=1, keepdim=True)).clamp(max=1.0)
                n = len(zc); delta = 1e-5
                s_mu = Cn * np.sqrt(2 * np.log(1.25 / delta)) / (n * args.dp_eps / 2)
                s_S = Cn ** 2 * np.sqrt(2 * np.log(1.25 / delta)) / (n * args.dp_eps / 2)
                m = zc.mean(0) + s_mu * torch.randn(dim, generator=dp_gen).to(device)
                cov = torch.cov(zc.T) + s_S * torch.randn(dim, dim, generator=dp_gen).to(device)
                cov = 0.5 * (cov + cov.T) + 1e-3 * torch.eye(dim, device=device)
            else:
                m = zc.mean(0)
                cov = torch.cov(zc.T) + 1e-4 * torch.eye(dim, device=device)
            if args.res_ref == "none":     # ablation: no reference at all, G = W phi
                m = torch.zeros_like(m)
            mu.append(m)
            if args.res_ref == "affine":   # ablation: diagonal reference for CLRG
                cov = torch.diag(torch.diag(cov))
            if args.res_ref in ("mean", "none"):
                A.append(torch.eye(dim, device=device) if args.res_ref == "mean" else torch.zeros(dim, dim, device=device))
            else:
                A.append(bures_sqrt(cov))
        gen.set_reference_bures(torch.stack(mu), torch.stack(A))
        if args.init_ckpt:                 # FedAvg warm start
            gen.load_state_dict(torch.load(args.init_ckpt, map_location=device, weights_only=False)["model"])
    elif args.generator == "resmlp" and args.res_ref == "bures":
        gen = BuresResidualMLPGenerator(zero_init=args.res_zero_init, **gk).to(device)
        mu, A = [], []
        for idx in class_indices:
            zc = latents[torch.from_numpy(idx).to(device)]
            mu.append(zc.mean(0))
            cov = torch.cov(zc.T) + 1e-4 * torch.eye(dim, device=device)
            A.append(bures_sqrt(cov))
        gen.set_reference_bures(torch.stack(mu), torch.stack(A))
    elif args.generator == "resmlp":
        gen = ResidualMLPGenerator(zero_init=args.res_zero_init, **gk).to(device)
        if args.res_ref == "affine":
            mu = torch.stack([latents[torch.from_numpy(idx).to(device)].mean(0) for idx in class_indices])
            sd = torch.stack([latents[torch.from_numpy(idx).to(device)].std(0) for idx in class_indices])
            gen.set_reference_moments(mu, sd.clamp_min(1e-3))
    else:
        gen = MLPGenerator(**gk).to(device)

    # independent final-layer init / frozen shared trunk
    if args.last_reinit_seed >= 0:
        torch.manual_seed(args.last_reinit_seed)
        last = gen.mlp[-1]
        torch.nn.init.kaiming_uniform_(last.weight, a=5 ** 0.5)
        torch.nn.init.zeros_(last.bias)
    if args.train_last_only:
        for p_ in gen.parameters():
            p_.requires_grad_(False)
        for p_ in gen.mlp[-1].parameters():
            p_.requires_grad_(True)

    if args.least_action > 0:
        assert args.generator == "clrg", "--least-action is defined for the CLRG head"
        data_energy = float(np.mean([((train_z[train_y == c] - train_z[train_y == c].mean(0)) ** 2).sum(-1).mean()
                                     for c in range(num_classes)]))
    if args.feat_kernel > 0:
        feat_net = image_features(args.ae_dir, dim, device)
        with torch.no_grad():
            real_feat = torch.cat([feat_net(latents[i:i + 1000]) for i in range(0, len(latents), 1000)])
            fsub = real_feat[torch.randperm(len(real_feat), device=device,
                                            generator=torch.Generator(device=device).manual_seed(0))[:2000]]
            fmed = float(torch.cdist(fsub, fsub).median())
        fbws = [fmed * f for f in (0.25, 0.5, 1.0, 2.0)]
        print(f"feature kernel: dim {real_feat.shape[1]} med_pair={fmed:.3f}", flush=True)
    torch.manual_seed(args.data_seed)
    rng = np.random.default_rng(args.data_seed)
    opt = torch.optim.AdamW([p_ for p_ in gen.parameters() if p_.requires_grad],
                            lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    def real_idx(c, n):
        return torch.from_numpy(class_indices[c][rng.integers(0, len(class_indices[c]), n)]).to(device)

    @torch.no_grad()
    def record_probe():
        outs = []
        for c in range(num_classes):
            lbl = torch.full((args.n_probe,), c, dtype=torch.long, device=device)
            om = torch.ones(args.n_probe, device=device)
            outs.append(gen(eps_probe[c], lbl, om).cpu().numpy())
        return np.stack(outs)

    probe_steps, probe_out = [], []
    for st in range(args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, st / max(1, args.warmup_steps))
            if args.lr_decay == "cosine" and st > args.warmup_steps:
                g["lr"] = args.lr * 0.5 * (1 + np.cos(np.pi * (st - args.warmup_steps) / (args.steps - args.warmup_steps)))
        if st % args.probe_every == 0:
            probe_steps.append(st); probe_out.append(record_probe())
        if st == args.steps:
            break
        if args.train_idx:
            cnt = np.array([len(i) for i in class_indices], np.float64)
            classes = rng.choice(num_classes, size=min(args.dir_active, int((cnt > 0).sum())),
                                 replace=False, p=cnt / cnt.sum())
        elif class_probs is not None:
            classes = rng.choice(num_classes, size=min(args.dir_active, (class_probs > 0).sum()),
                                 replace=False, p=class_probs)
        elif own_classes is not None:
            classes = own_classes
        elif args.class_subsample > 0:
            classes = rng.choice(num_classes, args.class_subsample, replace=False)
        else:
            classes = range(num_classes)
        opt.zero_grad(set_to_none=True)
        loss = torch.tensor(0.0, device=device)
        nc = 0
        for c in classes:
            eps = torch.randn(args.batch, dim, device=device)
            lbl = torch.full((args.batch,), c, dtype=torch.long, device=device)
            x = gen(eps, lbl, torch.ones(args.batch, device=device))
            yi = real_idx(int(c), args.batch)
            lc = mmd2(x, latents[yi], bws)
            if args.feat_kernel > 0:
                lc = lc + args.feat_kernel * mmd2(feat_net(x), real_feat[yi], fbws, gram=True)
            if args.least_action > 0:
                resid = x - (gen.ref_mu[c] + eps @ gen.ref_A[c].T)
                lc = lc + args.least_action * resid.pow(2).sum(-1).mean() / data_energy
            (lc / len(classes)).backward()      # per-class backward: same gradient, one class graph in memory
            loss = loss + lc.detach()
            nc += 1
        loss = loss / nc
        torch.nn.utils.clip_grad_norm_(gen.parameters(), args.grad_clip)
        opt.step()
        if st % 500 == 0:
            print(f"[{st}/{args.steps}] mmd2={float(loss):.5f}", flush=True)

    torch.save({"model": gen.state_dict(), "args": vars(args)}, args.out_dir / "ckpt_final.pt")
    np.savez(args.out_dir / "probe_trajectory.npz",
             steps=np.array(probe_steps), outputs=np.stack(probe_out),
             eps_probe=eps_probe.cpu().numpy())
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
