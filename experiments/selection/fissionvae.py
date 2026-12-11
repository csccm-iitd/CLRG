"""FissionVAE (Hu et al., IJCAI 2025) and FedVAE under the CLRG federated partitions.

Reimplemented from the paper (the official repository is not available). Non-hierarchical
"+L+D" variant: one encoder aggregated over all clients, one decoder branch per client
group aggregated within the group, and a per-group Gaussian prior N(mu_j, I) with the
"wave" mean (1s on a contiguous block of d/k coordinates), the paper's best encoding.
FedVAE is the same model with one shared decoder and an N(0, I) prior. Likelihood:
Gaussian with one shared, learned variance. Every client takes part in every round and
FedAvg weights are local sample counts. The encoder/decoder are the convolutional nets of
our CIFAR autoencoder (cifar_ae.CifarConvAE), so FissionVAE has the same capacity.

In the label-skew partitions every client holds a different label distribution, so each
client is its own group (one decoder branch per client).

Every --eval-every rounds the script samples 10k images (group j with probability n_j / n,
z ~ N(mu_j, I), decoded by branch j) and logs clean-FID / KID against the CIFAR-10 test set,
with the bytes each client has uploaded so far.

Usage:
  fissionvae.py train --partition k5|k10|dir0.3_d0 --method fission|fedvae --out DIR
  fissionvae.py clrg  --partition k5|dir0.3_d0      # pixel FID of the one-round CLRG merge
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cifar_ae import CifarConvAE  # noqa: E402
from realistic_merge_groups import _feats, _fid_from_feats, decode, DEV  # noqa: E402
from cleanfid import fid  # noqa: E402

DATA = Path(os.environ.get("CLRG_DATA", "data"))
AE_DIR = ROOT / "outputs/selection/cifar/ae_d64/current"
REB = ROOT / "outputs/selection/appendix"
CACHE = ROOT / "outputs/selection/fissionvae"


def cifar():
    from torchvision import datasets
    tr = datasets.CIFAR10(DATA / "torchvision", train=True, download=False)
    te = datasets.CIFAR10(DATA / "torchvision", train=False, download=False)
    return (tr.data, np.asarray(tr.targets)), (te.data, np.asarray(te.targets))


def partition(name, y):
    """Client index lists, identical to the CLRG runs (same classes / same idx files)."""
    if name == "k5":
        return [np.flatnonzero(np.isin(y, [2 * c, 2 * c + 1])) for c in range(5)]
    if name == "k10":
        return [np.flatnonzero(y == c) for c in range(10)]
    a, d = name[3:].split("_d")                       # dir0.3_d0
    dd = REB / f"feddirall_a{float(a)}_d{d}"
    return [np.load(dd / f"idx_client_{i}.npy") for i in range(10)]


def real_feats(te_x):
    f = CACHE / "cifar10_test_feats.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, _feats(torch.from_numpy(te_x).permute(0, 3, 1, 2).contiguous()))
    return np.load(f)


def metrics(u8, rf):
    g = _feats(u8)
    return _fid_from_feats(g, rf), float(fid.kernel_distance(rf, g)) * 1e3


class VAE(nn.Module):
    def __init__(self, d, groups, prior):
        super().__init__()
        ae = CifarConvAE(d)
        self.enc = ae.encoder
        self.enc[-1] = nn.Linear(512, 2 * d)            # mean and log-variance
        self.dec = nn.ModuleList([copy.deepcopy(ae.decoder) for _ in range(groups)])
        self.log_s2 = nn.Parameter(torch.tensor(-4.0))  # shared pixel variance
        mu = torch.zeros(groups, d)
        if prior == "wave":
            b = d // groups
            for j in range(groups):
                mu[j, j * b:(j + 1) * b] = 1.0
        self.register_buffer("mu", mu)

    def loss(self, x, j):
        m, lv = self.enc(x).chunk(2, 1)
        z = m + (0.5 * lv).exp() * torch.randn_like(m)
        xh = self.dec[j](z)
        rec = 0.5 * ((x - xh) ** 2 / self.log_s2.exp() + self.log_s2).flatten(1).sum(1)
        kl = 0.5 * ((m - self.mu[j]) ** 2 + lv.exp() - 1 - lv).sum(1)
        return (rec + kl).mean()

    @torch.no_grad()
    def sample(self, n_per_group):
        out = []
        for j, n in enumerate(n_per_group):
            for i in range(0, n, 1000):
                z = self.mu[j] + torch.randn(min(1000, n - i), self.mu.shape[1], device=self.mu.device)
                out.append((self.dec[j](z).clamp(0, 1) * 255).byte().cpu())
        return torch.cat(out)


def nbytes(mods):
    return 4 * sum(p.numel() for m in mods for p in (m.parameters() if isinstance(m, nn.Module) else [m]))


def train(a):
    (trx, try_), (tex, _) = cifar()
    rf = real_feats(tex)
    parts = partition(a.partition, try_)
    X = torch.from_numpy(trx).permute(0, 3, 1, 2).float().div(255).to(DEV)
    k = len(parts); groups = k if a.method == "fission" else 1
    grp = list(range(k)) if a.method == "fission" else [0] * k
    torch.manual_seed(a.seed)
    glob = VAE(a.latent, groups, "wave" if a.method == "fission" else "zero").to(DEV)
    n = np.array([len(p) for p in parts], float)
    up = nbytes([glob.enc, glob.dec[0], glob.log_s2])  # per client per round (one branch)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a")
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    t0 = time.time()
    l = torch.tensor(float('nan'))
    for r in range(1, a.rounds + 1):
        states = []
        for c, idx in enumerate(parts):
            loc = copy.deepcopy(glob)
            opt = torch.optim.Adam(loc.parameters(), lr=a.lr)
            for _ in range(a.local_epochs):
                perm = torch.from_numpy(idx[torch.randperm(len(idx), generator=g).numpy()])
                for i in range(0, len(perm) - a.bs + 1, a.bs):
                    l = loc.loss(X[perm[i:i + a.bs].to(DEV)], grp[c])
                    opt.zero_grad(set_to_none=True); l.backward(); opt.step()
            states.append(loc.state_dict())
        new = glob.state_dict()
        for key in new:
            if key == "mu":
                continue
            if key.startswith("dec."):              # branch j: average over its group only
                j = int(key.split(".")[1]); mem = [c for c in range(k) if grp[c] == j]
            else:
                mem = list(range(k))
            w = torch.tensor(n[mem] / n[mem].sum(), device=DEV, dtype=torch.float32)
            new[key] = sum(wi * states[c][key].float() for wi, c in zip(w, mem))
        glob.load_state_dict(new)
        if r % a.eval_every == 0 or r == a.rounds or r in (1, 2, 5):
            glob.eval()
            per_g = np.bincount(grp, weights=n, minlength=groups)
            ng = np.floor(a.n_eval * per_g / per_g.sum()).astype(int); ng[0] += a.n_eval - ng.sum()
            torch.manual_seed(4242)
            f, kd = metrics(glob.sample(ng), rf)
            rec = dict(round=r, fid=f, kid=kd, upload_MB_per_client=r * up / 1e6,
                       upload_MB_total=r * up * k / 1e6, loss=float(l.detach()), sec=time.time() - t0)
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            glob.train()
    torch.save(dict(model=glob.state_dict(), args=vars(a)), out / "ckpt_final.pt")


def clrg(a):
    """One-round CLRG merge for the same partition, decoded by the public autoencoder."""
    from merge_eval import load_gen
    from cifar_ae import CifarConvAE as AE
    (trx, try_), (tex, _) = cifar()
    rf = real_feats(tex)
    S = ROOT / "outputs/selection" / (a.tag or "")
    if a.partition == "k5":
        cdir = S / "fed_noniid_clrg"
    elif a.partition == "k10":
        cdir = S / "fed_k10"
    else:
        al, d = a.partition[3:].split("_d"); cdir = S / f"appendix/feddirall_a{float(al)}_d{d}"
    ae_dir = Path(a.ae_dir) if a.ae_dir else AE_DIR
    parts = partition(a.partition, try_)
    paths = [cdir / f"client_{i}/ckpt_final.pt" for i in range(len(parts))]
    gens = [load_gen(p, DEV)[0] for p in paths]
    C = torch.tensor(np.stack([np.bincount(try_[p], minlength=10) for p in parts]), dtype=torch.float32, device=DEV)
    wn = C / C.sum(0).clamp_min(1e-9)
    merged = load_gen(paths[0], DEV)[0]
    for name in ("W", "ref_mu", "ref_A"):
        T = torch.stack([getattr(g, name).data for g in gens])
        getattr(merged, name).data.copy_((wn.view(*wn.shape, *[1] * (T.dim() - 2)) * T).sum(0))
    up = 4 * sum(getattr(gens[0], nm).numel() for nm in ("W", "ref_mu", "ref_A"))
    ck = torch.load(ae_dir / "ae_final.pt", map_location=DEV, weights_only=False)
    ae = AE(64).to(DEV); ae.load_state_dict(ck["model"] if "model" in ck else ck); ae.eval()
    torch.manual_seed(4242)
    y = torch.arange(10, device=DEV).repeat_interleave(a.n_eval // 10)   # CIFAR is class-balanced
    with torch.no_grad():
        z = merged(torch.randn(len(y), 64, device=DEV), y, torch.ones(len(y), device=DEV))
    f, kd = metrics(decode(ae, z.cpu().numpy()), rf)
    rz = np.load(ae_dir / "test_latents.npy")
    ff, fk = metrics(decode(ae, rz), rf)                 # autoencoder floor (test reconstructions)
    rec = dict(partition=a.partition, method="clrg_one_round", ae=str(ae_dir), tag=a.tag, round=1, fid=f, kid=kd,
               upload_MB_per_client=up / 1e6, upload_MB_total=up * len(parts) / 1e6,
               ae_floor_fid=ff, ae_floor_kid=fk)
    print(json.dumps(rec))
    out = CACHE / ("clrg" + (f"_{a.tag}" if a.tag else "")); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.partition}.json").write_text(json.dumps(rec))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "clrg"])
    p.add_argument("--partition", required=True); p.add_argument("--method", default="fission",
                                                                 choices=["fission", "fedvae"])
    p.add_argument("--out"); p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-epochs", type=int, default=5); p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--latent", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=10); p.add_argument("--n-eval", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ae-dir", help="clrg mode: autoencoder the clients used (default: ae_d64/current)")
    p.add_argument("--tag", default="", help="clrg mode: subfolder of outputs/selection holding the arms, e.g. pub100")
    a = p.parse_args()
    train(a) if a.mode == "train" else clrg(a)
