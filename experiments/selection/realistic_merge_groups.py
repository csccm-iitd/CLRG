"""Table 6: pixel FID/KID over independent k-model merge groups."""
from __future__ import annotations
import argparse, os, sys, tempfile
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "references" / "base"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402
from merge_eval import (load_gen, gen_samples, avg_state, reference_samples,  # noqa: E402
                        variance_ratio)
from precision_recall import precision_recall  # noqa: E402
from cifar_ae import CifarConvAE  # noqa: E402
from cleanfid import fid  # noqa: E402
from PIL import Image  # noqa: E402

DEV = torch.device("cuda")
SCRATCH = Path(os.environ.get("SCRATCH_DIR", tempfile.gettempdir())) / "fid_groups"


@torch.no_grad()
def decode(ae, z, bs=512):
    out = []
    for i in range(0, len(z), bs):
        x = ae.decode(torch.as_tensor(z[i:i + bs], device=DEV, dtype=torch.float32))
        out.append((x.clamp(0, 1) * 255).byte().cpu())
    return torch.cat(out)


def save_pngs(u8, name):
    d = SCRATCH / name
    if d.exists():
        for f in d.glob("*.png"):
            f.unlink()
    d.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(u8.permute(0, 2, 3, 1).numpy()):
        Image.fromarray(im).save(d / f"{i:05d}.png")
    return str(d)


# In-memory clean-FID/KID: same feature extractor, resize and scaling as
# cleanfid's folder API, without the PNG round-trip. Check with --validate.
_RESIZE, _MODEL, _POOL = None, None, None


def _feats(u8, bs=64):
    """[N,3,H,W] uint8 tensor -> Inception features [N, 2048] (numpy)."""
    global _RESIZE, _MODEL, _POOL
    if _MODEL is None:
        _MODEL = fid.build_feature_extractor("clean", DEV)
        _RESIZE = fid.build_resizer("clean")
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(16)
    arr = u8.permute(0, 2, 3, 1).numpy()
    res = list(_POOL.map(_RESIZE, arr))                 # PIL bicubic -> 299x299
    out = []
    for i in range(0, len(res), bs):
        b = np.stack(res[i:i + bs]).transpose(0, 3, 1, 2).astype(np.float32)
        out.append(fid.get_batch_features(torch.from_numpy(b), _MODEL, DEV))
    return np.concatenate(out)


def _fid_from_feats(f1, f2):
    """Frechet distance via symmetric eigendecomposition (matches scipy sqrtm)."""
    m1, s1 = f1.mean(0), np.cov(f1, rowvar=False)
    m2, s2 = f2.mean(0), np.cov(f2, rowvar=False)
    t1 = torch.as_tensor(s1, device=DEV, dtype=torch.float64)
    t2 = torch.as_tensor(s2, device=DEV, dtype=torch.float64)
    w, v = torch.linalg.eigh(t1)
    a = (v * w.clamp_min(0).sqrt()) @ v.T                      # S1^{1/2}
    tr = torch.linalg.eigvalsh(a @ t2 @ a).clamp_min(0).sqrt().sum()
    dm = torch.as_tensor(m1 - m2, device=DEV, dtype=torch.float64)
    return float(dm @ dm + t1.trace() + t2.trace() - 2 * tr)


def pixel_metrics(ae, samp, real_feats):
    """Decode latent samples -> pixel FID and KID(x1e3) against cached real feats."""
    u8 = decode(ae, samp.reshape(-1, samp.shape[-1]).cpu().numpy())
    g = _feats(u8)
    f = _fid_from_feats(g, real_feats)
    try:
        np.random.seed(0); k = float(fid.kernel_distance(real_feats, g)) * 1e3   # clean-fid KID draws subsets from numpy's global RNG
    except Exception as e:      # KID must not sink the run
        print("  [KID failed]", e); k = float("nan")
    return f, k


def latent_metrics(samp, real_latent, tz, ty):
    """Latent-space precision, recall (k=5), variance ratio."""
    d = samp.shape[-1]
    g = samp.reshape(-1, d)
    g = g[torch.randperm(len(g), generator=torch.Generator().manual_seed(0))[:len(real_latent)]]   # seeded
    p, r = precision_recall(g, real_latent)
    v = variance_ratio(samp, tz, ty)
    return p, r, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "outputs/selection/merge_clrg64pc_w2048")
    ap.add_argument("--ae-ckpt", type=Path,
                    default=ROOT / "outputs/selection/cifar/ae_d64/current/ae_final.pt")
    ap.add_argument("--ae-dir", type=Path,
                    default=ROOT / "outputs/selection/cifar/ae_d64/current")
    ap.add_argument("--arm", default="refdi")
    ap.add_argument("--groups", type=int, default=6)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="separate PNG scratch dir (for parallel runs)")
    ap.add_argument("--validate", action="store_true",
                    help="cross-check the in-memory FID/KID against cleanfid's folder API")
    args = ap.parse_args()
    if args.tag:
        global SCRATCH
        SCRATCH = SCRATCH.parent / f"fid_groups_{args.tag}"

    tz = np.load(args.ae_dir / "test_latents.npy"); ty = np.load(args.ae_dir / "test_labels.npy")
    nc, d = int(ty.max()) + 1, tz.shape[1]
    ae = CifarConvAE(latent_dim=d).to(DEV).eval()
    sd = torch.load(args.ae_ckpt, map_location=DEV, weights_only=False)
    ae.load_state_dict(sd["model"] if "model" in sd else sd)

    # decoded-real features (extracted once) + FID floor (real-half vs real)
    real_u8 = decode(ae, tz[:args.n])
    real_dir = _feats(real_u8)
    half = len(real_u8) // 2
    floor = _fid_from_feats(_feats(real_u8[half:]), real_dir)
    if args.validate:           # cross-check the in-memory path against the folder API
        d_a, d_b = save_pngs(real_u8, "real"), save_pngs(real_u8[half:], "realb")
        ref_floor = fid.compute_fid(d_b, d_a, mode="clean", num_workers=8, verbose=False)
        ref_kid = fid.compute_kid(d_b, d_a, mode="clean", num_workers=8, verbose=False) * 1e3
        kid_fast = float(fid.kernel_distance(real_dir, _feats(real_u8[half:]))) * 1e3
        print(f"[validate] FID  in-memory {floor:.4f}  vs folder API {ref_floor:.4f}")
        print(f"[validate] KID  in-memory {kid_fast:.4f}  vs folder API {ref_kid:.4f}", flush=True)
    real_latent = torch.from_numpy(np.concatenate([tz[ty == c][:400] for c in range(nc)])).float().to(DEV)

    npc = args.n // nc
    eps = torch.randn(nc, npc, d, generator=torch.Generator().manual_seed(4242)).to(DEV)

    paths = sorted(args.run.glob(f"{args.arm}_ds*/ckpt_final.pt"))
    gens = [load_gen(p, DEV)[0] for p in paths]
    sds = [{kk: v.clone() for kk, v in g.state_dict().items()} for g in gens]
    N = len(gens)
    print(f"CIFAR d={d}  N={N} CLRG models  |  {args.groups} groups of k={args.k}  |  "
          f"n={args.n}  FID floor={floor:.2f}\n", flush=True)

    # --- per-model metrics (once) ---
    print("per-model (members):  FID    KID*1e3   P     R    var", flush=True)
    m_fid, m_kid, m_p, m_r, m_v = [], [], [], [], []
    for i, g in enumerate(gens):
        s = gen_samples(g, eps)
        f, k = pixel_metrics(ae, s, real_dir); p, r, v = latent_metrics(s, real_latent, tz, ty)
        m_fid.append(f); m_kid.append(k); m_p.append(p); m_r.append(r); m_v.append(v)
        print(f"  model {i:2d}          {f:6.2f}  {k:6.2f}  {p:.3f}  {r:.3f}  {v:.3f}", flush=True)
    m_fid, m_kid, m_p, m_r, m_v = map(np.array, (m_fid, m_kid, m_p, m_r, m_v))

    # --- reference (Bures, W=0), once ---
    ref_s = reference_samples(gens[0], eps)
    rf, rk = pixel_metrics(ae, ref_s, real_dir); rp, rr, rv = latent_metrics(ref_s, real_latent, tz, ty)
    print(f"\nBures reference:     {rf:6.2f}  {rk:6.2f}  {rp:.2f}  {rr:.2f}  {rv:.2f}\n", flush=True)

    def ms(a, p=2):
        a = np.asarray(a)
        return f"{a.mean():.{p}f}±{a.std():.{p}f}"

    work = load_gen(paths[0], DEV)[0]

    def run_groups(label, idx_list):
        """Merge each index set; print per-group rows and the aggregate."""
        print(f"\n--- {label} ({len(idx_list)} groups of k={args.k}) ---")
        print("group  members            merge:  FID    KID*1e3    P      R     var   | memberFID  win?",
              flush=True)
        gf, gk, gp, gr, gv, mfid, wins = [], [], [], [], [], [], 0
        for gi, idx in enumerate(idx_list):
            work.load_state_dict(avg_state([sds[i] for i in idx]))
            s = gen_samples(work, eps)
            f, kk = pixel_metrics(ae, s, real_dir); p, r, v = latent_metrics(s, real_latent, tz, ty)
            mf = m_fid[idx].mean()
            win = (f < mf) and (f < rf)        # beats members AND reference on FID
            wins += int(win)
            gf.append(f); gk.append(kk); gp.append(p); gr.append(r); gv.append(v); mfid.append(mf)
            print(f"  {gi}    {str(sorted(np.asarray(idx).tolist())):18s}    {f:6.2f}  {kk:6.2f}  "
                  f"{p:.3f}  {r:.3f}  {v:.3f}   |  {mf:6.2f}   {'YES' if win else 'no'}", flush=True)
        gf, gk, gp, gr, gv, mfid = map(np.array, (gf, gk, gp, gr, gv, mfid))
        ng = len(idx_list)
        print("=" * 78)
        name = f"{Path(args.run).name}/{label}"
        record("realistic", f"{name}/merge", fid_sd=np.std(gf), fid=np.mean(gf), kid=np.mean(gk), P=np.mean(gp), R=np.mean(gr), var=np.mean(gv))
        record("realistic", f"{name}/members", fid_sd=np.std(m_fid), fid=np.mean(m_fid), kid=np.mean(m_kid), P=np.mean(m_p), R=np.mean(m_r))
        record("realistic", f"{name}/reference", floor=floor, fid=rf, kid=rk, P=rp, R=rr)
        print(f"MERGE      (n={ng} groups):  FID {ms(gf)}   KID {ms(gk)}   "
              f"P {ms(gp,3)}  R {ms(gr,3)}  var {ms(gv,3)}")
        print(f"MEMBERS    (N={N} models):    FID {ms(m_fid)}   KID {ms(m_kid)}   "
              f"P {ms(m_p,3)}  R {ms(m_r,3)}  var {ms(m_v,3)}")
        print(f"REFERENCE  (Bures, free):    FID {rf:11.2f}   KID {rk:11.2f}   "
              f"P {rp:11.3f}  R {rr:11.3f}  var {rv:11.3f}")
        print("=" * 78)
        print(f"merge beats BOTH members & reference on FID in {wins}/{ng} groups; "
              f"KID merge {gk.mean():.2f} vs members {m_kid.mean():.2f} vs ref {rk:.2f}")
        # paired: each merge against the mean of its own members
        dpair, dref = mfid - gf, rf - gf        # >0 = merge better
        print(f"paired (member_mean - merge) FID = {ms(dpair)}  "
              f"({dpair.mean()/max(dpair.std(),1e-9):.1f} sigma, positive in {int((dpair>0).sum())}/{ng})")
        print(f"       (reference   - merge) FID = {ms(dref)}  "
              f"(positive in {int((dref>0).sum())}/{ng})")
        print(f"mean merge FID is {(m_fid.mean()-gf.mean())/m_fid.mean()*100:+.1f}% vs members and "
              f"{(rf-gf.mean())/rf*100:+.1f}% vs reference (positive = better/lower FID).", flush=True)

    # disjoint groups: no model appears in two merges
    if N >= 2 * args.k:
        perm = np.random.default_rng(args.seed).permutation(N)
        disj = [perm[i * args.k:(i + 1) * args.k] for i in range(N // args.k)]
        run_groups("DISJOINT groups (fully independent: no shared members)", disj)

    # bootstrapped k-subsets
    rng = np.random.default_rng(args.seed)
    run_groups("BOOTSTRAPPED k-subsets", [rng.choice(N, args.k, replace=False)
                                          for _ in range(args.groups)])


if __name__ == "__main__":
    main()
