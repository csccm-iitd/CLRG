"""Story figures: real quantities from stored checkpoints (outputs/selection/sg2w_models/ffhq/{std,clrg}/refdi_ds0..3).
FFHQ StyleGAN2 W-space (d=512), k=4 members, eps = 4000 x 512 (seed 4242, same as experiments/selection/law_across.py).
Writes outputs/camera_ready/story/story_cache.npz and records group story_weights / story_maps (new groups only)."""
import itertools, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "references" / "base"), str(ROOT / "experiments" / "selection"), str(ROOT / "tools")]
import types; sys.modules.setdefault("ot", types.ModuleType("ot"))  # POT not needed here
from merge_eval import load_gen, avg_state  # noqa: E402
from record import record  # noqa: E402

DEV = "cpu"
RUN = ROOT / "outputs/selection/sg2w_models/ffhq"
eps = torch.randn(4000, 512, generator=torch.Generator().manual_seed(4242))
L, O = torch.zeros(4000, dtype=torch.long), torch.ones(4000)
out = {}
for arm in ("std", "clrg"):
    gs = [load_gen(RUN / arm / f"refdi_ds{i}" / "ckpt_final.pt", DEV)[0] for i in range(4)]
    sds = [{k: v.clone() for k, v in g.state_dict().items()} for g in gs]
    avg = load_gen(RUN / arm / "refdi_ds0" / "ckpt_final.pt", DEV)[0]
    avg.load_state_dict(avg_state(sds))
    with torch.no_grad():
        Y = [g(eps, L, O).double() for g in gs]; Ya = avg(eps, L, O).double()
    C = [y - y.mean(0) for y in Y]; Ca = Ya - Ya.mean(0)
    v = np.mean([float(c.pow(2).mean()) for c in C])
    R = np.eye(4)
    for i, j in itertools.combinations(range(4), 2):
        R[i, j] = R[j, i] = float((C[i] * C[j]).mean() / (C[i].pow(2).mean() * C[j].pow(2).mean()).sqrt())
    rho = R[np.triu_indices(4, 1)].mean()
    kept = float(Ca.pow(2).mean()) / v
    out[f"{arm}_R"] = R
    out[f"{arm}_Y"] = np.stack([y[:400].numpy() for y in Y]).astype(np.float32)   # [4,400,512]
    out[f"{arm}_Ya"] = Ya[:400].numpy().astype(np.float32)
    out[f"{arm}_sd"] = np.float64(v ** .5)
    out[f"{arm}_mean_members"] = np.mean([y.mean(0).numpy() for y in Y], 0)
    out[f"{arm}_mean_avg"] = Ya.mean(0).numpy()
    record("story_maps", f"ffhq_{arm}", rho=rho, law=(1 + 3 * rho) / 4, kept=kept,
           sd_member=v ** .5, rho_min=R[np.triu_indices(4, 1)].min(), rho_max=R[np.triu_indices(4, 1)].max())
    # ---- per-stage energy E||h||^2 / width of the weight-average vs the members (second moment, centred over eps)
    def stages(g):
        acts, hooks = [], []
        if arm == "std":
            hooks = [m.register_forward_hook(lambda m, i, o: acts.append(o)) for m in g.mlp if isinstance(m, torch.nn.ReLU)]
        with torch.no_grad():
            y = g(eps, L, O).double()
        for h in hooks:
            h.remove()
        e = [float((a.double() - a.double().mean(0)).pow(2).mean()) for a in acts]
        return e + [float((y - y.mean(0)).pow(2).mean())]
    Em = np.array([stages(g) for g in gs]); Ea = np.array(stages(avg))
    out[f"{arm}_E_members"] = Em; out[f"{arm}_E_avg"] = Ea
    if arm == "clrg":      # frozen feature map and the learned head term separately
        with torch.no_grad():
            x = torch.cat([eps, gs[0].class_emb_w[L]], -1)
            f = torch.relu(torch.relu(x @ gs[0].phi_w1.T + gs[0].phi_b1) @ gs[0].phi_w2.T + gs[0].phi_b2)
            head_m = [(f @ g.W[0].T).double() for g in gs]; head_a = (f @ avg.W[0].T).double()
        hm = np.mean([float((h - h.mean(0)).pow(2).mean()) for h in head_m]); ha = float((head_a - head_a.mean(0)).pow(2).mean())
        out["clrg_head_energy"] = np.array([hm, ha]); out["clrg_phi_energy"] = float((f - f.mean(0)).pow(2).mean())
        record("story_weights", "clrg_headterm", var_member_head=hm, var_avg_head=ha, ratio=ha / hm,
               var_member_total=float(np.mean(Em[:, -1])), var_avg_total=float(Ea[-1]))
    else:
        for l in range(Em.shape[1]):
            record("story_weights", f"std_stage{l+1}", var_member=Em[:, l].mean(), var_avg=Ea[l], ratio=Ea[l] / Em[:, l].mean())
    # ---- weight matrices
    if arm == "std":
        Ws = [sd["mlp.2.weight"].double().numpy() for sd in sds]           # hidden layer 2: 256 x 256
        name = "std_mlp2"
    else:
        Ws = [sd["W"][0].double().numpy() for sd in sds]                   # head: 512 x 2048
        name = "clrg_head"
    Wa = np.mean(Ws, 0)
    out[f"{name}_W"] = np.stack(Ws)[:, :256, :256].astype(np.float32); out[f"{name}_Wa"] = Wa[:256, :256].astype(np.float32)
    nm = np.mean([np.linalg.norm(w) for w in Ws]); na = np.linalg.norm(Wa)
    S = [np.linalg.svd(w, compute_uv=False) for w in Ws]; Sa = np.linalg.svd(Wa, compute_uv=False)
    out[f"{name}_S"] = np.stack(S); out[f"{name}_Sa"] = Sa
    cos = [float((Ws[i] * Ws[j]).sum() / (np.linalg.norm(Ws[i]) * np.linalg.norm(Ws[j]))) for i, j in itertools.combinations(range(4), 2)]
    record("story_weights", name, shape0=Ws[0].shape[0], shape1=Ws[0].shape[1], fro_member=nm, fro_avg=na, fro_ratio=na / nm,
           cos_pair_mean=np.mean(cos), sv1_member=np.mean([s[0] for s in S]), sv1_avg=Sa[0], vmin=-1, vmax=1)
np.savez(ROOT / "outputs/camera_ready/story/story_cache.npz", **out)
print({k: (v.shape if hasattr(v, "shape") else v) for k, v in out.items()})
