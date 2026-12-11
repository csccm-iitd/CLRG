#!/usr/bin/env python3
"""Emit the job list that regenerates every trained model behind the paper's tables.

Seed protocol (explicit, so the paper can state it exactly):
  * independent arms:  --init-seed s --data-seed s   (init, noise and data order all differ)
  * shared-init arms:  --init-seed 0 --data-seed s   (init shared; noise and data order differ)
  * CLRG arms: W starts at zero, so --init-seed has no effect; models differ by --data-seed.
`--data-seed` seeds both the training-noise draws and the minibatch order.

    python scripts/regen/make_jobs.py --stage cifar > jobs_cifar.txt
    python scripts/regen/make_jobs.py --stage ffhq  > jobs_ffhq.txt
    python scripts/regen/make_jobs.py --stage appendix2 > jobs_appendix2.txt   (also writes the client partitions)
"""
from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

S = "outputs/selection"
PY = "python experiments/selection/merge_mmd_train.py --device cuda"
BASE = "--steps 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048"
AE64 = "outputs/selection/cifar/ae_d64/current"
AE128 = "outputs/selection/cifar/ae_d128/current"
AE256 = "outputs/selection/ffhq/ae_d256/current"


def job(out: str, flags: str, base: str = BASE) -> str:
    return f"{out}/ckpt_final.pt | {PY} {base} {flags} --out-dir {out}"


def cifar() -> list[str]:
    J = []
    # retention / ablation / shared-coordinate arms, d=64
    for s in range(16):
        J.append(job(f"{S}/merge_clrg64pc_w2048/refdi_ds{s}", f"--ae-dir {AE64} --generator clrg --feat-seed 0 --init-seed {s} --data-seed {s}"))
    for s in range(8):
        a = f"--ae-dir {AE64}"
        J += [
            job(f"{S}/merge_bures64th/refdi_ds{s}", f"{a} --generator resmlp --res-ref bures --res-zero-init --init-seed {s} --data-seed {s}"),
            job(f"{S}/seed_mlp64/refdi_ds{s}", f"{a} --generator mlp --init-seed {s} --data-seed {s}"),
            job(f"{S}/abl_diagref/refdi_ds{s}", f"{a} --generator clrg --res-ref affine --feat-seed 0 --init-seed {s} --data-seed {s}"),
            job(f"{S}/abl_diffseed/refdi_ds{s}", f"{a} --generator clrg --feat-seed {s} --init-seed {s} --data-seed {s}"),
            job(f"{S}/sharedinit_mlp64/refdi_ds{s}", f"{a} --generator mlp --init-seed 0 --data-seed {s}"),
            job(f"{S}/sharedhid_mlp64/refdi_ds{s}", f"{a} --generator mlp --init-seed 0 --last-reinit-seed {100 + s} --data-seed {s}"),
            job(f"{S}/frozentrunk_mlp64/refdi_ds{s}", f"{a} --generator mlp --init-seed 0 --last-reinit-seed {200 + s} --train-last-only --data-seed {s}"),
        ]
    # d=128
    for s in range(8):
        a = f"--ae-dir {AE128}"
        J += [
            job(f"{S}/merge_clrg128_w2048/refdi_ds{s}", f"{a} --generator clrg --feat-seed 0 --init-seed {s} --data-seed {s}"),
            job(f"{S}/merge_mmd_bures128/refdi_ds{s}", f"{a} --generator resmlp --res-ref bures --res-zero-init --init-seed {s} --data-seed {s}"),
            job(f"{S}/merge_mmd_mlp128/refdi_ds{s}", f"{a} --generator mlp --init-seed {s} --data-seed {s}"),
        ]
    # one-round federated: 5 clients with disjoint class pairs, 3 replications (+ pooled)
    for r, d in enumerate(["fed_noniid_clrg", "fed_r2", "fed_r3"]):
        a = f"--ae-dir {AE64} --generator clrg --feat-seed 0"
        for j in range(5):
            J.append(job(f"{S}/{d}/client_{j}", f"{a} --own-classes {2 * j},{2 * j + 1} --data-seed {10 * r + j}"))
        J.append(job(f"{S}/{d}/pooled", f"{a} --data-seed {10 * r + 9}"))
    a = f"--ae-dir {AE64} --generator clrg --feat-seed 0"
    J.append(job(f"{S}/fed_scale_pooled/pooled", f"{a} --data-seed 99"))
    for j in range(10):
        J.append(job(f"{S}/fed_k10/client_{j}", f"{a} --own-classes {j} --data-seed {j}"))
    for j in range(20):
        J.append(job(f"{S}/fed_k20/client_{j}", f"{a} --own-classes {j // 2} --shard {j % 2}:2 --data-seed {j}"))
    rng = np.random.default_rng(0)
    for j in range(10):
        probs = ",".join(f"{x:.6f}" for x in rng.dirichlet([0.3] * 10))
        J.append(job(f"{S}/fed_dir/client_{j}", f"{a} --class-probs {probs} --dir-active 3 --shard {j}:10 --data-seed {j}"))
    # differential privacy on the released moments, 4 models x 3 noise draws per epsilon
    for eps in (1.0, 8.0):
        for ns in (7, 8, 9):
            d = f"dp_eps{eps}" if ns == 7 else f"dp_eps{eps}_ns{ns}"
            for s in range(4):
                J.append(job(f"{S}/{d}/refdi_ds{s}", f"{a} --dp-eps {eps} --dp-noise-seed {ns} --data-seed {s}"))
    # same-class heterogeneity: 3 k-means modes per class; feature width 512
    ms = f"--ae-dir {AE64} --feat-width 512"
    ml = f"--mode-labels {AE64}/train_modes.npy"
    for rep, (msd, iid, seed0) in enumerate([("modesplit", "modesplit_iidnull", 0),
                                              ("modesplit_rep1", "modesplit_iidnull_rep1", 100),
                                              ("modesplit_rep2", "modesplit_iidnull_rep2", 200)]):
        for m in range(3):
            J.append(job(f"{S}/{msd}/client_{m}", f"{ms} --generator clrg {ml} --own-modes {m} --data-seed {seed0 + m}", BASE.replace("--feat-width 2048", "")))
            J.append(job(f"{S}/{iid}/client_{m}", f"{ms} --generator clrg --shard {m}:3 --data-seed {seed0 + m}", BASE.replace("--feat-width 2048", "")))
    J.append(job(f"{S}/modesplit/pooled", f"{ms} --generator clrg --data-seed 9", BASE.replace("--feat-width 2048", "")))
    for m in range(3):
        J.append(job(f"{S}/modesplit_std/client_{m}", f"{ms} --generator mlp {ml} --own-modes {m} --init-seed {m} --data-seed {m}", BASE.replace("--feat-width 2048", "")))
        J.append(job(f"{S}/modesplit_std_iidnull/client_{m}", f"{ms} --generator mlp --shard {m}:3 --init-seed {m} --data-seed {m}", BASE.replace("--feat-width 2048", "")))
        for h in range(2):
            J.append(job(f"{S}/modesplit_hybrid/client_m{m}_h{h}", f"{ms} --generator clrg {ml} --own-modes {m} --shard {h}:2 --data-seed {10 + 2 * m + h}", BASE.replace("--feat-width 2048", "")))
    for rho in (0.25, 0.5, 0.75):
        for m in range(3):
            J.append(job(f"{S}/modesplit_rho{rho}/client_{m}", f"{ms} --generator clrg --mode-labels {AE64}/client_assign_rho{rho}.npy --own-modes {m} --data-seed {m}", BASE.replace("--feat-width 2048", "")))
    # width sweep (Fig. A4)
    for w in (512, 8192):
        for s in range(8):
            J.append(job(f"{S}/merge_clrg64pc_w{w}/refdi_ds{s}", f"--ae-dir {AE64} --generator clrg --feat-seed 0 --data-seed {s}", BASE.replace("--feat-width 2048", f"--feat-width {w}")))
    return J


def ffhq() -> list[str]:
    J = []
    a = f"--ae-dir {AE256}"
    for i in range(5):
        J += [
            job(f"{S}/merge_ffhq_clrg/refdi_ds{i}", f"{a} --generator clrg --feat-seed 0 --data-seed {i}"),
            job(f"{S}/merge_ffhq_std/refdi_ds{i}", f"{a} --generator mlp --init-seed {i} --data-seed {i}"),
            job(f"{S}/ffhq_stdsh/rep{i}", f"{a} --generator mlp --init-seed 0 --data-seed {i}"),
            job(f"{S}/ffhq_frozentrunk/rep{i}", f"{a} --generator mlp --init-seed 0 --last-reinit-seed {200 + i} --train-last-only --data-seed {i}"),
        ]
    return J


def appendix() -> list[str]:
    """Appendix experiments: width, reference ablations, synchronised randomness, overlap, Dirichlet partitions."""
    J = []
    R = f"{S}/appendix"
    f = f"--ae-dir {AE256}"
    # parameter-matched FFHQ heads; 16 FFHQ members for the k-sweep
    for w in (512, 1024):
        for i in range(5):
            J.append(job(f"{R}/ffhq_clrg_w{w}/refdi_ds{i}", f"{f} --generator clrg --feat-seed 0 --data-seed {i}",
                         BASE.replace("--feat-width 2048", f"--feat-width {w}")))
    for i in range(5, 16):
        J.append(job(f"{S}/merge_ffhq_clrg/refdi_ds{i}", f"{f} --generator clrg --feat-seed 0 --data-seed {i}"))
    # isolate the reference; same shared phi and linear head, reference varied
    for ref in ("affine", "mean", "none"):
        for s in range(8):
            J.append(job(f"{R}/ref_{ref}_d64/refdi_ds{s}", f"--ae-dir {AE64} --generator clrg --res-ref {ref} --feat-seed 0 --data-seed {s}"))
        for i in range(5):
            J.append(job(f"{R}/ref_{ref}_ffhq/refdi_ds{i}", f"{f} --generator clrg --res-ref {ref} --feat-seed 0 --data-seed {i}"))
    # one shared reference from pooled moments in the mode-split and IID-shard runs
    ms = f"--ae-dir {AE64} --mode-labels {AE64}/train_modes.npy --generator clrg --shared-moments"
    b512 = BASE.replace("--feat-width 2048", "--feat-width 512")
    for rep in range(3):
        for m in range(3):
            J.append(job(f"{R}/modesplit_shared_rep{rep}/client_{m}", f"{ms} --own-modes {m} --data-seed {100 * rep + m}", b512))
            J.append(job(f"{R}/iidnull_shared_rep{rep}/client_{m}", f"--ae-dir {AE64} --generator clrg --shared-moments --shard {m}:3 --data-seed {100 * rep + m}", b512))
    # which randomness is shared; 4 IID shards each, d=64 and FFHQ
    for tag, ae in (("d64", AE64), ("ffhq", AE256)):
        for s in range(4):
            sh = f"--ae-dir {ae} --shard {s}:4"
            J += [
                job(f"{R}/sync_{tag}/indep/refdi_ds{s}", f"{sh} --generator mlp --init-seed {s} --data-seed {s}"),
                job(f"{R}/sync_{tag}/sharedinit/refdi_ds{s}", f"{sh} --generator mlp --init-seed 0 --data-seed {s}"),
                job(f"{R}/sync_{tag}/sharedall/refdi_ds{s}", f"{sh} --generator mlp --init-seed 0 --data-seed 0"),
                job(f"{R}/sync_{tag}/clrg/refdi_ds{s}", f"{sh} --generator clrg --feat-seed 0 --data-seed {s}"),
            ]
    # overlapping label skew, 10 clients per alpha
    rng = np.random.default_rng(1)
    for alpha in (0.1, 1.0, 10.0):
        for j in range(10):
            probs = ",".join(f"{x:.6f}" for x in rng.dirichlet([alpha] * 10))
            J.append(job(f"{R}/fed_dir_a{alpha}/client_{j}", f"--ae-dir {AE64} --generator clrg --feat-seed 0 --class-probs {probs} --dir-active 3 --shard {j}:10 --data-seed {j}"))
    return J


def appendix2():
    """C11 redo with the standard Dirichlet partition (Hsu et al. 2019): each class's
    train images are split across 10 clients with proportions ~ Dir(alpha); disjoint data.
    Shared pooled moments (one statistics round). 3 partition draws per alpha."""
    J, R = [], f"{S}/appendix"
    ae = ROOT / AE64
    y = np.load(ae / "train_labels.npy")
    for alpha in (0.1, 0.3, 1.0, 10.0):
        for draw in range(3):
            d = f"{R}/feddirall_a{alpha}_d{draw}"
            (ROOT / d).mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(1000 * draw + int(alpha * 10))
            own = [[] for _ in range(10)]
            for c in range(int(y.max()) + 1):
                idx = rng.permutation(np.where(y == c)[0])
                cut = (np.cumsum(rng.dirichlet([alpha] * 10)) * len(idx)).astype(int)[:-1]
                for j, part in enumerate(np.split(idx, cut)):
                    own[j].extend(part.tolist())
            for j in range(10):
                f = ROOT / d / f"idx_client_{j}.npy"
                np.save(f, np.sort(np.array(own[j], dtype=np.int64)))
                if len(own[j]) == 0:
                    continue
                J.append(job(f"{d}/client_{j}", f"--ae-dir {AE64} --generator clrg --feat-seed 0 "
                             f"--shared-moments --train-idx {d}/idx_client_{j}.npy --dir-active 10 --data-seed {j}"))
    return J


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["cifar", "ffhq", "appendix", "appendix2"], required=True)
    print("\n".join({"cifar": cifar, "ffhq": ffhq, "appendix": appendix, "appendix2": appendix2}[p.parse_args().stage]()))
