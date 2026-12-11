"""Paper figures 1-5 and 11, drawn only from results/*.json (see plots/results.py).
Inputs: experiments/selection/collect_results.py (retention, ablation, kscaling, width, federated), fedavg_rounds.py and
realistic_merge_groups.py (FID) for merge_clrg64pc_w2048, merge_clrg128_w2048 and merge_bures64th."""
import numpy as np
import matplotlib.pyplot as plt

from style import BLUE, ORANGE, GREEN, GREY, VERMILLION, bottom_legend, save
from results import R

BOOT = "BOOTSTRAPPED k-subsets"


def fig_kscaling():
    k = np.array([2, 4, 8, 16])
    emd = np.array([R("kscaling", f"k{i}.merge") for i in k])
    err = np.array([R("kscaling", f"k{i}.merge_sd") for i in k])
    ref, end, end_e = R("kscaling", "k4.ref"), R("kscaling", "k4.end"), R("kscaling", "k4.end_sd")

    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout="constrained")
    h_ref = ax.axhline(ref, color=GREY, ls=":", lw=2.2)
    h_end = ax.axhline(end, color=ORANGE, ls="--", lw=2.2)
    ax.axhspan(end - end_e, end + end_e, color=ORANGE, alpha=0.16, lw=0)
    h_mrg = ax.errorbar(k, emd, yerr=err, fmt="-o", color=BLUE, mec="white", mew=1.4, zorder=5)
    ax.set_xscale("log", base=2); ax.set_xticks(k); ax.set_xticklabels(k)
    ax.set_xlabel("clients merged, $k$")
    ax.set_ylabel("EMD to real data\n(lower is better)")
    bottom_legend(fig, [h_mrg, h_end, h_ref],
                  ["CLRG merge (ours)", "mean single model", "free reference"], ncol=3)
    save(fig, "fig1_kscaling")


def fig_scale_ladder():
    get = lambda arm, f: [R("retention", f"CIFAR d={d}/{arm}.{f}") for d in (64, 128)]
    clrg, clrg_e = get("CLRG (ours)", "ret"), get("CLRG (ours)", "ret_sd")
    th, th_e = get("trained-hidden Bures", "ret"), get("trained-hidden Bures", "ret_sd")
    x = np.arange(2); w = 0.34

    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout="constrained")
    b1 = ax.bar(x - w / 2, clrg, w, yerr=clrg_e, color=BLUE, ecolor="#22415c", capsize=5)
    b2 = ax.bar(x + w / 2, th, w, yerr=th_e, color=ORANGE, ecolor="#7a5200", capsize=5,
                hatch="//", edgecolor="white")
    ax.axhline(0, color="#444", lw=1.2)
    h100 = ax.axhline(100, color=GREY, ls=":", lw=2.0)
    for b, v in zip(b1, clrg):
        ax.text(b.get_x() + b.get_width() / 2, v + 16, f"+{v:.0f}%", ha="center",
                color=BLUE, fontweight="bold")
    for b, v in zip(b2, th):
        ax.text(b.get_x() + b.get_width() / 2, v - 12, f"{v:.0f}%", ha="center",
                va="top", color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(["$d=64$", "$d=128$"])
    ax.set_ylabel("merge retention\n(% of learning kept)")
    ax.set_ylim(-55, 290)
    bottom_legend(fig, [b1, b2, h100],
                  ["CLRG (ours)", "trained-hidden", "100% = all kept"], ncol=3)
    save(fig, "fig2_scale_ladder")


def fig_reference_money():
    arms = [("plain MLP", "nothing shared (plain MLP)"), ("different\nfeature seeds", "DIFFERENT feature seeds"),
            ("trained\nhidden", "trained-hidden (nonlinear)"), ("diagonal\nreference", "diagonal reference"),
            ("CLRG\n(ours)", "full CLRG (shared seed, Bures)")]
    names = [a for a, _ in arms]
    ret = [R("ablation", f"{k}.ret") for _, k in arms]
    err = [R("ablation", f"{k}.ret_sd") for _, k in arms]
    err[0] = 0                                     # the collapse bar is drawn off-scale
    cols = [VERMILLION, VERMILLION, ORANGE, GREY, BLUE]
    clip = -80
    disp = [max(r, clip) for r in ret]
    labs = [f"{r:+.0f}%".replace("-", "−") + ("\n(collapse)" if i == 0 else "") for i, r in enumerate(ret)]

    fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    ax.bar(range(5), disp, color=cols, width=0.62, yerr=err, ecolor="#333", capsize=5)
    ax.axhline(0, color="#444", lw=1.2)
    ax.axhline(100, color=GREY, ls=":", lw=2.0)          # 100% = all learning kept
    for i, lab in enumerate(labs):
        y = disp[i]
        if y < 0:
            ax.text(i, 14, lab, ha="center", va="bottom", color=cols[i])
        else:
            ax.text(i, y + err[i] + 14, lab, ha="center", va="bottom", color=cols[i],
                    fontweight="bold" if i == 4 else "normal")
    ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=14)
    ax.set_ylim(clip - 5, 300)
    ax.set_ylabel("merge retention\n(% of learning kept)")
    save(fig, "fig3_reference_money")


def fig_federated():
    names = ["reference\nonly", "best\nclient", "uniform\naverage", "ours\n(1 round)", "FedAvg\n(3 rounds)", "pooled\n(central)"]
    val = [0, R("federated", "best single client.ret"), R("federated", "uniform average.ret"),
           R("federated", "count-weighted MERGE (ours).ret"), R("federated", "FedAvg (3 rounds).ret"), 100]
    err = [0, R("federated", "best single client.ret_sd"), R("federated", "uniform average.ret_sd"),
           R("federated", "count-weighted MERGE (ours).ret_sd"), R("federated", "FedAvg (3 rounds).ret_sd"), 0]
    cols = [GREY, ORANGE, ORANGE, BLUE, GREY, GREEN]

    fig, ax = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    bars = ax.bar(range(len(val)), val, color=cols, width=0.64, yerr=err, ecolor="#333", capsize=5)
    for i, b in enumerate(bars):
        ax.text(i, val[i] + err[i] + 3, f"{val[i]:.0f}%", ha="center",
                fontweight="bold" if i == 3 else "normal", color=cols[i])
    ax.set_xticks(range(len(val))); ax.set_xticklabels(names)
    ax.set_ylim(0, max(v + e for v, e in zip(val, err)) + 18)
    ax.set_ylabel("centralized improvement\nrecovered (%)")
    save(fig, "fig4_federated")


def fid_arm(run):
    g = lambda part, f: R("realistic", f"{run}/{BOOT}/{part}.{f}")
    return dict(ref=(g("reference", "fid"), 0.0), members=(g("members", "fid"), g("members", "fid_sd")),
                merge=(g("merge", "fid"), g("merge", "fid_sd")), floor=g("reference", "floor"))


def fig_fid():
    d64, d128 = fid_arm("merge_clrg64pc_w2048"), fid_arm("merge_clrg128_w2048")
    th64 = fid_arm("merge_bures64th")["merge"]
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.6), layout="constrained", width_ratios=[4, 3])
    for ax, dat, ttl in zip(axs, [d64, d128], ["(a) CIFAR $d=64$", "(b) CIFAR $d=128$"]):
        labs = ["free\nreference", "members", "CLRG\nmerge"]
        vals = [dat["ref"][0], dat["members"][0], dat["merge"][0]]
        errs = [dat["ref"][1], dat["members"][1], dat["merge"][1]]
        cols = [GREY, ORANGE, BLUE]
        if dat is d64:
            labs.append("trained-\nhidden"); vals.append(th64[0]); errs.append(th64[1]); cols.append(VERMILLION)
        ax.bar(range(len(vals)), vals, 0.62, yerr=errs, color=cols, ecolor="#333", capsize=5)
        hf = ax.axhline(dat["floor"], color=GREEN, ls=":", lw=2.2)
        for i, v in enumerate(vals):
            ax.text(i, v + errs[i] + 0.45, f"{v:.1f}", ha="center", fontsize=15)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=14)
        ax.set_title(ttl)
        ax.set_ylim(0, max(vals) * 1.28)
    axs[0].set_ylabel("pixel FID\n(lower is better)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in [GREY, ORANGE, BLUE, VERMILLION]]
    labels = ["free reference", "members", "CLRG merge (ours)", "trained-hidden merge"]
    handles.append(hf); labels.append("FID floor")
    bottom_legend(fig, handles, labels, ncol=len(handles))
    save(fig, "fig5_fid")


def fig_width():
    w = np.array([512, 2048, 8192])
    emd = np.array([R("width", f"w{i}.end") for i in w]); err = np.array([R("width", f"w{i}.end_sd") for i in w])
    TH, THe = R("retention", "CIFAR d=64/trained-hidden Bures.end"), R("retention", "CIFAR d=64/trained-hidden Bures.end_sd")
    REF = R("width", "w2048.ref")

    fig, ax = plt.subplots(figsize=(7.0, 4.4), layout="constrained")
    h_ref = ax.axhline(REF, color=GREY, ls=":", lw=2.2)
    ax.axhspan(TH - THe, TH + THe, color=ORANGE, alpha=0.18, lw=0)
    h_th = ax.axhline(TH, color=ORANGE, ls="--", lw=2.2)
    h_cl = ax.errorbar(w, emd, yerr=err, fmt="-o", color=BLUE, mec="white", mew=1.4, zorder=5)
    ax.set_xscale("log", base=2); ax.set_xticks(w); ax.set_xticklabels(w)
    ax.set_xlabel("frozen feature width $|\\varphi|$")
    ax.set_ylabel("endpoint EMD $\\downarrow$\n(single model)")
    lo, hi = min(emd.min(), TH) - 1.0, max(emd.max(), REF) + 1.0
    ax.set_ylim(lo, hi)
    bottom_legend(fig, [h_cl, h_th, h_ref],
                  ["CLRG (frozen)", "trained-hidden", "free reference"], ncol=3)
    save(fig, "fig11_width")


if __name__ == "__main__":
    print("figures:")
    fig_kscaling(); fig_scale_ladder(); fig_reference_money(); fig_federated(); fig_fid(); fig_width()
