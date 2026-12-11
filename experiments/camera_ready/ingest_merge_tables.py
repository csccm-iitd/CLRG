"""Ingest stored per-run logs (mean +- std over runs, which results/*.json do not hold) into NEW result groups via tools/record.py.
No existing key is touched. Groups written:
  cr_t3_cifar     decoded-CIFAR FID/KID/P/R per setting + per-merge win counts (old = submitted-paper run, regen = 27 Oct 2026 rerun)
  cr_sd_regen     std over runs for Tab. 1/2, A9, A14, FFHQ and d=64 blocks, parsed from the regen eval logs in ~/ss_work/logs/clrg/eval
  cr_sd_sub       the same, from the SUBMITTED-run stored outputs in drifting-coupling-selection/docs/run_logs
  cr_t11          public-encoder cost (differences of fissionvae.json entries; AE test MSE from the cifar_ae logs)
"""
import re, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "tools"))
from record import record
WS = Path.home() / "ss_work"
OLD = WS / "projects/drifting-coupling-selection/docs/run_logs"
EV = WS / "logs/clrg/eval"
NUM = r"[-+]?\d+\.?\d*"
pm = lambda s: re.findall(rf"({NUM})±({NUM})", s)


def realistic(path, tag):
    txt = path.read_text(); hdr = re.search(r"CIFAR d=(\d+)\s+N=(\d+).*FID floor=([\d.]+)", txt)
    secs = re.split(r"^--- ", txt, flags=re.M)[1:]
    for sec in secs:
        name = "disj" if sec.startswith("DISJOINT") else "boot"
        k = f"{tag}/{name}"
        n = int(re.search(r"\((\d+) groups? of k=4\)", sec).group(1))
        wins = len(re.findall(r"\bYES\b", sec)); losses = len(re.findall(r"\bNO\b", sec))
        record("cr_t3_cifar", k, groups=n, wins=wins, N=int(hdr.group(2)), floor=float(hdr.group(3)))
        for lab, rx in (("merge", r"^MERGE .*"), ("members", r"^MEMBERS .*"), ("reference", r"^REFERENCE .*")):
            line = re.search(rx, sec, flags=re.M).group(0); d = {}
            for nm, key in (("FID", "fid"), ("KID", "kid"), ("P", "P"), ("R", "R"), ("var", "var")):
                m = re.search(rf"\b{nm}\s+({NUM})(?:±({NUM}))?", line)
                d[key] = float(m.group(1))
                if m.group(2) is not None: d[key + "_sd"] = float(m.group(2))
            record("cr_t3_cifar", f"{k}/{lab}", **d)
        g = re.search(rf"paired \(member_mean - merge\) FID = ({NUM})±({NUM})\s+\(({NUM}) sigma, positive in (\d+)/(\d+)\)", sec)
        record("cr_t3_cifar", k, gain=float(g.group(1)), gain_sd=float(g.group(2)), gain_sigma=float(g.group(3)), gain_pos=int(g.group(4)))
        r = re.search(rf"\(reference\s+- merge\) FID = ({NUM})±({NUM})\s+\(positive in (\d+)/(\d+)\)", sec)
        if r: record("cr_t3_cifar", k, refgain=float(r.group(1)), refgain_sd=float(r.group(2)), refgain_pos=int(r.group(3)))
        b = re.search(r"merge beats BOTH members & reference on FID in (\d+)/(\d+)", sec)
        record("cr_t3_cifar", k, both_wins=int(b.group(1)), both_of=int(b.group(2)))


def collect(path, grp):  # Tab. 1-style rows (retention by parameterization)
    for l in path.read_text().splitlines():
        m = re.match(r"(CIFAR d=\d+|MNIST d=\d+)\s+(.+?)\s+(\d+)\s+(\S+±\S+)\s+(\S+)\s+(\S+±\S+)\s+(\S+±\S+)\s+(\S+±\S+)\s*$", l)
        if not m: continue
        (e, es), (mg, ms), (rt, rs), (v, vs) = [pm(x)[0] for x in (m.group(4), m.group(6), m.group(7), m.group(8))]
        record(grp, f"tab1/{m.group(1)}/{m.group(2).strip()}", end=e, end_sd=es, merge=mg, merge_sd=ms, ret=rt, ret_sd=rs, var=v, var_sd=vs, n=m.group(3), ref=m.group(5))


def prlog(path, grp):
    for l in path.read_text().splitlines():
        m = re.match(r"(.+? d=\d+)\s+(\d+) \|(.*?)\|(.*?)\|", l)
        if not m: continue
        a = pm(m.group(3)); b = pm(m.group(4))
        record(grp, f"pr/{m.group(1).strip()}", P=a[0][0], P_sd=a[0][1], R=a[1][0], R_sd=a[1][1], var=a[2][0], var_sd=a[2][1],
               mP=b[0][0], mP_sd=b[0][1], mR=b[1][0], mR_sd=b[1][1])


def ffhq_p4(path, grp):
    for l in path.read_text().splitlines():
        m = re.match(r"\s{2}(CLRG \(w=2048\)|std MLP indep-init|std MLP shared-init|frozen-trunk\+linear)\s+endpoint\s+(\S+±\S+)\s+4-merge\s+(\S+±\S+)\s+var (\S+±\S+)\s+P (\S+±\S+)\s+R (\S+±\S+)", l)
        if not m: continue
        v = [pm(m.group(i))[0] for i in range(2, 7)]
        record(grp, f"ffhq/{m.group(1)}", end=v[0][0], end_sd=v[0][1], merge=v[1][0], merge_sd=v[1][1], var=v[2][0], var_sd=v[2][1],
               P=v[3][0], P_sd=v[3][1], R=v[4][0], R_sd=v[4][1])


def repair(path, grp):
    for l in path.read_text().splitlines():
        m = re.match(r"\s{2}(members|naive|weight|weight\+REPAIR|activation\+REPAIR|naive\+finetune|Cocktail \(weight\+finetune\)|CLRG merge)\s+EMD=(\S+±\S+)\s+var=(\S+±\S+)\s+P=(\S+±\S+)\s+R=(\S+±\S+)\s+retention=(\S+)%±(\S+)", l)
        if not m: continue
        v = [pm(m.group(i))[0] for i in range(2, 6)]
        record(grp, f"rc/{m.group(1)}", emd=v[0][0], emd_sd=v[0][1], var=v[1][0], var_sd=v[1][1], P=v[2][0], P_sd=v[2][1], R=v[3][0], R_sd=v[3][1],
               ret=float(m.group(6)), ret_sd=float(m.group(7)))


def rebasin(path, grp):
    for l in path.read_text().splitlines():
        m = re.match(r"\s+(naive|activation-matching|weight-matching)\s*: EMD=(\S+±\S+)\s+var=(\S+±\S+)\s+retention=(\S+)%±(\S+)\s*$", l)
        if m:
            e, v = pm(m.group(2))[0], pm(m.group(3))[0]
            record(grp, f"rebasin/{m.group(1)}", emd=e[0], emd_sd=e[1], var=v[0], var_sd=v[1], ret=float(m.group(4)), ret_sd=float(m.group(5)))
        m = re.match(r"\s+single model.*EMD=(\S+±\S+)", l)
        if m:
            e = pm(m.group(1))[0]; record(grp, "rebasin/single", emd=e[0], emd_sd=e[1])


def rebasin_old(path, grp):
    blocks = path.read_text().split("STRONG RE-BASIN")[1:]
    for tag, b in zip(("d64", "d128"), blocks):
        for l in b.splitlines():
            m = re.match(r"\s+(naive|activation-matching|weight-matching)\s*: EMD=(\S+±\S+)\s+var=(\S+±\S+)\s+retention=(\S+)%±(\S+)\s*$", l)
            if m:
                e, v = pm(m.group(2))[0], pm(m.group(3))[0]
                record(grp, f"rebasin/{tag}/{m.group(1)}", emd=e[0], emd_sd=e[1], var=v[0], var_sd=v[1], ret=float(m.group(4)), ret_sd=float(m.group(5)))
            m = re.match(r"\s+single model.*EMD=(\S+±\S+)", l)
            if m:
                e = pm(m.group(1))[0]; record(grp, f"rebasin/{tag}/single", emd=e[0], emd_sd=e[1])


def rebuttal_ffhq(path, grp):
    cur = None
    for l in path.read_text().splitlines():
        m = re.match(r"(CLRG w=\d+|std MLP indep \(ensemble unit\)|ref=\w+|indep|sharedinit|sharedall|clrg)\s+N=\s*(\d+) params", l)
        if m:
            cur = m.group(1)
            v = [pm(x)[0] for x in re.findall(r"MEMBER EMD (\S+±\S+)", l) + list(re.findall(r"var \S+ P (\S+±\S+) R (\S+±\S+)", l)[0])]
            record(grp, f"ffhq_ab/{cur}/member", emd_sd=v[0][1], P_sd=v[1][1], R_sd=v[2][1], N=m.group(2))
            continue
        m = re.match(r"\s+MERGE k=\s*(\d+) EMD (\S+±\S+) var (\S+) P (\S+±\S+) R (\S+±\S+)\s+\((\d+) subsets\)", l)
        if m and cur:
            e, p, r = pm(m.group(2))[0], pm(m.group(4))[0], pm(m.group(5))[0]
            record(grp, f"ffhq_ab/{cur}/merge{m.group(1)}", emd_sd=e[1], P_sd=p[1], R_sd=r[1], subsets=m.group(6))


def d64_ref(path, grp):
    sec = None
    for l in path.read_text().splitlines():
        if l.startswith("### C4"): sec = "ref"
        if l.startswith("### C9"): sec = "sync"
        m = re.match(r"(Bures \(paper CLRG\)|diagonal \(affine\)|mean only \(A=I\)|none \(mu=0, A=0\)|indep|sharedinit|sharedall|clrg)\s+(\d+)\s+(\S+±\S+)\s+(\S+)\s+(\S+±\S+)\s+(\S+±\S+)\s+(\S+±\S+)", l)
        if not m: continue
        e, mg, rt, v = pm(m.group(3))[0], pm(m.group(5))[0], pm(m.group(6))[0], pm(m.group(7))[0]
        record(grp, f"d64_{sec}/{m.group(1)}", N=m.group(2), end_sd=e[1], merge_sd=mg[1], ret_sd=rt[1], var_sd=v[1])


def t11():
    d = json.loads((ROOT / "results/fissionvae.json").read_text())
    for p in ("k5", "k10", "dir0.1_d0", "dir0.3_d0", "dir1.0_d0"):
        a, b = d[f"clrg/{p}.fid"], d[f"clrg_pub100/{p}.fid"]
        record("cr_t11", p, fid_delta=b - a, kid_delta=d[f"clrg_pub100/{p}.kid"] - d[f"clrg/{p}.kid"],
               floor_delta=d[f"clrg_pub100/{p}.ae_floor_fid"] - d[f"clrg/{p}.ae_floor_fid"],
               gap_delta=(b - d[f"clrg_pub100/{p}.ae_floor_fid"]) - (a - d[f"clrg/{p}.ae_floor_fid"]))
    for nm, f in (("indomain", "cifar_ae_d64.log"), ("public", "ae_d64_pub100.log")):
        t = (WS / "logs/clrg" / f).read_text()
        record("cr_t11", f"ae_{nm}", test_mse=float(re.findall(r"Epoch 40/40\s+train_loss=\S+\s+test_loss=(\S+)", t)[0]))


if __name__ == "__main__":
    for tag, f in (("old_d64", "realistic_merge_groups_d64.txt"), ("old_d128", "realistic_merge_groups_d128.txt"), ("old_th64", "realistic_merge_groups_trainedhidden_d64.txt")):
        realistic(OLD / f, tag)
    realistic(EV / "realistic_merge_clrg64pc_w2048.log", "regen_d64"); realistic(EV / "realistic_merge_clrg128_w2048.log", "regen_d128")
    collect(EV / "collect_results.log", "cr_sd_regen"); prlog(EV / "precision_recall.log", "cr_sd_regen")
    ffhq_p4(EV / "ffhq_p4_eval.log", "cr_sd_regen"); repair(EV / "repair_cocktail_d64.log", "cr_sd_regen")
    rebasin(WS / "logs/clrg/eval/strong_rebasin.log", "cr_sd_regen")
    rebuttal_ffhq(EV / "rebuttal_ffhq.log", "cr_sd_regen"); d64_ref(EV / "rebuttal_d64.log", "cr_sd_regen")
    collect(OLD / "collect_results.txt", "cr_sd_sub"); prlog(OLD / "precision_recall.txt", "cr_sd_sub")
    ffhq_p4(OLD / "ffhq_p4_eval.txt", "cr_sd_sub"); rebasin_old(OLD / "strong_rebasin.txt", "cr_sd_sub")
    t11()
    print("ingested")


def ffhq_tab2_submitted():
    """Submitted-run FFHQ deployment table (incl. pixel FID, n=5000 decoded), from docs/RESULTS.md."""
    rows = {"**CLRG (w=2048)**": "clrg", "std MLP indep-init": "std_indep", "std MLP shared-init": "std_shared", "frozen-trunk+linear": "frozen",
            "output ENSEMBLE (4 std)": "ensemble", "DISTILLED ensemble": "distilled", "Bures reference (free)": "reference"}
    for l in (OLD.parent / "RESULTS.md").read_text().splitlines():
        if not l.startswith("|"): continue
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if c[0] not in rows or len(c) < 7: continue
        v = [x.replace("*", "") for x in c[1:7]]
        d = {}
        for name, x in zip(("end", "merge", "var", "P", "R", "fid"), v):
            if x in ("—", ""): continue
            m = re.match(rf"({NUM})(?:±({NUM}))?$", x)
            d[name] = float(m.group(1))
            if m.group(2) is not None: d[name + "_sd"] = float(m.group(2))
        record("cr_sd_sub", f"ffhq_tab2/{rows[c[0]]}", **d)


if __name__ == "__main__":
    ffhq_tab2_submitted(); print("ingested tab2 submitted")
