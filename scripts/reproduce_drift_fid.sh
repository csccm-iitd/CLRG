#!/bin/bash
# Headline Drift-B FIDs from saved samples (outputs/backbone/runs/*.npz): writes results/drift_fid.json.
cd "$(dirname "$0")/.."; R=outputs/backbone/runs; P=.venv/bin/python; E=experiments/backbone/eval_fid_domains.py
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} TMPDIR=${CLRG_DATA:-data}/fid_refs/tmp
C=""; for f in fed4_c{0,1,2,3} fed4_avg fed8_c{0,1,2,3,4,5,6,7} fed8_avg half_a half_b half_avg tan_own_cat niid4_c{0,1,2,3} niid4_avg nl_fed4_c{0,1,2,3} nl_fed4_avg nl_pooled nl_niid4_c{0,1,2,3} nl_niid4_avg nl_pre_n5k nl_pooled_n5k nl_fed4_avg_n5k nl_niid4_avg_n5k cat_pre1000; do C="$C $R/$f.npz"; done
$P $E --npz $C --labels 281 --domains cat --kid
D=""; for f in nl_dniid4_c{0,1,2,3} nl_dniid4_avg nl_own_dog tan_own_dog nl_own_dog_n5k nl_dniid4_avg_n5k; do D="$D $R/$f.npz"; done
$P $E --npz $D --labels 207 --domains dog --kid
$P $E --npz $R/nl_catdog.npz $R/tan_catdog.npz --labels 281 207 --domains cat dog --kid
