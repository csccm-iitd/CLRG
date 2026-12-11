#!/bin/bash
# Level 1 reproduction of the large-scale results from existing checkpoints and samples: writes results/*.json.
cd "$(dirname "$0")/.."; R=outputs/backbone/runs; P=.venv/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TMPDIR=${CLRG_DATA:-data}/fid_refs/tmp     # clean-fid reads inception-2015-12-05.pt from here (scripts/data/fetch.py --only fid_inception)
$P experiments/selection/head_survival.py merge_mmd_bures128 merge_bures64th merge_bures128_sharedinit merge_clrg128_w2048 merge_clrg64pc_w2048
$P experiments/selection/head_disjoint_eval.py 64; $P experiments/selection/head_disjoint_eval.py 128
$P experiments/selection/law_across.py
$P experiments/selection/sg2_indep_merge.py 1000; $P experiments/selection/floor_check.py
$P experiments/backbone/coupling_law.py tangent-iid4 $R/fed4_avg.npz $R/fed4_c{0,1,2,3}.npz
$P experiments/backbone/coupling_law.py tangent-iid8 $R/fed8_avg.npz $R/fed8_c{0,1,2,3,4,5,6,7}.npz
$P experiments/backbone/coupling_law.py tangent-niid4 $R/niid4_avg.npz $R/niid4_c{0,1,2,3}.npz
$P experiments/backbone/coupling_law.py ordinary-iid4 $R/nl_fed4_avg.npz $R/nl_fed4_c{0,1,2,3}.npz
$P experiments/backbone/coupling_law.py ordinary-niid4 $R/nl_niid4_avg.npz $R/nl_niid4_c{0,1,2,3}.npz
$P experiments/backbone/coupling_law.py ordinary-dog4 $R/nl_dniid4_avg.npz $R/nl_dniid4_c{0,1,2,3}.npz
