#!/bin/bash
# Level 1 reproduction of the CIFAR/FFHQ tables from existing checkpoints: writes results/*.json. Runtime ~1 h on one A100.
cd "$(dirname "$0")/.."; P=.venv/bin/python; S=experiments/selection; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
$P $S/collect_results.py; $P $S/precision_recall.py; $P $S/ffhq_p4_eval.py; $P $S/theorem0_law.py --cifar; $P $S/merge_variance_mechanism.py; $P $S/dp_reference.py
$P $S/strong_rebasin.py --run-dir outputs/selection/seed_mlp64 --ae-dir outputs/selection/cifar/ae_d64/current --groups 8
AE=outputs/selection/cifar
$P $S/appendix_eval.py --part d64; $P $S/appendix_eval.py --part ffhq; $P $S/appendix_eval.py --part fed2
$P $S/partial_merge_eval.py --run-dir outputs/selection/seed_mlp64 --ae-dir $AE/ae_d64/current
$P $S/partial_merge_eval.py --run-dir outputs/selection/sharedinit_mlp64 --ae-dir $AE/ae_d64/current
$P $S/repair_cocktail.py --run-dir outputs/selection/seed_mlp64 --ae-dir $AE/ae_d64/current --clrg-run outputs/selection/merge_clrg64pc_w2048
$P $S/overlap_rule.py
