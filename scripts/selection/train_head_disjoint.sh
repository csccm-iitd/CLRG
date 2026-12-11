#!/bin/bash
# Disjoint-class federation (CIFAR d=64, 5 clients owning class pairs, 3 replications): a nonlinear head on the
# shared Bures reference with one shared hidden init, merged by plain weight averaging, compared with CLRG's per-class merge.
cd "$(dirname "$0")/../.."
AE=outputs/selection/cifar/ae_d64/current; O=outputs/selection/head_disjoint; L=${CLRG_LOGS:-logs}/head; mkdir -p $L
PY=".venv/bin/python experiments/selection/merge_mmd_train.py --device cuda --steps 4000 --hidden-dim 256 --num-layers 3 --ae-dir $AE --generator resmlp --res-ref bures --res-zero-init --init-seed 0"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for r in 0 1 2; do for j in 0 1 2 3 4; do
  [ -f $O/r$r/client_$j/ckpt_final.pt ] || CUDA_VISIBLE_DEVICES=$(((5 * r + j) % 4)) $PY --own-classes $((2 * j)),$((2 * j + 1)) --data-seed $((10 * r + j)) --out-dir $O/r$r/client_$j > $L/dj_${r}_$j.log 2>&1 &
done; wait; done
.venv/bin/python experiments/selection/head_disjoint_eval.py > $L/dj_eval.log 2>&1; echo DONE >> $L/dj_eval.log
