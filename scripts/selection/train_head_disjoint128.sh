#!/bin/bash
# The disjoint-class comparison at d=128, and a class-aware nonlinear merge (class embeddings from their owners).
cd "$(dirname "$0")/../.."
AE=outputs/selection/cifar/ae_d128/current; O=outputs/selection/head_disjoint128; L=${CLRG_LOGS:-logs}/head; mkdir -p $L
C=".venv/bin/python experiments/selection/merge_mmd_train.py --device cuda --steps 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048 --ae-dir $AE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for r in 0 1 2; do for j in 0 1 2 3 4; do g=$(((5 * r + j) % 4))
  CUDA_VISIBLE_DEVICES=$g $C --generator clrg --feat-seed 0 --own-classes $((2 * j)),$((2 * j + 1)) --data-seed $((10 * r + j)) --out-dir $O/clrg/r$r/client_$j > $L/dj128c_${r}_$j.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$g $C --generator resmlp --res-ref bures --res-zero-init --init-seed 0 --own-classes $((2 * j)),$((2 * j + 1)) --data-seed $((10 * r + j)) --out-dir $O/nl/r$r/client_$j > $L/dj128n_${r}_$j.log 2>&1 &
done; wait; done
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/selection/head_disjoint_eval.py 64 > $L/eval.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/selection/head_disjoint_eval.py 128 >> $L/eval.log 2>&1; echo DONE >> $L/eval.log
