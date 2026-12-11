#!/bin/bash
# Nonlinear head on the shared Bures reference with a shared hidden init (CIFAR d=128, 4 members):
# how much of the head survives weight averaging (experiments/selection/head_survival.py).
cd "$(dirname "$0")/../.."
O=outputs/selection/merge_bures128_sharedinit; L=${CLRG_LOGS:-logs}/head; mkdir -p $L
for i in 0 1 2 3; do
  .venv/bin/python experiments/selection/merge_mmd_train.py --device cuda --steps 4000 --hidden-dim 256 --num-layers 3 --ae-dir outputs/selection/cifar/ae_d128/current \
    --generator resmlp --res-ref bures --res-zero-init --init-seed 0 --data-seed $i --out-dir $O/refdi_ds$i > $L/si_$i.log 2>&1 &
done; wait
