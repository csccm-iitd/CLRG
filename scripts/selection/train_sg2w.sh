#!/bin/bash
# Generators in the 512-d W space of the frozen public StyleGAN2-ADA FFHQ-256 generator
# (data: W codes of its mapping network, experiments/selection/stylegan_latents.py). Four members per arm on shards i:4:
#   std: independent MLP generators; clrg: CLRG with shared features; resmlp: Bures reference + residual MLP.
set -e
cd "$(dirname "$0")/../.."
AE=outputs/selection/ffhq_sg2w; O=outputs/selection/sg2w_models/ffhq; L=${CLRG_LOGS:-logs}/sg2w_models/ffhq; mkdir -p $L
PY=".venv/bin/python experiments/selection/merge_mmd_train.py --device cuda --steps 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048 --ae-dir $AE"
for i in 0 1 2 3; do
  ( export CUDA_VISIBLE_DEVICES=$i
    $PY --generator mlp --init-seed $i --data-seed $i --shard $i:4 --out-dir $O/std/refdi_ds$i > $L/std_$i.log 2>&1
    $PY --generator clrg --feat-seed 0 --shared-moments --data-seed $i --shard $i:4 --out-dir $O/clrg/refdi_ds$i > $L/clrg_$i.log 2>&1
    $PY --generator resmlp --res-ref bures --res-zero-init --shared-moments --init-seed $i --data-seed $i --shard $i:4 \
        --out-dir $O/resmlp/refdi_ds$i > $L/resmlp_$i.log 2>&1 ) &
done
wait; echo DONE > $L/done
