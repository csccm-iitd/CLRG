#!/bin/bash
# train_sg2w.sh for the other public StyleGAN2 domains (SG_MODEL = afhqcat, afhqdog, afhqwild, metfaces).
cd "$(dirname "$0")/../.."
M=${SG_MODEL:-afhqcat}; T=${M#afhq}; [ $M = metfaces ] && T=metfaces    # run suffix: cat, dog, wild, metfaces
AE=outputs/selection/${M}_sg2w; O=outputs/selection/sg2w_models/$T; L=${CLRG_LOGS:-logs}/sg2w_models/$T; mkdir -p $L
PY=".venv/bin/python experiments/selection/merge_mmd_train.py --device cuda --steps 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048 --ae-dir $AE"
GPUS=(${GPUS:-2 3})
for i in 0 1 2 3; do
  ( export CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]}
    $PY --generator mlp --init-seed $i --data-seed $i --shard $i:4 --out-dir $O/std/refdi_ds$i > $L/std_$i.log 2>&1
    $PY --generator clrg --feat-seed 0 --shared-moments --data-seed $i --shard $i:4 --out-dir $O/clrg/refdi_ds$i > $L/clrg_$i.log 2>&1
    $PY --generator resmlp --res-ref bures --res-zero-init --shared-moments --init-seed $i --data-seed $i --shard $i:4 \
        --out-dir $O/resmlp/refdi_ds$i > $L/resmlp_$i.log 2>&1 ) &
done
wait; echo DONE > $L/done
