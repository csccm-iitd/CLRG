#!/bin/bash
# New appendix result "exact unlearning by subtraction" (AFHQ-cat W space). Partition (cr_new_unlearn_prep.py): among the first 24000
# training W codes, client 3 owns the "dark cats" (lowest 15% luminance of the decoded image, cr_new_unlearn_attr.py); clients 0-2 own
# IID thirds (i:3) of the remaining codes. Same trainer / hyper-parameters as scripts/selection/train_sg2w_cat.sh (4000 steps,
# --hidden-dim 256 --num-layers 3 --feat-width 2048; std: --init-seed i --data-seed i; clrg: --feat-seed 0 --shared-moments --data-seed i),
# data given by --train-idx; --probe-every 4000. Usage: bash cr_new_unlearn_train.sh (compute node, GPUs 0-3)
set -e
cd "$(dirname "$0")/../.."
O=outputs/camera_ready/new_results/unlearn_cat; L=$O/logs; mkdir -p $L
python experiments/camera_ready/cr_new_unlearn_prep.py
PY="python experiments/selection/merge_mmd_train.py --device cuda --steps 4000 --probe-every 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048 --ae-dir outputs/selection/afhqcat_sg2w"
for i in 0 1 2 3; do
  ( export CUDA_VISIBLE_DEVICES=$i
    $PY --generator mlp --init-seed $i --data-seed $i --train-idx $O/idx_client$i.npy --out-dir $O/std/client$i > $L/std_$i.log 2>&1 &
    $PY --generator clrg --feat-seed 0 --shared-moments --data-seed $i --train-idx $O/idx_client$i.npy --out-dir $O/clrg/client$i > $L/clrg_$i.log 2>&1 &
    wait ) &
done
wait; echo DONE > $L/done; date
