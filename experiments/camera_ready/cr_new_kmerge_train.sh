#!/bin/bash
# New appendix result "merge 64 generators into one": 64 Standard and 64 CLRG members on disjoint shards i:64 of the
# AFHQ-cat W codes (outputs/selection/afhqcat_sg2w, 60k codes -> 937/938 per member).
# Same recipe as scripts/selection/train_sg2w_cat.sh (merge_mmd_train.py, 4000 steps, --hidden-dim 256 --num-layers 3
# --feat-width 2048; std: --init-seed i --data-seed i; clrg: --feat-seed 0 --shared-moments --data-seed i), except
# --probe-every 4000 (the 100-step probe trajectory is not needed here; it does not touch training).
# Usage: bash cr_new_kmerge_train.sh [KMAX=64] [PER_GPU=6]   (GPUs 0-3; compute node only)
set -e
cd "$(dirname "$0")/../.."
KMAX=${1:-64}; PER_GPU=${2:-6}
O=outputs/camera_ready/new_results/kmerge_cat; L=$O/logs; mkdir -p $L
PY="python experiments/selection/merge_mmd_train.py --device cuda --steps 4000 --probe-every 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048 --ae-dir outputs/selection/afhqcat_sg2w"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
jobs=$O/jobs.txt; : > $jobs
for i in $(seq 0 $((KMAX - 1))); do
  echo "$i std $PY --generator mlp --init-seed $i --data-seed $i --shard $i:$KMAX --out-dir $O/std/refdi_ds$i" >> $jobs
  echo "$i clrg $PY --generator clrg --feat-seed 0 --shared-moments --data-seed $i --shard $i:$KMAX --out-dir $O/clrg/refdi_ds$i" >> $jobs
done
run_one() {  # args: line "i arm cmd..."; GPU = job index mod 4
  i=$1; arm=$2; shift 2
  [ -f $O/$arm/refdi_ds$i/ckpt_final.pt ] && exit 0
  a=0; [ $arm = clrg ] && a=1
  export CUDA_VISIBLE_DEVICES=$(( (2 * i + a) % 4 ))
  "$@" > $L/${arm}_$i.log 2>&1 || echo "FAILED $arm $i" >> $L/failed.txt
}
export -f run_one; export O L
xargs -P $((4 * PER_GPU)) -L 1 bash -c 'run_one "$@"' _ < $jobs
echo DONE > $L/done; date
