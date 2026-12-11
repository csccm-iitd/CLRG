#!/bin/bash
# One-round federated scaling on Drift-B (tangent updates, drifting loss, AFHQ cats as ImageNet class 281, locality 300).
# k = 4 and 8 clients on disjoint shards, one seed per client; each client alone and the mean of the k updates.
# Then samples (n = 1000 per model) and FID/KID against real cats.
set -e
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; T=experiments/backbone/drift_tangent.py; L=${CLRG_LOGS:-logs}; mkdir -p $L; J=.venv-jax/bin/python
COMMON="--domain cat --label 281 --steps 1500 --lr 1e-5 --locality 300 --mae mae_latent_256"
jobs_=()
for k in 4 8; do for ((i = 0; i < k; i++)); do jobs_+=("$k:$i"); done; done
run_round() {   # train up to 4 clients in parallel, one per GPU
  local g=0
  for kv in "$@"; do IFS=: read k i <<< $kv
    lo=$(python3 -c "print($i/$k)"); hi=$(python3 -c "print(($i+1)/$k)")
    [ -f $R/fed${k}_c$i/delta.msgpack ] || CUDA_VISIBLE_DEVICES=$g $J $T $COMMON --data-frac $lo:$hi --seed $((10 * k + i)) \
      --out $R/fed${k}_c$i > $L/fed${k}_c$i.log 2>&1 &
    g=$((g + 1))
  done; wait
}
for ((s = 0; s < ${#jobs_[@]}; s += 4)); do run_round "${jobs_[@]:s:4}"; done

S=()   # sampling: every lone client, and the mean of k
for k in 4 8; do
  for ((i = 0; i < k; i++)); do S+=("$R/fed${k}_c$i.npz|--sample $R/fed${k}_c$i/delta.msgpack"); done
  D=$(for ((i = 0; i < k; i++)); do echo -n "$R/fed${k}_c$i/delta.msgpack "; done)
  C=$(for ((i = 0; i < k; i++)); do echo -n "$(python3 -c "print(1/$k)") "; done)
  S+=("$R/fed${k}_avg.npz|--sample $D --coef $C")
done
for ((s = 0; s < ${#S[@]}; s += 4)); do g=0
  for e in "${S[@]:s:4}"; do out=${e%%|*}; arg=${e#*|}
    [ -f $out ] || CUDA_VISIBLE_DEVICES=$g $J $T --out $out $arg --labels 281 --n 1000 > $L/s_$(basename $out .npz).log 2>&1 &
    g=$((g + 1))
  done; wait
done
P=.venv/bin/python; E=experiments/backbone/eval_fid_domains.py
NPZ=$(for e in "${S[@]}"; do echo -n "${e%%|*} "; done)
CUDA_VISIBLE_DEVICES=0 $P $E --npz $NPZ --labels 281 --domains cat --kid 2>&1 | grep -E "FID|Error" > $L/fed_fid.log
echo DONE >> $L/fed_fid.log
