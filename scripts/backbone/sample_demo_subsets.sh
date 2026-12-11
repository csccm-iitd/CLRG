#!/bin/bash
# Project-page demo: every subset S of the 4 non-IID cat clients (ordinary fine-tunes, nl_niid4_c*), weight average
# of the deltas in S (S empty = pretrained), cat 281, n=12, seed 0 (same noise for every subset). 3 GPUs.
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; O=$R/demo_subsets; T=experiments/backbone/drift_tangent.py; J=.venv-jax/bin/python; mkdir -p $O
export XLA_PYTHON_CLIENT_PREALLOCATE=false
GPUS=(${GPUS:-0 1 2}); i=0
for m in $(seq 0 15); do
  S=""; C=""; n=0; for c in 0 1 2 3; do (( (m >> c) & 1 )) && { S="$S $R/nl_niid4_c$c/delta.msgpack"; n=$((n + 1)); }; done
  [ $n -gt 0 ] && C=$(for ((j = 0; j < n; j++)); do echo -n "$(python3 -c "print(1/$n)") "; done)
  out=$O/s$(printf %02d $m).npz
  [ -f $out ] || CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]} $J $T --nonlinear --out $out --sample $S ${C:+--coef $C} --labels 281 --n 12 --seed 0 > /dev/null 2>&1 &
  i=$((i + 1)); (( i % ${#GPUS[@]} == 0 )) && wait
done; wait; ls $O | wc -l
