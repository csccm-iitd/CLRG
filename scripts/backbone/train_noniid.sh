#!/bin/bash
# Non-IID one-round federation on Drift-B: four clients, each holding one appearance group of AFHQ cats
# (experiments/backbone/cat_modes.py: dark, tabby/ginger, black-and-white, light). Each client alone vs the one-round average;
# FID/KID against all real cats (n = 1000).
set -e
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; T=experiments/backbone/drift_tangent.py; L=${CLRG_LOGS:-logs}; mkdir -p $L; J=.venv-jax/bin/python
for g in 0 1 2 3; do
  [ -f $R/niid4_c$g/delta.msgpack ] || CUDA_VISIBLE_DEVICES=$g $J $T --domain cat --label 281 --steps 1500 --lr 1e-5 \
    --locality 300 --mae mae_latent_256 --group cat_modes4.npy:$g --seed $((50 + g)) --out $R/niid4_c$g > $L/niid4_c$g.log 2>&1 &
done; wait
D="$R/niid4_c0/delta.msgpack $R/niid4_c1/delta.msgpack $R/niid4_c2/delta.msgpack $R/niid4_c3/delta.msgpack"
for g in 0 1 2 3; do
  [ -f $R/niid4_c$g.npz ] || CUDA_VISIBLE_DEVICES=$g $J $T --out $R/niid4_c$g.npz --sample $R/niid4_c$g/delta.msgpack --labels 281 --n 1000 > $L/s_c$g.log 2>&1 &
done; wait
CUDA_VISIBLE_DEVICES=0 $J $T --out $R/niid4_avg.npz --sample $D --coef 0.25 0.25 0.25 0.25 --labels 281 --n 1000 > $L/s_avg.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/backbone/eval_fid_domains.py --npz $R/niid4_c0.npz $R/niid4_c1.npz $R/niid4_c2.npz \
  $R/niid4_c3.npz $R/niid4_avg.npz --labels 281 --domains cat --kid 2>&1 | grep -E "FID|Error" > $L/niid_fid.log
echo DONE >> $L/niid_fid.log
