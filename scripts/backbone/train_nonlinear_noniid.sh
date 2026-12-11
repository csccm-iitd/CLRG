#!/bin/bash
# Non-IID cat clients (as train_noniid.sh) with ordinary fine-tuning (--nonlinear): FID, group shares and coupling law.
set -e
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; T=experiments/backbone/drift_tangent.py; L=${CLRG_LOGS:-logs}; J=.venv-jax/bin/python
for g in 0 1 2 3; do
  [ -f $R/nl_niid4_c$g/delta.msgpack ] || CUDA_VISIBLE_DEVICES=$g $J $T --domain cat --label 281 --steps 1500 --lr 1e-5 --nonlinear \
    --locality 300 --mae mae_latent_256 --group cat_modes4.npy:$g --seed $((50 + g)) --out $R/nl_niid4_c$g > $L/nl_niid4_c$g.log 2>&1 &
done; wait
for g in 0 1 2 3; do
  [ -f $R/nl_niid4_c$g.npz ] || CUDA_VISIBLE_DEVICES=$g $J $T --nonlinear --out $R/nl_niid4_c$g.npz --sample $R/nl_niid4_c$g/delta.msgpack --labels 281 --n 1000 > $L/s_c$g.log 2>&1 &
done; wait
D="$R/nl_niid4_c0/delta.msgpack $R/nl_niid4_c1/delta.msgpack $R/nl_niid4_c2/delta.msgpack $R/nl_niid4_c3/delta.msgpack"
CUDA_VISIBLE_DEVICES=0 $J $T --nonlinear --out $R/nl_niid4_avg.npz --sample $D --coef 0.25 0.25 0.25 0.25 --labels 281 --n 1000 > $L/s_avg.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/backbone/eval_fid_domains.py --npz $R/nl_niid4_c0.npz $R/nl_niid4_c1.npz $R/nl_niid4_c2.npz \
  $R/nl_niid4_c3.npz $R/nl_niid4_avg.npz --labels 281 --domains cat --kid 2>&1 | grep -E "FID|Error" > $L/fid.log
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/backbone/group_shares.py $R/nl_niid4_c0.npz $R/nl_niid4_c1.npz $R/nl_niid4_c2.npz \
  $R/nl_niid4_c3.npz $R/nl_niid4_avg.npz 2>&1 | grep -E "shares" >> $L/fid.log
.venv/bin/python experiments/backbone/coupling_law.py nonlinear-nonIID4 $R/nl_niid4_avg.npz $R/nl_niid4_c{0,1,2,3}.npz >> $L/fid.log
echo DONE >> $L/fid.log
