#!/bin/bash
# Non-IID one-round federation on AFHQ dogs (class 207), ordinary fine-tuning: four clients = coat-colour groups.
# FID/KID against all real dogs, group shares, and the coupling law of the four clients.
set -e
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; T=experiments/backbone/drift_tangent.py; L=${CLRG_LOGS:-logs}; J=.venv-jax/bin/python
.venv/bin/python experiments/backbone/cat_modes.py 4 dog > $L/modes.log 2>&1
for g in 0 1 2 3; do
  [ -f $R/nl_dniid4_c$g/delta.msgpack ] || CUDA_VISIBLE_DEVICES=$g $J $T --domain dog --label 207 --steps 1500 --lr 1e-5 --nonlinear \
    --locality 300 --mae mae_latent_256 --group dog_modes4.npy:$g --seed $((60 + g)) --out $R/nl_dniid4_c$g > $L/c$g.log 2>&1 &
done; wait
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g $J $T --nonlinear --out $R/nl_dniid4_c$g.npz --sample $R/nl_dniid4_c$g/delta.msgpack --labels 207 --n 1000 > $L/s_c$g.log 2>&1 &
done; wait
D="$R/nl_dniid4_c0/delta.msgpack $R/nl_dniid4_c1/delta.msgpack $R/nl_dniid4_c2/delta.msgpack $R/nl_dniid4_c3/delta.msgpack"
CUDA_VISIBLE_DEVICES=0 $J $T --nonlinear --out $R/nl_dniid4_avg.npz --sample $D --coef 0.25 0.25 0.25 0.25 --labels 207 --n 1000 > $L/s_avg.log 2>&1
N="$R/nl_dniid4_c0.npz $R/nl_dniid4_c1.npz $R/nl_dniid4_c2.npz $R/nl_dniid4_c3.npz $R/nl_dniid4_avg.npz"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/backbone/eval_fid_domains.py --npz $N --labels 207 --domains dog --kid 2>&1 | grep -E "FID|Error" > $L/fid.log
DOM=dog CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/backbone/group_shares.py $N $R/nl_own_dog.npz 2>&1 | grep -E "shares" >> $L/fid.log
.venv/bin/python experiments/backbone/coupling_law.py nonlinear-dog4 $R/nl_dniid4_avg.npz $R/nl_dniid4_c{0,1,2,3}.npz >> $L/fid.log
echo DONE >> $L/fid.log
