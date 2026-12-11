#!/bin/bash
# Headline Drift-B FIDs with n = 5000 samples (ordinary fine-tunes: pretrained, all-data, IID and non-IID averages, dogs).
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; T=experiments/backbone/drift_tangent.py; L=${CLRG_LOGS:-logs}; J=.venv-jax/bin/python; P=.venv/bin/python; E=experiments/backbone/eval_fid_domains.py
n=(0 1 2 3); s() { CUDA_VISIBLE_DEVICES=$1 $J $T --nonlinear --out $R/$2_n5k.npz --sample "${@:4}" --labels $3 --n 5000 > /dev/null 2>&1; }
s 0 nl_pooled 281 $R/nl_pooled_cat/delta.msgpack &
s 1 nl_fed4_avg 281 $R/nl_fed4_c{0,1,2,3}/delta.msgpack --coef 0.25 0.25 0.25 0.25 &
s 2 nl_niid4_avg 281 $R/nl_niid4_c{0,1,2,3}/delta.msgpack --coef 0.25 0.25 0.25 0.25 &
s 3 nl_pre 281 &
wait
s 0 nl_own_dog 207 $R/nl_dog/delta.msgpack &
s 1 nl_dniid4_avg 207 $R/nl_dniid4_c{0,1,2,3}/delta.msgpack --coef 0.25 0.25 0.25 0.25 &
wait
CUDA_VISIBLE_DEVICES=0 $P $E --npz $R/nl_pre_n5k.npz $R/nl_pooled_n5k.npz $R/nl_fed4_avg_n5k.npz $R/nl_niid4_avg_n5k.npz --labels 281 --domains cat --kid 2>&1 | grep -E "FID|Error" > $L/fid.log
CUDA_VISIBLE_DEVICES=0 $P $E --npz $R/nl_own_dog_n5k.npz $R/nl_dniid4_avg_n5k.npz --labels 207 --domains dog --kid 2>&1 | grep -E "FID|Error" >> $L/fid.log
echo DONE >> $L/fid.log
