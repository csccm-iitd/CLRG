#!/bin/bash
# Ordinary (non-tangent) fine-tuning control for the Drift-B federation: G(theta_0 + delta) instead of
# G(theta_0) + J delta, same setting as train_fed_k.sh. Four cat clients and their weight average, the all-data model,
# and cat + dog composition compared with the tangent pair.
set -e
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; T=experiments/backbone/drift_tangent.py; L=${CLRG_LOGS:-logs}; mkdir -p $L; J=.venv-jax/bin/python
COMMON="--steps 1500 --lr 1e-5 --locality 300 --mae mae_latent_256 --nonlinear"
tr() { [ -f $R/$1/delta.msgpack ] || CUDA_VISIBLE_DEVICES=$2 $J $T $COMMON ${@:3} --out $R/$1 > $L/$1.log 2>&1; }
tr nl_fed4_c0 0 --domain cat --label 281 --data-frac 0:0.25 --seed 40 &
tr nl_fed4_c1 1 --domain cat --label 281 --data-frac 0.25:0.5 --seed 41 &
tr nl_fed4_c2 2 --domain cat --label 281 --data-frac 0.5:0.75 --seed 42 &
tr nl_fed4_c3 3 --domain cat --label 281 --data-frac 0.75:1.0 --seed 43 &
wait
tr nl_pooled_cat 0 --domain cat --label 281 --seed 0 &
tr nl_dog 1 --domain dog --label 207 --seed 0 &
wait
s() { [ -f $R/$1.npz ] || CUDA_VISIBLE_DEVICES=$2 $J $T --out $R/$1.npz ${@:3} --n 1000 > $L/s_$1.log 2>&1; }
N=$R/nl_fed4_c; NL=--nonlinear
s nl_fed4_c0 0 $NL --sample ${N}0/delta.msgpack --labels 281 & s nl_fed4_c1 1 $NL --sample ${N}1/delta.msgpack --labels 281 &
s nl_fed4_c2 2 $NL --sample ${N}2/delta.msgpack --labels 281 & s nl_fed4_c3 3 $NL --sample ${N}3/delta.msgpack --labels 281 &
wait
s nl_fed4_avg 0 $NL --sample ${N}0/delta.msgpack ${N}1/delta.msgpack ${N}2/delta.msgpack ${N}3/delta.msgpack --coef 0.25 0.25 0.25 0.25 --labels 281 &
s nl_pooled 1 $NL --sample $R/nl_pooled_cat/delta.msgpack --labels 281 &
s nl_own_dog 2 $NL --sample $R/nl_dog/delta.msgpack --labels 207 &
s nl_catdog 3 $NL --sample $R/nl_pooled_cat/delta.msgpack $R/nl_dog/delta.msgpack --labels 281 207 &
wait
s tan_catdog 0 --sample $R/tanloc300_cat/delta.msgpack $R/tanloc300_dog/delta.msgpack --labels 281 207 &
s tan_own_dog 1 --sample $R/tanloc300_dog/delta.msgpack --labels 207 &
s tan_own_cat 2 --sample $R/tanloc300_cat/delta.msgpack --labels 281 &
wait
P=.venv/bin/python; E=experiments/backbone/eval_fid_domains.py; F=$L/nonlinear_fid.log
CUDA_VISIBLE_DEVICES=0 $P $E --npz $R/nl_fed4_c0.npz $R/nl_fed4_c1.npz $R/nl_fed4_c2.npz $R/nl_fed4_c3.npz $R/nl_fed4_avg.npz \
  $R/nl_pooled.npz $R/tan_own_cat.npz --labels 281 --domains cat --kid 2>&1 | grep -E "FID|Error" > $F
CUDA_VISIBLE_DEVICES=0 $P $E --npz $R/nl_catdog.npz $R/tan_catdog.npz --labels 281 207 --domains cat dog --kid 2>&1 | grep -E "FID|Error" >> $F
CUDA_VISIBLE_DEVICES=0 $P $E --npz $R/nl_own_dog.npz $R/tan_own_dog.npz --labels 207 --domains dog --kid 2>&1 | grep -E "FID|Error" >> $F
echo DONE >> $F
