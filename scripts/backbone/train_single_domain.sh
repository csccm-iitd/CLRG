#!/bin/bash
# Single-domain tangent updates of Drifting-B used by the composition and federation results (arguments as recorded in each
# run's meta.json): cat and dog at locality 300 and 1000, and the two half-data cat clients. ~30 min per run on one A100.
cd "$(dirname "$0")/../.."
R=outputs/backbone/runs; T=experiments/backbone/drift_tangent.py; J=.venv-jax/bin/python; L=${CLRG_LOGS:-logs}; mkdir -p $L
C="--steps 1500 --lr 1e-5 --mae mae_latent_256"
run() { [ -f $R/$1/delta.msgpack ] || CUDA_VISIBLE_DEVICES=$2 $J $T $C ${@:3} --out $R/$1 > $L/$1.log 2>&1; }
run tanloc300_cat 0 --domain cat --label 281 --locality 300 & run tanloc300_dog 1 --domain dog --label 207 --locality 300 &
run tanloc1000_cat 2 --domain cat --label 281 --locality 1000 & run tanloc1000_dog 3 --domain dog --label 207 --locality 1000 &
wait
run half_a_cat 0 --domain cat --label 281 --locality 300 --data-frac 0:0.5 --seed 1 & run half_b_cat 1 --domain cat --label 281 --locality 300 --data-frac 0.5:1 --seed 2 &
wait
