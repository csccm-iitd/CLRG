#!/bin/bash
# Latents for the federation figure (plots/make_federation_figure.py): cat 281, n=8, seed 0 (identical noise in
# every column): pretrained, clients 0/1 of K, their one-round average, the all-data client.  Usage: sample_fedfig.sh K
set -e
cd "$(dirname "$0")/../.."
K=${1:-4}; R=outputs/backbone/runs; O=$R/fedfig/k$K; T=experiments/backbone/drift_tangent.py; J=.venv-jax/bin/python; mkdir -p $O
if [ $K = 2 ]; then C0=$R/half_a_cat; C1=$R/half_b_cat; ALL="$C0/delta.msgpack $C1/delta.msgpack"
else C0=$R/fed${K}_c0; C1=$R/fed${K}_c1; ALL=$(for ((i = 0; i < K; i++)); do echo -n "$R/fed${K}_c$i/delta.msgpack "; done); fi
COEF=$(for ((i = 0; i < K; i++)); do echo -n "$(python3 -c "print(1/$K)") "; done)
S="--labels 281 --n 8 --seed 0"
[ -f $O/pre.npz ] || $J $T --out $O/pre.npz --sample $S
[ -f $O/c0.npz ] || $J $T --out $O/c0.npz --sample $C0/delta.msgpack $S
[ -f $O/c1.npz ] || $J $T --out $O/c1.npz --sample $C1/delta.msgpack $S
[ -f $O/avg.npz ] || $J $T --out $O/avg.npz --sample $ALL --coef $COEF $S
[ -f $O/pooled.npz ] || $J $T --out $O/pooled.npz --sample $R/tanloc300_cat/delta.msgpack $S
