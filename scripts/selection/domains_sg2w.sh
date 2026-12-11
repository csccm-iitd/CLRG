#!/bin/bash
# Coupling figure on more public StyleGAN2 domains (one GPU per domain): build W codes, train the
# three arms (train_sg2w_cat.sh), render fig_coupling_<domain>.
cd "$(dirname "$0")/../.."; L=${CLRG_LOGS:-logs}
run() { export SG_MODEL=$1 CUDA_VISIBLE_DEVICES=$2 GPUS=$2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  .venv/bin/python experiments/selection/stylegan_latents.py build > $L/dom_$1.log 2>&1 && \
  scripts/selection/train_sg2w_cat.sh >> $L/dom_$1.log 2>&1 && \
  (cd plots && ../.venv/bin/python make_coupling_figure.py >> $L/dom_$1.log 2>&1) && echo "$1 done" >> $L/dom_$1.log; }
run afhqdog 0 & run afhqwild 1 & run metfaces 2 & wait
