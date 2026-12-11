#!/bin/bash
# MNIST d=6 AE + CLRG arm (Tab. A2 row). Run from the repository root.
set -e
R=$(pwd); D=$(realpath ${CLRG_DATA:-data})/torchvision
(cd references/base && python -m mnist.train_ae --data-root $D --run-root $R/outputs/mnist/ae_runs)
run=$(ls -d outputs/mnist/ae_runs/*_latent6 | tail -n 1)
(cd references/base && python -m mnist.encode_latents --ae-ckpt $R/$run/ae_final.pt --data-root $D)
ln -sfn $(basename $run) outputs/mnist/ae_runs/current; ln -sfn ae_runs/$(basename $run) outputs/mnist/ae_d6
for s in 0 1 2 3 4 5 6 7; do
  python experiments/selection/merge_mmd_train.py --steps 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048     --ae-dir outputs/mnist/ae_d6 --generator clrg --feat-seed 0 --init-seed $s --data-seed $s     --out-dir outputs/selection/merge_clrg_mnist/refdi_ds$s
done
