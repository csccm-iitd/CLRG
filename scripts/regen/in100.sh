#!/bin/bash
# ImageNet-100 one-round federation: 25 clients x 4 disjoint classes, SD-VAE f8 latents at 128 px (d = 1024),
# standard CLRG flags (4000 steps, feature width 2048, public feature seed 0, full-split moments). ~2 h on 4 A100.
cd "$(dirname "$0")/../.."; P=.venv/bin/python; S=experiments/selection; AE=outputs/selection/in100/sdvae128; O=outputs/selection/in100_fed
L=${CLRG_LOGS:-logs}/in100; mkdir -p $L; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f $AE/test_latents.npy ] || CUDA_VISIBLE_DEVICES=0 $P $S/imagenet100_encode.py --out $AE --vae ${CLRG_DATA:-data}/vae/sd-vae-ft-mse --data-dir ${CLRG_DATA:-data}/imagenet100/data > $L/encode.log 2>&1
T="$P $S/merge_mmd_train.py --device cuda --steps 4000 --hidden-dim 256 --num-layers 3 --feat-width 2048 --ae-dir $AE --generator clrg --feat-seed 0 --probe-every 4000"
for g in 0 1 2 3; do
  ( for i in $(seq $g 4 24); do
      [ -f $O/client_$i/ckpt_final.pt ] || CUDA_VISIBLE_DEVICES=$g $T --own-classes $(seq -s, $((4 * i)) $((4 * i + 3))) --data-seed $i --out-dir $O/client_$i > $L/client_$i.log 2>&1
    done
    [ $g = 3 ] && { [ -f $O/pooled/ckpt_final.pt ] || CUDA_VISIBLE_DEVICES=3 $T --data-seed 99 --out-dir $O/pooled > $L/pooled.log 2>&1; } ) &
done; wait
CUDA_VISIBLE_DEVICES=0 $P $S/in100_fed_eval.py > $L/eval.log 2>&1; echo DONE >> $L/eval.log
