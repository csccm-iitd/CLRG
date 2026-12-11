# Drift-B tangent composition for cr_appx_drift_contributors (GPU). Run from the repo root.
# Pretrained (no delta), each contributor alone, and the three deltas summed (coefficients 1 1 1); seed 0, 32 per class.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CLRG_DATA=$PWD/data
R=outputs/backbone/runs; O=outputs/camera_ready/contrib; PY=.venv-jax/bin/python; S=experiments/backbone/drift_tangent.py
mkdir -p $O; A="--labels 281 207 291 --n 32 --seed 0"
$PY $S --sample $A --out $O/pre.npz
$PY $S --sample $R/tanloc300_cat/delta.msgpack $R/tanloc300_dog/delta.msgpack $R/tanloc300_wild/delta.msgpack --coef 1 1 1 $A --out $O/c3_coef1.npz
for c in cat dog wild; do $PY $S --sample $R/tanloc300_$c/delta.msgpack --coef 1 $A --out $O/own_$c.npz; done
.venv/bin/python experiments/camera_ready/cr_contrib_decode.py && cp $O/tiles.npz outputs/camera_ready/tiles/contrib.npz
