#!/bin/bash
# Complete and verify everything Priming post-training needs, then convert the OT encoders.
# 1) multi-connection fetch of pinned files; 2) official sha256 verification (+ hub refs);
# 3) official CPU conversion of the pixel-MAE and ConvNeXt matching encoders.
set -eo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
PY=${PY:-$REPO/.venv/bin/python}
R=$(realpath ${CLRG_DATA:-data})/priming_imagenet; L=$(realpath -m ${CLRG_LOGS:-logs}); mkdir -p $L
cd $REPO/scripts/data
$PY fetch_priming.py --root $R --groups posttraining conversion dataset --workers 64
cd $REPO/third_party/priming
for g in posttraining conversion dataset; do
  $PY scripts/download_assets.py --group $g --root $R > $L/priming_verify_$g.log
  echo "[$g] verified"
done
# The converted files are verified against the release SHA256, which needs the pinned torch 2.6.0
# (CPU is enough): PYCONV=path/to/torch2.6/python. A newer torch writes a different archive.
if [ ! -f $R/assets/ot/representations/mae_encoder.pt ]; then
  ${PYCONV:-$PY} scripts/convert_ot_encoders.py --root $R
fi
echo FETCH_DONE
