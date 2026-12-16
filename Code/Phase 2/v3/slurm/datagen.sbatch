#!/bin/bash
# Render one slice of a v3 split with Blender (Cycles GPU).
#   DATA=/path/deepvio_v3 SPLIT=train START=0 COUNT=20 sbatch v3/slurm/datagen.sbatch
#   ARGS="--frames 10" ...                     # quick smoke test
#   BLENDER_XLIBS=/path/xlibs ...              # GPU nodes missing X client libs
#SBATCH -J dvio_datagen
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -t 04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
BLENDER=${BLENDER:-blender}
[[ -n ${BLENDER_XLIBS:-} ]] && export LD_LIBRARY_PATH=$BLENDER_XLIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
START_T=$(date +%s)
set +o pipefail
"$BLENDER" -b --factory-startup --python-exit-code 1 -P v3/blender_datagen_v3.py -- \
  --out "$DATA" --textures "$DATA/textures" --split "$SPLIT" --start "${START:-0}" ${COUNT:+--count $COUNT} ${ARGS:-} 2>&1 \
  | grep -vE "^Fra:|Synchronizing|Updating|Loading render kernels|Saved:|Time:|Remaining|^ +Time"
rc=${PIPESTATUS[0]}
echo "[datagen] exit $rc after $(( $(date +%s) - START_T )) s"
exit $rc
