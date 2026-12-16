#!/bin/bash
# Render the result video for one sequence (Cycles GPU). Split long renders with FRAMES=a-b.
#   DATA=... SPLIT=test SEQ=seq_005 TRAJ=v3/results/rand/traj_test.npz OUT=v3/video/x sbatch v3/slurm/video.sbatch
#   ARGS="--preview" ...  |  FRAMES=1-300 ...
#SBATCH -J dvio_video
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 06:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
BLENDER=${BLENDER:-blender}
[[ -n ${BLENDER_XLIBS:-} ]] && export LD_LIBRARY_PATH=$BLENDER_XLIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
set +o pipefail
"$BLENDER" -b --factory-startup --python-exit-code 1 -P v3/render_video.py -- --data "$DATA" --split "${SPLIT:-test}" \
  --seq "$SEQ" --traj "$TRAJ" --out "$OUT" ${MODELS:+--models $MODELS} ${FRAMES:+--frames $FRAMES} ${ARGS:-} 2>&1 \
  | grep -vE "^Fra:|Synchronizing|Updating|Loading render kernels|Saved:|Time:|Remaining|^ +Time"
exit ${PIPESTATUS[0]}
