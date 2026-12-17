#!/bin/bash
# After training: pick the TYPICAL test sequence (FUSED model ATE closest to the median, not the best),
# render it in Blender, composite the HUD and write docs/assets/deepvio_flight_cinematic.{mp4,webp}.
#   DATA=/path/deepvio_v3 TAG=rand FUSED=film1 sbatch v3/slurm/video_pipeline.sbatch
#   STAGE=render FRAMES=1-360 ... / STAGE=composite ...   (split the render over GPUs)
#SBATCH -J dvio_video
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 03:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-python}; BLENDER=${BLENDER:-blender}; FF=${FF:-ffmpeg}; TAG=${TAG:-rand}; FUSED=${FUSED:-film1}; STAGE=${STAGE:-all}
M=v3/results/$TAG/metrics.json
SEQ=${SEQ:-$($PY -c "
import json, numpy as np
s = json.load(open('$M'))['test']['sequences']
a = np.array([r['$FUSED']['ate'] for r in s]); i = int(np.argmin(np.abs(a - np.median(a))))
print(s[i]['seq'])")}
echo "[video] typical test sequence: $SEQ"
OUT=v3/video/test_$SEQ
[[ -n ${BLENDER_XLIBS:-} ]] && export LD_LIBRARY_PATH=$BLENDER_XLIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
if [[ $STAGE != composite ]]; then
set +o pipefail
"$BLENDER" -b --factory-startup --python-exit-code 1 -P v3/render_video.py -- --data "$DATA" --split test --seq "$SEQ" \
  --traj v3/results/$TAG/traj_test.npz --models $FUSED vo --out "$OUT" ${FRAMES:+--frames $FRAMES} 2>&1 \
  | grep -vE "^Fra:|Synchronizing|Updating|Loading render kernels|Saved:|Time:|Remaining|^ +Time"
rc=${PIPESTATUS[0]}; set -o pipefail
(( rc == 0 )) || { echo "[video] blender failed ($rc)"; exit $rc; }
fi
[[ $STAGE == render ]] && exit 0
mkdir -p ../../docs/assets
$PY v3/composite_video.py --render "$OUT" --data "$DATA" --traj v3/results/$TAG/traj_test.npz \
  --out ../../docs/assets/deepvio_flight_cinematic --ffmpeg "$FF"
ls -la ../../docs/assets/deepvio_flight_cinematic.*
