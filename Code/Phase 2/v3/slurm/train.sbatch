#!/bin/bash
# Train vo -> io -> film1 -> film2 (two-stage, init from vo) on one training split, then evaluate.
#   DATA=/path/deepvio_v3 TAG=rand TRAIN_SPLIT=train sbatch v3/slurm/train.sbatch
#   DATA=... TAG=fixed TRAIN_SPLIT=fixed sbatch v3/slurm/train.sbatch      # ablation
#   MODELS="vo film2" ...                                                    # subset
#SBATCH -J dvio_train
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 12:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-python}
TAG=${TAG:-rand}; TRAIN_SPLIT=${TRAIN_SPLIT:-train}
R=v3/runs
for m in ${MODELS:-vo io film1 film2}; do
  if [[ -f $R/${TAG}_$m/best.pt && -z ${FORCE:-} ]]; then echo "[skip] $m"; continue; fi
  echo "=== $TAG / $m ==="
  extra=""; [[ $m == film2 ]] && extra="--init $R/${TAG}_vo/best.pt"
  $PY v3/train_v3.py --data "$DATA" --model $m --train-split "$TRAIN_SPLIT" --tag "$TAG" --out $R $extra ${TRAIN_ARGS:-}
done
specs=""; for m in vo io film1 film2; do [[ -f $R/${TAG}_$m/best.pt ]] && specs+=" $m=$R/${TAG}_$m/best.pt"; done
$PY v3/eval_v3.py --data "$DATA" --splits test unseen --models $specs --out v3/results/$TAG
