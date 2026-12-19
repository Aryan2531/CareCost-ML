#!/usr/bin/env bash
set -euo pipefail
FOLDS="${1:-5}"
python -u run.py eda
python -u scripts/task_worker.py --task regression --folds "$FOLDS"
python -u scripts/task_worker.py --task classification --folds "$FOLDS"
python -u run.py train-internal --folds "$FOLDS"
echo "CareCost complete. Upload outputs/submission/submission.csv to the leaderboard."
