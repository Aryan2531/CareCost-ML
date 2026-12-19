param([int]$Folds = 5)
$ErrorActionPreference = "Stop"

Write-Host "[1/4] EDA"
python -u run.py eda
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/4] Regression model ladder"
python -u scripts/task_worker.py --task regression --folds $Folds
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/4] Classification model ladder"
python -u scripts/task_worker.py --task classification --folds $Folds
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/4] Evaluation, model card, app models and submission"
python -u run.py train-internal --folds $Folds
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "CareCost complete. Upload outputs/submission/submission.csv to the leaderboard."
