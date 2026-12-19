@echo off
set FOLDS=5
if not "%~1"=="" set FOLDS=%~1
python -u run.py eda
if errorlevel 1 exit /b %errorlevel%
python -u scripts\task_worker.py --task regression --folds %FOLDS%
if errorlevel 1 exit /b %errorlevel%
python -u scripts\task_worker.py --task classification --folds %FOLDS%
if errorlevel 1 exit /b %errorlevel%
python -u run.py train-internal --folds %FOLDS%
if errorlevel 1 exit /b %errorlevel%
echo CareCost complete. Upload outputs\submission\submission.csv to the leaderboard.
