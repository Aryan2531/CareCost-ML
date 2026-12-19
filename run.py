import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REGRESSION_MODELS = [
    "Linear Regression",
    "Linear Regression (log target)",
    "Polynomial Ridge (degree 2)",
    "Ridge",
    "Ridge (log target)",
    "Lasso",
    "Elastic Net",
    "Decision Tree",
    "Bagging",
    "Random Forest",
    "AdaBoost",
    "ANN - MLP",
    "XGBoost",
]
CLASSIFICATION_MODELS = [
    "Logistic Regression",
    "Decision Tree",
    "Bagging",
    "Random Forest",
    "AdaBoost",
    "ANN - MLP",
    "XGBoost",
]


def _run(command):
    subprocess.run(command, cwd=ROOT, check=True)


def _run_workers(folds, baseline_only=False):
    worker = ROOT / "scripts" / "task_worker.py"
    for task in ("regression", "classification"):
        command = [sys.executable, str(worker), "--task", task, "--folds", str(folds)]
        if baseline_only:
            command.append("--baseline-only")
        _run(command)


def main():
    parser = argparse.ArgumentParser(description="CareCost dual-target ML case study")
    parser.add_argument("command", choices=["all", "eda", "train", "train-internal", "submit"], nargs="?", default="all")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--baseline-only", action="store_true", help="Fast linear/logistic smoke test only; not full submission evidence")
    args = parser.parse_args()

    # Each model family is trained in its own process to isolate native BLAS/OpenMP
    # state; this keeps the complete model ladder reproducible on Windows and Linux.
    if args.command == "all":
        _run([sys.executable, str(ROOT / "run.py"), "eda"])
        _run_workers(args.folds, args.baseline_only)
        command = [sys.executable, str(ROOT / "run.py"), "train-internal", "--folds", str(args.folds)]
        if args.baseline_only:
            command.append("--baseline-only")
        _run(command)
    elif args.command == "train":
        _run_workers(args.folds, args.baseline_only)
        command = [sys.executable, str(ROOT / "run.py"), "train-internal", "--folds", str(args.folds)]
        if args.baseline_only:
            command.append("--baseline-only")
        _run(command)
    elif args.command == "eda":
        from src.eda import run_eda
        run_eda()
    elif args.command == "train-internal":
        from src.training import run_training
        run_training(cv_folds=args.folds, baseline_only=args.baseline_only)
    elif args.command == "submit":
        from src.submission import create_submission
        create_submission()


if __name__ == "__main__":
    main()
