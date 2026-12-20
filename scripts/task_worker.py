"""Train one target family in isolation and persist CV, holdout and full-fit artifacts.

Each candidate uses the same deterministic stratified split. All preprocessing is
inside the estimator Pipeline, so every CV fold fits transformations on its own
training partition. The full-fit artifact is for inference; the holdout artifact
is retained for validation diagnostics.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_DIR, OUTPUT_DIR, RANDOM_STATE, REGRESSION_TARGET, CLASSIFICATION_TARGET
from src.ann_evidence import save_ann_learning_curves
from src.data import clean_targets, feature_columns, load_datasets
from src.evaluation import classifier_probabilities, regression_metrics
from src.models import regression_models, classification_models
from src.training import _cv_regression, _cv_classification


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["regression", "classification"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()

    train, _, _ = load_datasets()
    train = clean_targets(train)
    X = train[feature_columns(train)].copy()
    y_reg = train[REGRESSION_TARGET].astype(float)
    y_cls = train[CLASSIFICATION_TARGET].astype(int)
    X_train, X_valid, y_reg_train, y_reg_valid, y_cls_train, y_cls_valid = train_test_split(
        X, y_reg, y_cls, test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls,
    )

    if args.task == "regression":
        y_train, y_valid, y_full = y_reg_train, y_reg_valid, y_reg
        candidates = regression_models(baseline_only=args.baseline_only)
        cv_function = _cv_regression
    else:
        y_train, y_valid, y_full = y_cls_train, y_cls_valid, y_cls
        candidates = classification_models(y_cls_train, baseline_only=args.baseline_only)
        cv_function = _cv_classification

    results = {}
    print(f"Rows: {len(X):,}; features: {X.shape[1]}; task: {args.task}", flush=True)
    print("Preprocessing is encapsulated in each sklearn Pipeline; no global fit is performed.", flush=True)
    for name, model in candidates.items():
        print(f"[{args.task}] {name}: {args.folds}-fold CV", flush=True)
        cv = cv_function(model, X_train, y_train, args.folds)
        model.fit(X_train, y_train)
        row = {"model": name, "status": "ok", **cv}
        estimator = model.named_steps["model"]
        if name == "ANN - MLP":
            ann_evidence = save_ann_learning_curves(model, args.task, OUTPUT_DIR)
            row["ann_early_stopping"] = ann_evidence["early_stopping"]
            row["ann_epochs_completed"] = ann_evidence["epochs_completed"]
            row["ann_best_validation_score"] = ann_evidence["best_validation_score"]
            row["ann_learning_curve_plot"] = ann_evidence["learning_curve_plot"]
            row["ann_learning_curve_csv"] = ann_evidence["learning_curve_csv"]
        if hasattr(estimator, "oob_score_"):
            row["oob_score"] = float(estimator.oob_score_)
        if args.task == "regression":
            prediction = model.predict(X_valid)
            row.update({f"valid_{k}": v for k, v in regression_metrics(y_valid, prediction).items()})
        else:
            from sklearn.metrics import accuracy_score, roc_auc_score
            probability = classifier_probabilities(model, X_valid)
            row["valid_roc_auc"] = float(roc_auc_score(y_valid, probability))
            row["valid_accuracy_at_0_5"] = float(accuracy_score(y_valid, (probability >= 0.5).astype(int)))

        slug = re.sub(r"[^a-z0-9]+", "_", f"{args.task}_{name}".lower()).strip("_")
        holdout_path = MODEL_DIR / f"holdout_{slug}.joblib"
        joblib.dump(model, holdout_path, compress=3)

        final_model = clone(model)
        final_model.fit(X, y_full)
        final_path = MODEL_DIR / f"final_{slug}.joblib"
        joblib.dump(final_model, final_path, compress=3)

        results[name] = {
            "row": row,
            "holdout_model_path": str(holdout_path),
            "final_model_path": str(final_path),
        }
        del model, final_model
        print(f"[{args.task}] completed: {name}", flush=True)

    result_path = MODEL_DIR / f"worker_{args.task}_family.json"
    result_path.write_text(json.dumps({"task": args.task, "results": results}, indent=2), encoding="utf-8")
    print(f"Family worker complete: {args.task} ({len(results)} models)")


if __name__ == "__main__":
    main()
