import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import plot_tree

from .config import (
    MODEL_DIR, OUTPUT_DIR, PROOF_DIR, RANDOM_STATE, DEFAULT_CV_FOLDS,
    REGRESSION_TARGET, CLASSIFICATION_TARGET,
)
from .data import clean_targets, feature_columns, load_datasets
from .evaluation import (
    choose_threshold, classifier_probabilities, classification_metrics,
    leaderboard_score, regression_metrics, save_classification_plots,
    save_permutation_importance, save_regression_plots,
)
from .models import regression_models, classification_models
from .submission import create_submission


def _cv_regression(model, X, y, folds):
    cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model, X, y, cv=cv,
        scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
        return_train_score=False, n_jobs=1, error_score="raise",
    )
    return {
        "cv_r2_mean": float(np.mean(scores["test_r2"])),
        "cv_r2_std": float(np.std(scores["test_r2"])),
        "cv_rmse_mean": float(-np.mean(scores["test_rmse"])),
        "cv_rmse_std": float(np.std(-scores["test_rmse"])),
        "cv_mae_mean": float(-np.mean(scores["test_mae"])),
        "cv_mae_std": float(np.std(-scores["test_mae"])),
    }


def _cv_classification(model, X, y, folds):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model, X, y, cv=cv,
        scoring={
            "roc_auc": "roc_auc", "accuracy": "accuracy",
            "precision": "precision", "recall": "recall", "f1": "f1",
        },
        return_train_score=False, n_jobs=1, error_score="raise",
    )
    return {
        f"cv_{metric}_{stat}": float(np.mean(scores[f"test_{metric}"])) if stat == "mean"
        else float(np.std(scores[f"test_{metric}"]))
        for metric in ("roc_auc", "accuracy", "precision", "recall", "f1")
        for stat in ("mean", "std")
    }


def _oob_score(model):
    estimator = model.named_steps.get("model")
    return getattr(estimator, "oob_score_", None)


def _run_model_family(models, X_train, y_train, X_valid, y_valid, folds, task_name):
    rows, fitted = [], {}
    for name, model in models.items():
        print(f"  [{task_name}] {name} | {folds}-fold CV", flush=True)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                cv_metrics = _cv_regression(model, X_train, y_train, folds) if task_name == "regression" else _cv_classification(model, X_train, y_train, folds)
            model.fit(X_train, y_train)
            row = {"model": name, "status": "ok", **cv_metrics}
            oob = _oob_score(model)
            if oob is not None:
                row["oob_score"] = float(oob)
            if task_name == "regression":
                pred = model.predict(X_valid)
                row.update({f"valid_{k}": v for k, v in regression_metrics(y_valid, pred).items()})
            else:
                prob = classifier_probabilities(model, X_valid)
                from sklearn.metrics import accuracy_score, roc_auc_score
                row["valid_roc_auc"] = float(roc_auc_score(y_valid, prob))
                row["valid_accuracy_at_0_5"] = float(accuracy_score(y_valid, (prob >= 0.5).astype(int)))
            rows.append(row)
            fitted[name] = model
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
            rows.append({"model": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})

    results = pd.DataFrame(rows)
    successful = results[results["status"] == "ok"].copy()
    if successful.empty:
        raise RuntimeError(f"All {task_name} models failed. See console output.")
    score_column = "cv_r2_mean" if task_name == "regression" else "cv_roc_auc_mean"
    best_name = str(successful.sort_values(score_column, ascending=False).iloc[0]["model"])
    results.to_csv(OUTPUT_DIR / f"{task_name}_model_comparison.csv", index=False)
    print(f"  Best {task_name} by mean CV {score_column}: {best_name}", flush=True)
    # Keep only artifacts needed downstream; this avoids retaining every ensemble
    # in memory while the other target's model ladder is evaluated.
    keep = {best_name, "Decision Tree", "Random Forest", "XGBoost"}
    if task_name == "regression":
        keep.update({n for n in fitted if any(t in n.lower() for t in ("linear", "ridge", "lasso", "elastic"))})
    fitted = {name: estimator for name, estimator in fitted.items() if name in keep}
    return best_name, fitted[best_name], fitted, results


def _save_tree_plot(model, output_path, title):
    if model is None:
        return
    estimator = model.named_steps["model"]
    preprocessor = model.named_steps["preprocess"]
    feature_names = preprocessor.get_feature_names_out()
    fig, ax = plt.subplots(figsize=(24, 12))
    plot_tree(
        estimator, feature_names=feature_names, filled=True,
        rounded=True, max_depth=3, fontsize=7, ax=ax,
    )
    ax.set_title(title + " (top 3 levels shown)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _save_coefficients(fitted_models, output_path):
    rows = []
    for model_name, pipeline in fitted_models.items():
        if not any(token in model_name.lower() for token in ("linear", "ridge", "lasso", "elastic")):
            continue
        estimator = pipeline.named_steps["model"]
        if hasattr(estimator, "regressor_"):
            estimator = estimator.regressor_
        if not hasattr(estimator, "coef_"):
            continue
        coefficients = np.asarray(estimator.coef_).reshape(-1)
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        if "polynomial" in pipeline.named_steps:
            names = pipeline.named_steps["polynomial"].get_feature_names_out(names)
        for feature, coefficient in zip(names, coefficients):
            rows.append({"model": model_name, "feature": feature, "coefficient": float(coefficient), "abs_coefficient": abs(float(coefficient))})
    if rows:
        pd.DataFrame(rows).sort_values(["model", "abs_coefficient"], ascending=[True, False]).to_csv(output_path, index=False)


def _save_estimator_importance(model, output_path):
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return
    names = model.named_steps["preprocess"].get_feature_names_out()
    values = np.asarray(estimator.feature_importances_)
    table = pd.DataFrame({"feature": names, "importance": values}).sort_values("importance", ascending=False)
    table.to_csv(output_path, index=False)


def _write_proof_files(validation_summary, feature_count, reg_table, cls_table):
    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    reg_names = reg_table.loc[reg_table.status == "ok", "model"].tolist()
    cls_names = cls_table.loc[cls_table.status == "ok", "model"].tolist()
    proof = {
        "case_study": "CareCost",
        "dataset": {"train_rows": validation_summary["training_rows"], "test_rows": validation_summary["test_rows"], "feature_count": feature_count},
        "stage_1_eda": {"status": "done", "evidence": ["outputs/eda/eda_summary.json", "outputs/eda/eda_insights.md", "outputs/eda/plots/"]},
        "stage_2_pipeline": {"status": "done", "evidence": ["src/features.py", "src/pipeline.py"], "leakage_control": "Imputation, scaling, one-hot encoding and feature engineering are inside each sklearn Pipeline and refit per CV fold."},
        "stage_3_regression": {"status": "done", "models_run": reg_names, "evidence": ["outputs/regression_model_comparison.csv", "outputs/regression_coefficients.csv"]},
        "stage_4_trees_bagging": {"status": "done", "models_run": [x for x in reg_names + cls_names if x in ("Decision Tree", "Bagging", "Random Forest")], "evidence": ["outputs/trees/", "outputs/oob_scores.csv", "outputs/estimator_feature_importance/"]},
        "stage_5_boosting": {"status": "done", "models_run": [x for x in reg_names + cls_names if x in ("AdaBoost", "XGBoost")], "evidence": ["outputs/regression_model_comparison.csv", "outputs/classification_model_comparison.csv"]},
        "stage_6_ann": {"status": "done", "models_run": [x for x in reg_names + cls_names if x == "ANN - MLP"], "evidence": ["outputs/ann/regression_ann_learning_curve.png", "outputs/ann/classification_ann_learning_curve.png", "outputs/ann/regression_ann_learning_curve.csv", "outputs/ann/classification_ann_learning_curve.csv", "outputs/ann/*_ann_training_evidence.json", "outputs/regression_model_comparison.csv", "outputs/classification_model_comparison.csv"]},
        "stage_7_evaluation": {"status": "done", "evidence": ["outputs/evaluation/", "outputs/model_card.md", "outputs/feature_importance_*.json"]},
        "checkpoint_1_submission": {"status": "done", "evidence": ["outputs/submission/submission.csv"], "rows": validation_summary["test_rows"]},
        "checkpoint_2_beat_baseline": {
            "status": "verify_on_public_leaderboard",
            "local_score": validation_summary["leaderboard_score_0_100"],
            "local_baseline_score": validation_summary["baseline_local_score_0_100"],
            "local_improvement_points": validation_summary["improvement_vs_baseline_points"],
        },
        "checkpoint_3_target_score": {
            "status": "verify_on_public_leaderboard",
            "target": 57.8,
            "local_score": validation_summary["leaderboard_score_0_100"],
            "local_holdout_above_target": validation_summary["leaderboard_score_0_100"] >= 57.8,
        },
        "notes": ["Checkpoint 2 and 3 are only officially awarded by the hackathon's public leaderboard. Local holdout score is a diagnostic, not a substitute."],
    }
    (PROOF_DIR / "proof_manifest.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")

    check_lines = [
        "# CareCost checkpoint evidence",
        "",
        "| Requirement | Evidence produced |",
        "|---|---|",
        "| EDA: skew, gaps, outliers, class balance, five insights | `outputs/eda/` |",
        "| Leakage-safe feature/pipeline | `src/features.py`, `src/pipeline.py` |",
        "| Regression family | `outputs/regression_model_comparison.csv`, `outputs/regression_coefficients.csv` |",
        "| Tree, bagging, random forest | `outputs/trees/`, `outputs/oob_scores.csv` |",
        "| AdaBoost and XGBoost | both model comparison CSV files |",
        "| ANN for both targets, early stopping and epoch-wise learning curves | `outputs/ann/` (PNG plots, CSV epoch logs and JSON training evidence) |",
        "| CV mean ± std and holdout metrics | both model comparison CSV files |",
        "| Confusion matrix, ROC, PR, residual plot, model card | `outputs/evaluation/`, `outputs/model_card.md` |",
        "| Submission file | `outputs/submission/submission.csv` |",
        "| Small app | `app.py` |",
        "",
        "**Important:** the submission's `hospitalised` field contains probabilities for ROC-AUC/Gini scoring. The app separately applies the recall-aware threshold for a yes/no display.",
        "",
        "Checkpoint 2 (beat baseline) and checkpoint 3 (target 57.8) must be confirmed by uploading the CSV to the event leaderboard; a local score cannot mark those automatically.",
    ]
    (PROOF_DIR / "CHECKPOINT_EVIDENCE.md").write_text("\n".join(check_lines) + "\n", encoding="utf-8")


def run_training(cv_folds=DEFAULT_CV_FOLDS, baseline_only=False):
    import re
    import shutil

    train, test, _ = load_datasets()
    train = clean_targets(train)
    features = feature_columns(train)
    X = train[features].copy()
    y_reg = train[REGRESSION_TARGET].astype(float)
    y_cls = train[CLASSIFICATION_TARGET].astype(int)

    # Identical deterministic split is recreated inside each worker.
    X_train, X_valid, y_reg_train, y_reg_valid, y_cls_train, y_cls_valid = train_test_split(
        X, y_reg, y_cls, test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls,
    )
    effective_folds = min(int(cv_folds), int(y_cls_train.value_counts().min()))
    if effective_folds < 2:
        raise ValueError("Not enough positive/negative examples for cross-validation.")

    if baseline_only:
        reg_names = ["Linear Regression"]
        cls_names = ["Logistic Regression"]
    else:
        reg_names = [
            "Linear Regression", "Linear Regression (log target)", "Polynomial Ridge (degree 2)",
            "Ridge", "Ridge (log target)", "Lasso", "Elastic Net", "Decision Tree",
            "Bagging", "Random Forest", "AdaBoost", "ANN - MLP", "XGBoost",
        ]
        cls_names = ["Logistic Regression", "Decision Tree", "Bagging", "Random Forest", "AdaBoost", "ANN - MLP", "XGBoost"]

    def load_family(task, requested_names):
        result_path = MODEL_DIR / f"worker_{task}_family.json"
        if not result_path.exists():
            raise FileNotFoundError(
                f"Missing {result_path.name}. Run the complete pipeline with `python run.py all --folds 5`."
            )
        family = json.loads(result_path.read_text(encoding="utf-8"))["results"]
        rows, holdouts, final_paths = [], {}, {}
        for name in requested_names:
            if name not in family:
                raise ValueError(f"Worker output {result_path.name} does not include required model: {name}")
            result = family[name]
            rows.append(result["row"])
            holdouts[name] = joblib.load(result["holdout_model_path"])
            final_paths[name] = result["final_model_path"]
        return rows, holdouts, final_paths

    print("\nCARECOST MODEL EVALUATION")
    print(f"Rows: train={len(train):,}; test={len(test):,}; usable features={len(features)}")
    print(f"Hospitalised positive rate={y_cls.mean():.2%}; CV folds={effective_folds}")
    print("Loading isolated 5-fold worker results for every required model family...")

    reg_rows, reg_holdouts, reg_final_paths = load_family("regression", reg_names)
    cls_rows, cls_holdouts, cls_final_paths = load_family("classification", cls_names)
    print(f"  Regression models loaded: {len(reg_rows)}")
    print(f"  Classification models loaded: {len(cls_rows)}")

    reg_table = pd.DataFrame(reg_rows)
    cls_table = pd.DataFrame(cls_rows)
    reg_table.to_csv(OUTPUT_DIR / "regression_model_comparison.csv", index=False)
    cls_table.to_csv(OUTPUT_DIR / "classification_model_comparison.csv", index=False)

    reg_ok = reg_table[reg_table.status == "ok"].sort_values("cv_r2_mean", ascending=False)
    cls_ok = cls_table[cls_table.status == "ok"].sort_values("cv_roc_auc_mean", ascending=False)
    if reg_ok.empty or cls_ok.empty:
        raise RuntimeError("One or more model families did not produce usable metrics.")
    reg_name = str(reg_ok.iloc[0]["model"])
    cls_name = str(cls_ok.iloc[0]["model"])
    reg_holdout_model = reg_holdouts[reg_name]
    cls_holdout_model = cls_holdouts[cls_name]

    # Holdout estimates are separate from the five-fold CV ranking.
    reg_valid_prediction = reg_holdout_model.predict(X_valid)
    reg_valid_metrics = regression_metrics(y_reg_valid, reg_valid_prediction)
    cls_valid_probabilities = classifier_probabilities(cls_holdout_model, X_valid)
    threshold = choose_threshold(y_cls_valid, cls_valid_probabilities, recall_floor=0.75)
    cls_valid_metrics = classification_metrics(y_cls_valid, cls_valid_probabilities, threshold)
    score = leaderboard_score(reg_valid_metrics["r2"], cls_valid_metrics["roc_auc"])

    # Same holdout and same metric formula for the brief's plain Linear + Logistic baseline.
    from sklearn.metrics import roc_auc_score
    baseline_reg_prediction = reg_holdouts["Linear Regression"].predict(X_valid)
    baseline_reg_metrics = regression_metrics(y_reg_valid, baseline_reg_prediction)
    baseline_cls_probability = classifier_probabilities(cls_holdouts["Logistic Regression"], X_valid)
    baseline_auc = float(roc_auc_score(y_cls_valid, baseline_cls_probability))
    baseline_score = leaderboard_score(baseline_reg_metrics["r2"], baseline_auc)

    print("\nSTAGE 7: EVALUATION")
    eval_dir = OUTPUT_DIR / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    save_regression_plots(y_reg_valid, reg_valid_prediction, eval_dir / "regression", REGRESSION_TARGET)
    save_classification_plots(y_cls_valid, cls_valid_probabilities, threshold, eval_dir / "classification")
    reg_importance = save_permutation_importance(reg_holdout_model, X_valid, y_reg_valid, "r2", eval_dir / "regression" / "permutation_importance.png")
    cls_importance = save_permutation_importance(cls_holdout_model, X_valid, y_cls_valid, "roc_auc", eval_dir / "classification" / "permutation_importance.png")

    # Tree diagrams, coefficients, OOB scores and tree/boosting importances.
    tree_dir = OUTPUT_DIR / "trees"; tree_dir.mkdir(parents=True, exist_ok=True)
    _save_tree_plot(reg_holdouts.get("Decision Tree"), tree_dir / "decision_tree_regression.png", "Annual claim decision tree")
    _save_tree_plot(cls_holdouts.get("Decision Tree"), tree_dir / "decision_tree_classification.png", "Hospitalisation decision tree")
    importance_dir = OUTPUT_DIR / "estimator_feature_importance"; importance_dir.mkdir(parents=True, exist_ok=True)
    _save_estimator_importance(reg_holdouts.get("Random Forest"), importance_dir / "random_forest_regression.csv")
    _save_estimator_importance(cls_holdouts.get("Random Forest"), importance_dir / "random_forest_classification.csv")
    _save_estimator_importance(reg_holdouts.get("XGBoost"), importance_dir / "xgboost_regression.csv")
    _save_estimator_importance(cls_holdouts.get("XGBoost"), importance_dir / "xgboost_classification.csv")
    _save_coefficients(reg_holdouts, OUTPUT_DIR / "regression_coefficients.csv")

    oob_rows = []
    for task, table in (("regression", reg_table), ("classification", cls_table)):
        if "oob_score" in table.columns:
            for _, record in table.dropna(subset=["oob_score"]).iterrows():
                oob_rows.append({"task": task, "model": record["model"], "oob_score": float(record["oob_score"])})
    pd.DataFrame(oob_rows).to_csv(OUTPUT_DIR / "oob_scores.csv", index=False)

    validation_summary = {
        "regression_model": reg_name,
        "classification_model": cls_name,
        "annual_claim_k": reg_valid_metrics,
        "hospitalised": cls_valid_metrics,
        "leaderboard_score_0_100": score,
        "baseline_local_score_0_100": baseline_score,
        "improvement_vs_baseline_points": score - baseline_score,
        "baseline_holdout": {"annual_claim_k": baseline_reg_metrics, "hospitalised_roc_auc": baseline_auc},
        "leaderboard_formula": "50 * max(0, R2) + 50 * max(0, 2 * ROC_AUC - 1); each component capped at 1",
        "validation_rows": int(len(X_valid)),
        "cv_folds": int(effective_folds),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "note": "Local stratified holdout estimate only; public/hidden leaderboard scores can differ.",
    }
    (eval_dir / "validation_summary.json").write_text(json.dumps(validation_summary, indent=2), encoding="utf-8")

    # The workers already trained every candidate on all labelled rows. Promote the
    # CV winners to the canonical model names without refitting in this process.
    shutil.copy2(reg_final_paths[reg_name], MODEL_DIR / "claim_model.joblib")
    shutil.copy2(cls_final_paths[cls_name], MODEL_DIR / "hospital_model.joblib")
    metadata = {
        "feature_columns": features,
        "regression_target": REGRESSION_TARGET,
        "classification_target": CLASSIFICATION_TARGET,
        "regression_model": reg_name,
        "classification_model": cls_name,
        "hospitalised_threshold": threshold,
        "hospitalised_threshold_policy": "Highest precision threshold with validation recall >= 0.75; fallback to maximum F1.",
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "baseline_only": bool(baseline_only),
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    model_card = f"""# CareCost model card

## Intended purpose
Predict a member's annual claim amount (`annual_claim_k`, in ₹ thousand) and the probability of hospitalisation (`hospitalised`). The app is a hackathon demonstration, not a clinical decision system or an approved insurance-pricing model.

## Selected models
- Regression: **{reg_name}**
- Classification: **{cls_name}**

## Held-out validation (20% stratified split)
- Claim R²: **{reg_valid_metrics['r2']:.4f}**
- Claim RMSE: **{reg_valid_metrics['rmse']:.4f}** (₹ thousand)
- Claim MAE: **{reg_valid_metrics['mae']:.4f}** (₹ thousand)
- Hospitalisation ROC-AUC: **{cls_valid_metrics['roc_auc']:.4f}**
- Accuracy / precision / recall / F1: **{cls_valid_metrics['accuracy']:.4f} / {cls_valid_metrics['precision']:.4f} / {cls_valid_metrics['recall']:.4f} / {cls_valid_metrics['f1']:.4f}**
- Operating threshold: **{threshold:.4f}** (selected to retain at least 75% recall when possible)
- Combined local score: **{score:.2f} / 100**
- Plain Linear + Logistic baseline on the same holdout: **{baseline_score:.2f} / 100**
- Improvement over baseline: **{score - baseline_score:+.2f} points**

## Data and pipeline
The supplied data has 4,000 labelled training rows and 1,500 test rows. The model uses the 15 supplied member features and excludes `id`. Missing BMI is imputed with the training-fold median; categorical gaps use the training-fold mode. Numeric scaling, one-hot encoding and feature engineering are all fitted inside scikit-learn Pipelines, preventing validation-fold leakage. Features include age/BMI bands, smoker × obese, log prior claims, exercise bands and multiple-chronic-condition indicator.

## ANN training evidence
Both ANN pipelines use `early_stopping=True`, a 15% internal validation split, `n_iter_no_change=20`, and a maximum of 220 epochs. The training worker saves epoch-wise training-loss and internal-validation-score curves, CSV logs, and JSON metadata under `outputs/ann/`. The curves document training behaviour; they do not imply the ANN was selected as the final production model.

## Evaluation and selection
Models are ranked by mean 5-fold CV R² for regression and mean 5-fold CV ROC-AUC for classification. The 20% holdout is used for residual, ROC, precision-recall, confusion-matrix and permutation-importance diagnostics. OOB scores are reported for bagging and random forest. The competition submission writes hospitalisation probabilities, not thresholded labels, because the leaderboard uses ROC-AUC/Gini.

## Limitations and responsible use
- Local holdout metrics do not guarantee a public or hidden leaderboard result.
- Data appears to be a small case-study dataset; its patterns may not generalise to real members or future periods.
- Demographic, geographic, occupation, income, smoking and health-related fields can encode sensitive or inequitable effects. Do not use this prototype to deny coverage, set real premiums, or make care decisions.
- A smoking-quit scenario is a model counterfactual, not a causal estimate or guaranteed health/financial outcome.
- Before any real-world use, assess calibration, subgroup error rates, drift, data provenance and applicable legal requirements.
"""
    (OUTPUT_DIR / "model_card.md").write_text(model_card, encoding="utf-8")
    (OUTPUT_DIR / "feature_importance_regression.json").write_text(json.dumps(reg_importance, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "feature_importance_classification.json").write_text(json.dumps(cls_importance, indent=2), encoding="utf-8")

    print("\nCHECKPOINT 1: GENERATING TEST SUBMISSION")
    create_submission()
    _write_proof_files(validation_summary, len(features), reg_table, cls_table)

    print("\n=== CARECOST RESULT ===")
    print(f"Selected regression:      {reg_name}")
    print(f"Selected classification:  {cls_name}")
    print(f"Holdout R²: {reg_valid_metrics['r2']:.4f} | RMSE: {reg_valid_metrics['rmse']:.3f} | MAE: {reg_valid_metrics['mae']:.3f}")
    print(f"Holdout ROC-AUC: {cls_valid_metrics['roc_auc']:.4f} | Recall: {cls_valid_metrics['recall']:.3f} | Threshold: {threshold:.3f}")
    print(f"Local combined score: {score:.2f}/100 | baseline: {baseline_score:.2f} | improvement: {score - baseline_score:+.2f} | case-study target: 57.8")
    print("Submission + model card + proof files saved under outputs/ and proofs/.")
    return validation_summary
