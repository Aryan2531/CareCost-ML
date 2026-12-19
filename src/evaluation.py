import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score,
)

from .config import OUTPUT_DIR


def choose_threshold(y_true, probabilities, recall_floor=0.75):
    """Choose the highest-precision threshold satisfying the recall floor; else max F1."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    valid = np.where(recall[:-1] >= recall_floor)[0]
    if len(valid):
        best = valid[np.argmax(precision[valid])]
        return float(thresholds[best])
    f1 = (2 * precision[:-1] * recall[:-1]) / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def classifier_probabilities(model, X):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X))
        return 1.0 / (1.0 + np.exp(-raw))
    return np.asarray(model.predict(X), dtype=float)


def regression_metrics(y_true, prediction):
    return {
        "r2": float(r2_score(y_true, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "mae": float(mean_absolute_error(y_true, prediction)),
    }


def classification_metrics(y_true, probabilities, threshold):
    prediction = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y_true, prediction).tolist(),
        "classification_report": classification_report(y_true, prediction, zero_division=0, output_dict=True),
    }


def leaderboard_score(r2_value, auc_value):
    claim_component = float(np.clip(r2_value, 0.0, 1.0))
    gini = max(0.0, 2.0 * float(auc_value) - 1.0)
    gini = float(np.clip(gini, 0.0, 1.0))
    return 50.0 * claim_component + 50.0 * gini


def save_regression_plots(y_true, prediction, output_dir, target_name):
    output_dir.mkdir(parents=True, exist_ok=True)
    residuals = np.asarray(y_true) - np.asarray(prediction)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(prediction, residuals, alpha=0.65)
    ax.axhline(0, linestyle="--")
    ax.set(title=f"Residual analysis - {target_name}", xlabel="Predicted claim (₹ thousand)", ylabel="Actual - predicted")
    fig.tight_layout(); fig.savefig(output_dir / "residual_plot.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, prediction, alpha=0.65)
    low = float(min(np.min(y_true), np.min(prediction)))
    high = float(max(np.max(y_true), np.max(prediction)))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set(title="Actual vs predicted annual claim", xlabel="Actual (₹ thousand)", ylabel="Predicted (₹ thousand)")
    fig.tight_layout(); fig.savefig(output_dir / "actual_vs_predicted.png", dpi=160); plt.close(fig)


def save_classification_plots(y_true, probabilities, threshold, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction = (probabilities >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, probabilities, ax=ax)
    ax.set_title("Hospitalisation ROC curve")
    fig.tight_layout(); fig.savefig(output_dir / "roc_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, probabilities, ax=ax)
    ax.set_title("Hospitalisation precision-recall curve")
    fig.tight_layout(); fig.savefig(output_dir / "precision_recall_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, prediction, ax=ax, values_format="d")
    ax.set_title(f"Confusion matrix (threshold={threshold:.3f})")
    fig.tight_layout(); fig.savefig(output_dir / "confusion_matrix.png", dpi=160); plt.close(fig)


def save_permutation_importance(model, X, y, scoring, output_path, top_n=15):
    try:
        result = permutation_importance(
            model, X, y, scoring=scoring, n_repeats=5,
            random_state=42, n_jobs=1,
        )
        importances = np.asarray(result.importances_mean)
        table = sorted(zip(X.columns, importances), key=lambda x: x[1], reverse=True)[:top_n]
        table = list(reversed(table))
        fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(table))))
        ax.barh([x[0] for x in table], [x[1] for x in table])
        ax.set(title="Permutation feature importance", xlabel=f"Mean decrease in {scoring}")
        fig.tight_layout(); fig.savefig(output_path, dpi=160); plt.close(fig)
        return {str(k): float(v) for k, v in sorted(zip(X.columns, importances), key=lambda x: x[1], reverse=True)}
    except Exception as exc:
        return {"warning": f"Permutation importance could not be calculated: {exc}"}
