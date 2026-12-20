"""Create reproducible learning-curve evidence for sklearn MLP models."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_ann_learning_curves(model, task_name, output_root):
    """Save MLP loss/validation curves and a machine-readable epoch log.

    `model` is the fitted full sklearn Pipeline. The MLP estimator is its final
    `model` step. sklearn's early_stopping=True reserves an internal validation
    split and exposes validation_scores_ alongside loss_curve_.
    """
    estimator = model.named_steps.get("model")
    if estimator is None:
        raise ValueError("Expected an sklearn Pipeline with a 'model' step.")

    loss_curve = getattr(estimator, "loss_curve_", None)
    validation_scores = getattr(estimator, "validation_scores_", None)
    early_stopping = bool(getattr(estimator, "early_stopping", False))

    if not early_stopping:
        raise RuntimeError(
            "ANN early stopping is disabled. Set early_stopping=True in src/models.py."
        )
    if loss_curve is None or len(loss_curve) == 0:
        raise RuntimeError("The fitted ANN did not expose loss_curve_.")
    if validation_scores is None or len(validation_scores) == 0:
        raise RuntimeError(
            "The fitted ANN did not expose validation_scores_; check that early_stopping=True."
        )

    output_dir = Path(output_root) / "ann"
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(loss_curve) + 1)
    validation_epochs = np.arange(1, len(validation_scores) + 1)
    frame = pd.DataFrame({"epoch": epochs, "training_loss": loss_curve})
    frame["validation_score"] = np.nan
    frame.loc[:len(validation_scores) - 1, "validation_score"] = validation_scores
    csv_path = output_dir / f"{task_name}_ann_learning_curve.csv"
    frame.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(epochs, loss_curve, label="Training loss")
    axes[0].set_title("ANN training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(validation_epochs, validation_scores, label="Internal validation score")
    axes[1].set_title(
        "ANN validation score "
        + ("(R²)" if task_name == "regression" else "(accuracy)")
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.suptitle(f"CareCost ANN learning curves — {task_name.title()}")
    fig.tight_layout()
    plot_path = output_dir / f"{task_name}_ann_learning_curve.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    best_validation = getattr(estimator, "best_validation_score_", None)
    metadata = {
        "task": task_name,
        "estimator": type(estimator).__name__,
        "early_stopping": early_stopping,
        "validation_fraction": getattr(estimator, "validation_fraction", None),
        "n_iter_no_change": getattr(estimator, "n_iter_no_change", None),
        "max_iter": getattr(estimator, "max_iter", None),
        "epochs_completed": int(getattr(estimator, "n_iter_", len(loss_curve))),
        "best_validation_score": (
            float(best_validation) if best_validation is not None else None
        ),
        "final_training_loss": float(loss_curve[-1]),
        "learning_curve_csv": str(csv_path).replace("\\", "/"),
        "learning_curve_plot": str(plot_path).replace("\\", "/"),
        "interpretation": (
            "The MLP stopped when its internal validation score failed to improve "
            "for n_iter_no_change epochs, subject to max_iter."
        ),
    }
    json_path = output_dir / f"{task_name}_ann_training_evidence.json"
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
