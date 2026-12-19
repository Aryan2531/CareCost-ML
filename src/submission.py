import json

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, OUTPUT_DIR, TEST_PATH, SAMPLE_SUBMISSION_PATH, REGRESSION_TARGET, CLASSIFICATION_TARGET
from .data import align_features
from .evaluation import classifier_probabilities


def create_submission():
    if not TEST_PATH.exists() or not SAMPLE_SUBMISSION_PATH.exists():
        raise FileNotFoundError("Place test.csv and sample_submission.csv in data/ before creating predictions.")
    reg_path = MODEL_DIR / "claim_model.joblib"
    cls_path = MODEL_DIR / "hospital_model.joblib"
    meta_path = MODEL_DIR / "model_metadata.json"
    for path in (reg_path, cls_path, meta_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing trained model artifact: {path}. Run `python run.py train` first.")

    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    X_test = align_features(test, metadata["feature_columns"])

    reg_model = joblib.load(reg_path)
    cls_model = joblib.load(cls_path)
    claim_prediction = np.clip(reg_model.predict(X_test), a_min=0, a_max=None)
    # Keep probabilities in the submission: the leaderboard uses ROC-AUC/Gini ranking.
    hospital_probability = np.clip(classifier_probabilities(cls_model, X_test), 0.0, 1.0)
    hospital_label = (hospital_probability >= float(metadata["hospitalised_threshold"])).astype(int)

    submission = sample.copy()
    submission["id"] = test["id"].to_numpy() if "id" in test and "id" in sample else sample.get("id")
    submission[REGRESSION_TARGET] = claim_prediction
    submission[CLASSIFICATION_TARGET] = hospital_probability

    out_dir = OUTPUT_DIR / "submission"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "submission.csv"
    submission.to_csv(output_path, index=False)
    pd.DataFrame({
        "id": test["id"] if "id" in test else np.arange(len(test)),
        "annual_claim_k_prediction": claim_prediction,
        "hospitalised_probability": hospital_probability,
        "hospitalised_label_at_validation_threshold": hospital_label,
    }).to_csv(out_dir / "prediction_diagnostics.csv", index=False)

    if len(submission) != len(test) or submission.isna().any().any():
        raise ValueError("Submission validation failed: row count mismatch or missing output values.")
    if not submission[CLASSIFICATION_TARGET].between(0, 1).all():
        raise ValueError("hospitalised probabilities must be within [0, 1].")
    print(f"Submission created: {output_path} ({len(submission)} rows; hospitalised is probability)")
    return output_path
