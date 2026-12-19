import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    TRAIN_PATH, TEST_PATH, SAMPLE_SUBMISSION_PATH,
    REGRESSION_TARGET, CLASSIFICATION_TARGET,
)

ID_PATTERN = re.compile(r"(^id$|_id$|^id_|uuid|^index$|^unnamed)", re.IGNORECASE)


def load_datasets():
    missing = [str(p) for p in (TRAIN_PATH, TEST_PATH, SAMPLE_SUBMISSION_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required case-study files are missing:\n  - " + "\n  - ".join(missing)
            + "\nCopy train.csv, test.csv and sample_submission.csv into the data/ folder."
        )
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    required = {REGRESSION_TARGET, CLASSIFICATION_TARGET}
    absent = required.difference(train.columns)
    if absent:
        raise ValueError(f"train.csv is missing required target column(s): {sorted(absent)}")
    if len(test) != len(sample):
        raise ValueError(
            f"test.csv has {len(test)} rows but sample_submission.csv has {len(sample)} rows."
        )
    return train, test, sample


def feature_columns(train: pd.DataFrame):
    excluded = {REGRESSION_TARGET, CLASSIFICATION_TARGET}
    return [
        c for c in train.columns
        if c not in excluded and not ID_PATTERN.search(str(c).strip())
    ]


def align_features(frame: pd.DataFrame, columns):
    # Missing test columns are created as nulls and then imputed inside the pipeline.
    return frame.reindex(columns=list(columns)).copy()


def normalise_binary_target(series: pd.Series):
    """Map common yes/no encodings to 1/0; preserve already numeric 0/1."""
    y = series.copy()
    non_null = y.dropna()
    if non_null.empty:
        raise ValueError(f"Target {series.name!r} contains no labelled rows.")
    if pd.api.types.is_numeric_dtype(non_null):
        unique = set(pd.to_numeric(non_null, errors="coerce").dropna().unique().tolist())
        if unique.issubset({0, 1, 0.0, 1.0}):
            return pd.to_numeric(y, errors="coerce").astype("Int64").astype(float)

    text = y.astype("string").str.strip().str.lower()
    mapping = {
        "yes": 1, "y": 1, "true": 1, "1": 1, "hospitalised": 1,
        "hospitalized": 1, "no": 0, "n": 0, "false": 0, "0": 0,
        "not hospitalised": 0, "not hospitalized": 0,
    }
    mapped = text.map(mapping)
    if mapped.notna().sum() == y.notna().sum():
        return mapped.astype(float)

    # Fallback for unexpected labels: the lexicographically last class is positive.
    values = sorted(non_null.astype(str).unique().tolist())
    if len(values) != 2:
        raise ValueError(
            f"{series.name} must be binary. Found {len(values)} classes: {values}"
        )
    fallback = {values[0]: 0, values[1]: 1}
    return y.astype(str).map(fallback).astype(float)


def clean_targets(train: pd.DataFrame):
    train = train.copy()
    train[REGRESSION_TARGET] = pd.to_numeric(train[REGRESSION_TARGET], errors="coerce")
    train[CLASSIFICATION_TARGET] = normalise_binary_target(train[CLASSIFICATION_TARGET])
    train = train.dropna(subset=[REGRESSION_TARGET, CLASSIFICATION_TARGET]).reset_index(drop=True)
    if train[CLASSIFICATION_TARGET].nunique() != 2:
        raise ValueError("hospitalised must contain both classes 0 and 1 after cleaning.")
    return train
