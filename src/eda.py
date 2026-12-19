import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import OUTPUT_DIR, REGRESSION_TARGET, CLASSIFICATION_TARGET
from .data import clean_targets, feature_columns, load_datasets


def run_eda():
    train, test, _ = load_datasets()
    train = clean_targets(train)
    cols = feature_columns(train)
    out = OUTPUT_DIR / "eda"
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    numeric_cols = train[cols].select_dtypes(include=np.number).columns.tolist()
    missing = train[cols].isna().mean().sort_values(ascending=False)
    q1 = train[numeric_cols].quantile(0.25)
    q3 = train[numeric_cols].quantile(0.75)
    iqr = (q3 - q1).replace(0, np.nan)
    outlier_counts = {}
    for c in numeric_cols:
        mask = (train[c] < q1[c] - 1.5 * iqr[c]) | (train[c] > q3[c] + 1.5 * iqr[c])
        outlier_counts[c] = int(mask.sum())

    summary = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "feature_count": int(len(cols)),
        "features": cols,
        "excluded_identifier": [c for c in train.columns if c not in cols and c not in (REGRESSION_TARGET, CLASSIFICATION_TARGET)],
        "duplicate_train_rows": int(train.duplicated().sum()),
        "regression_target": REGRESSION_TARGET,
        "regression_target_skewness": float(train[REGRESSION_TARGET].skew()),
        "regression_target_missing": int(train[REGRESSION_TARGET].isna().sum()),
        "classification_target": CLASSIFICATION_TARGET,
        "hospitalised_rate": float(train[CLASSIFICATION_TARGET].mean()),
        "hospitalised_class_counts": {str(k): int(v) for k, v in train[CLASSIFICATION_TARGET].value_counts().sort_index().items()},
        "missing_by_column": {str(k): float(v) for k, v in missing.items()},
        "iqr_outlier_count_by_numeric_column": outlier_counts,
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    train[cols].describe(include="all").transpose().to_csv(out / "feature_summary.csv")
    pd.DataFrame({
        "missing_count": train[cols].isna().sum(),
        "missing_pct": train[cols].isna().mean() * 100,
    }).sort_values("missing_pct", ascending=False).to_csv(out / "missingness.csv")
    pd.DataFrame({"feature": list(outlier_counts), "iqr_outlier_count": list(outlier_counts.values())}).sort_values("iqr_outlier_count", ascending=False).to_csv(out / "outlier_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(train[REGRESSION_TARGET].dropna(), bins=45)
    ax.set(title="Annual claim distribution (right-tail check)", xlabel="annual_claim_k (₹ thousand)", ylabel="Members")
    fig.tight_layout(); fig.savefig(plots / "annual_claim_distribution.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(np.log1p(train[REGRESSION_TARGET].clip(lower=0)), bins=40)
    ax.set(title="Log-transformed annual claim distribution", xlabel="log1p(annual_claim_k)", ylabel="Members")
    fig.tight_layout(); fig.savefig(plots / "annual_claim_log_distribution.png", dpi=160); plt.close(fig)

    counts = train[CLASSIFICATION_TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Not hospitalised (0)", "Hospitalised (1)"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set(title="Hospitalisation class balance", ylabel="Members")
    fig.tight_layout(); fig.savefig(plots / "hospitalised_class_balance.png", dpi=160); plt.close(fig)

    miss = missing[missing > 0]
    if len(miss):
        fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(miss))))
        ax.barh(miss.index[::-1], (miss.values * 100)[::-1])
        ax.set(title="Missing values by feature", xlabel="Missing (%)")
        fig.tight_layout(); fig.savefig(plots / "missingness.png", dpi=160); plt.close(fig)

    outliers = pd.Series(outlier_counts).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(outliers))))
    ax.barh(outliers.index, outliers.values)
    ax.set(title="Potential numeric outliers (1.5 × IQR rule)", xlabel="Rows flagged")
    fig.tight_layout(); fig.savefig(plots / "outlier_counts.png", dpi=160); plt.close(fig)

    numeric = train[cols].select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        corr = numeric.corr(numeric_only=True)
        corr.to_csv(out / "numeric_correlations.csv")
        fig, ax = plt.subplots(figsize=(max(7, 0.65 * len(corr.columns)), max(6, 0.55 * len(corr.columns))))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=70, ha="right")
        ax.set_yticks(range(len(corr.index))); ax.set_yticklabels(corr.index)
        ax.set_title("Numeric feature correlation")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout(); fig.savefig(plots / "correlation_heatmap.png", dpi=160); plt.close(fig)

    # Target / risk-segment comparisons add an interpretable story for the case study.
    fig, ax = plt.subplots(figsize=(7, 4))
    train.boxplot(column=REGRESSION_TARGET, by="smoker", ax=ax)
    ax.set_title("Annual claims by smoking status")
    ax.set_xlabel("Smoker"); ax.set_ylabel("Annual claim (₹ thousand)")
    fig.suptitle(""); fig.tight_layout(); fig.savefig(plots / "claims_by_smoker.png", dpi=160); plt.close(fig)

    insights = []
    claim_skew = float(train[REGRESSION_TARGET].skew())
    insights.append(f"Annual claims have skewness {claim_skew:.3f}; inspect both raw and log1p target distributions because a small number of high-claim members can dominate squared error.")
    insights.append(f"Hospitalisation prevalence is {train[CLASSIFICATION_TARGET].mean():.1%}; the positive class is the minority, so ROC-AUC, recall, class weighting and threshold selection matter more than accuracy alone.")
    insights.append(f"BMI is missing in {int(train['bmi'].isna().sum())} training rows ({train['bmi'].isna().mean():.1%}); retain rows and median-impute inside the fold-specific pipeline.")
    if int(train.duplicated().sum()):
        insights.append(f"There are {int(train.duplicated().sum())} exact duplicate rows; inspect their member IDs before deduplicating because repeats may be valid records.")
    else:
        insights.append("No exact duplicate full rows were found; keep all labelled members for training.")
    top_outlier = max(outlier_counts, key=outlier_counts.get) if outlier_counts else "none"
    insights.append(f"The IQR scan flags the most potential outliers in {top_outlier} ({outlier_counts.get(top_outlier, 0)} rows); cap/remove none automatically because high claims and health values may be genuine case-study signal.")
    insights.append("A smoker × obese (BMI ≥ 30) interaction is included as a candidate feature; validate whether it adds signal rather than assuming a causal effect.")
    insights.append("The `id` column is an identifier, not a member attribute; it is excluded from predictors to reduce ordering/identifier leakage risk.")
    (out / "eda_insights.md").write_text("# EDA findings\n\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(insights, 1)) + "\n", encoding="utf-8")

    print(f"EDA completed -> {out}")
    print(f"Train={len(train):,}; test={len(test):,}; features={len(cols)}; hospitalised={train[CLASSIFICATION_TARGET].mean():.1%}; BMI missing={train['bmi'].isna().sum()}")
    return summary
