# CareCost — Dual-Target Health Insurance ML Case Study

CareCost trains two supervised-learning models from the supplied case-study data:

1. **Regression:** `annual_claim_k` — annual claim amount, measured in ₹ thousand.
2. **Binary classification:** `hospitalised` — probability of hospitalisation during the year.

The repository covers the seven-stage model ladder and the hackathon's evaluation requirements: EDA, leakage-safe preprocessing, regression, decision trees, bagging, random forests, AdaBoost, XGBoost, ANN/MLP, five-fold CV, model comparison, residual analysis, ROC/PR/confusion matrix, feature importance, model card, submission CSV and an interactive Streamlit demo.

## 1. Project structure

```text
carecost_project/
├── app.py                         # Streamlit prediction app
├── run.py                         # CLI entry points
├── run_all.ps1 / run_all.bat      # Windows full-run scripts
├── run_all.sh                     # Linux/macOS full-run script
├── requirements.txt
├── README.md
├── data/
│   ├── train.csv                  # 4,000 labelled members
│   ├── test.csv                   # 1,500 unlabelled members
│   └── sample_submission.csv
├── scripts/
│   └── task_worker.py             # Isolated, per-target 5-fold model ladder
├── src/
│   ├── config.py
│   ├── data.py
│   ├── eda.py
│   ├── features.py
│   ├── pipeline.py
│   ├── models.py
│   ├── evaluation.py
│   ├── training.py
│   └── submission.py
├── models/                        # Saved fitted models + metadata
├── outputs/                       # EDA, CV tables, charts, evaluation, submission
└── proofs/                        # Stage/checkpoint evidence manifest
```

## 2. Run from scratch (Windows PowerShell / VS Code)

Open the `carecost_project` folder in VS Code. Open a PowerShell terminal in that folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
.\run_all.ps1
```

`run_all.ps1` runs EDA, the full regression ladder, the full classification ladder, then evaluation and submission generation. Each target family runs in a separate Python process for reproducible native-library execution. It uses **5-fold CV** by default.

On Linux/macOS, use `bash run_all.sh` instead of the PowerShell script.

If PowerShell blocks activation, run this once in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Fast installation / smoke test

Use this only to check that data and packages are wired correctly. It trains linear/logistic baselines only and does **not** satisfy the complete model-ladder requirement:

```powershell
python run.py eda
python scripts/task_worker.py --task regression --folds 3 --baseline-only
python scripts/task_worker.py --task classification --folds 3 --baseline-only
python run.py train-internal --folds 3 --baseline-only
```

This is only a wiring check. Run `.\run_all.ps1` with the default five folds before final submission.

## 3. Outputs to check

After a successful full run:

| Output | What it proves |
|---|---|
| `outputs/eda/eda_insights.md` | Written EDA findings (skew, imbalance, missingness, outliers, engineered interaction) |
| `outputs/eda/plots/` | Target distributions, log target, class balance, missingness, outliers, correlations, smoker comparison |
| `outputs/regression_model_comparison.csv` | Regression family: CV mean ± std for R², RMSE, MAE; holdout results |
| `outputs/classification_model_comparison.csv` | Logistic/tree/ensembles/ANN; CV mean ± std for ROC-AUC, accuracy, precision, recall, F1 |
| `outputs/regression_coefficients.csv` | Linear, Ridge, Lasso and Elastic Net coefficients |
| `outputs/trees/` | Top levels of the fitted regression and classification decision trees |
| `outputs/oob_scores.csv` | Out-of-bag scores for Bagging and Random Forest |
| `outputs/estimator_feature_importance/` | Random Forest and XGBoost feature importances |
| `outputs/evaluation/` | Residual and actual-vs-predicted plots, ROC/PR curves, confusion matrix, permutation importance and score summary |
| `outputs/model_card.md` | Selected models, validation results, data notes and limitations |
| `models/` | Final models trained on all labelled rows and feature/threshold metadata |
| `outputs/submission/submission.csv` | 1,500 row submission in the supplied three-column format |
| `outputs/submission/prediction_diagnostics.csv` | Probabilities plus thresholded labels for inspection |
| `proofs/CHECKPOINT_EVIDENCE.md` | Evidence checklist to use when submitting stage proofs |

## 4. Start the demo app

Run this after training has finished:

```powershell
streamlit run app.py
```

The app accepts one member profile and displays both predictions. It also implements the +5 premium stretch goal: an illustrative premium = predicted annual claim × (1 + selected markup), and recomputes the premium in the smoker/non-smoker scenario. For the demo story from the brief, use age 52, smoker = yes, BMI = 33 and chronic conditions = 2. The smoking scenario changes only that input field; it is a model counterfactual, not a causal claim. The margin is demonstrative, not an approved insurance rate.

## 5. Leaderboard upload

Upload this exact file:

```text
outputs/submission/submission.csv
```

It contains `id`, `annual_claim_k`, and `hospitalised`. The `hospitalised` column is a **probability between 0 and 1**, not a 0/1 label, because the competition metric uses ROC-AUC/Gini ranking. The app uses a separately selected threshold to display a yes/no risk flag.

The completed local run selected Ridge (log target) + Logistic Regression. On the same 20% holdout, the model scores **58.44/100** versus **53.34/100** for the plain Linear + Logistic baseline (+5.11 points). The local score is an 80/20 held-out estimate, not the event leaderboard score. Only the event's public/hidden leaderboard can confirm checkpoints 2 and 3.

## 6. Exact case-study choices

- Excludes `id` from predictors.
- Retains rows with missing BMI and imputes within each CV fold.
- Numeric features: median imputation (with missingness indicators) + standardisation.
- Categorical features: most-frequent imputation + one-hot encoding.
- Engineered features: age bands, BMI bands, smoker × obese, log prior claims, exercise bands and multiple-chronic-condition flag.
- Class imbalance: class weighting / XGBoost `scale_pos_weight` and a validation threshold chosen for at least 75% recall when possible.
- Model selection: highest mean 5-fold CV R² for regression and highest mean 5-fold CV ROC-AUC for classification.
- Score displayed in the brief: `50 × max(0, R²) + 50 × max(0, 2 × ROC-AUC − 1)`, with each component capped at 1.
- The selected validation threshold is approximately 0.412; it achieves 76.0% recall on the holdout, with precision 22.1%. This is a recall-forward operating point, not a clinical risk cutoff.

## 7. Important note

This is a case-study prototype using a small supplied dataset. Predictions are not suitable for real insurance pricing, coverage eligibility, medical triage or care decisions. Review subgroup performance, calibration, drift, data rights and applicable regulation before any real deployment.
