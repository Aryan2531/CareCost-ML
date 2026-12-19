# CareCost Model Card

## Intended purpose
CareCost is a competition-oriented, dual-target ML prototype. It estimates annual claims (`annual_claim_k`, in ₹ thousand) and predicts the probability of hospitalisation (`hospitalised`). It is not a clinical decision system or an approved insurance-pricing model.

## Competition result — public leaderboard
The final submitted CSV achieved **65.00 / 100** on the public leaderboard, exceeding the case-study target of **57.8**. The leaderboard screenshot reported:

| Metric | Public leaderboard result |
|---|---:|
| Combined score | **65.00** |
| Regression R² | **0.822** |
| Regression RMSE | **27.711** |
| Regression MAE | **16.648** |
| Classification ROC-AUC | **0.739** |
| Classification F1 at 0.5 | **0.328** |
| Classification accuracy at 0.5 | **0.726** |

The score is calculated as `50 × R² + 50 × Gini`, where `Gini = 2 × ROC-AUC − 1`. The displayed metrics are rounded by the leaderboard.

## Optimization history
| Version | Score |
|---|---:|
| Initial baseline | 58.44 |
| Optimization V2 | 59.06 |
| Optimization V3 | 59.10 |
| Final public submission | **65.00** |

Earlier values are local experiment/validation results and are not directly comparable to the public leaderboard score unless evaluated on the same split.

## Saved interactive-demo artifacts
The model metadata bundled with this project identifies the currently saved demo artifacts as:
- Regression: **Ridge (log target)**
- Classification: **Logistic Regression**

These are the artifacts loaded by `app.py` (`models/claim_model.joblib` and `models/hospital_model.joblib`). The public leaderboard screenshot confirms the final submission metrics but does not identify the exact model files/configuration that generated that submission. Therefore, the 65.00 score is attributed to the final submitted CSV, not automatically to the interactive-demo artifacts. Update `models/model_metadata.json` and replace the two canonical model files only if the exact final training artifacts are available.

## Data and pipeline
The supplied dataset contains 4,000 labelled training rows and 1,500 test rows, with 15 member input features; `id` is excluded from model features. Missing BMI values are imputed using training data. Categorical gaps are imputed using the most frequent training value. Numeric scaling, one-hot encoding and feature engineering are contained within scikit-learn Pipelines/ColumnTransformer so preprocessing is fitted within training folds. Engineered features include age/BMI bands, smoker × obese, log prior claims, exercise bands and a multiple-chronic-condition indicator.

## Evaluation and selection
The training workflow compares regression and classification model families using five-fold cross-validation and a deterministic stratified holdout. Regression metrics include R², RMSE and MAE. Classification metrics include ROC-AUC, accuracy, precision, recall and F1. The competition submission must contain hospitalisation probabilities rather than thresholded labels because the leaderboard uses ROC-AUC/Gini.

## Submission artifact
The final public submission is stored at `outputs/submission/final_submission_65.csv` and contains 1,500 test rows with `id`, `annual_claim_k` and `hospitalised` probability columns.

## Limitations and responsible use
- Public leaderboard performance does not establish generalisation to real-world populations or the hidden leaderboard.
- The supplied case-study dataset is limited in size and may not represent future members or populations.
- Demographic, geographic, occupation, income, smoking and health-related attributes may encode sensitive or inequitable effects.
- The smoking scenario in the app is a model counterfactual, not a causal estimate or guaranteed outcome.
- Do not use this prototype to deny coverage, set real premiums, diagnose conditions or make clinical decisions.
- Before any real-world use, assess calibration, subgroup error rates, drift, data provenance, privacy and applicable legal requirements.
