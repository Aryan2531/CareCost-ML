# CareCost model card

## Intended purpose
Predict a member's annual claim amount (`annual_claim_k`, in ₹ thousand) and the probability of hospitalisation (`hospitalised`). The app is a hackathon demonstration, not a clinical decision system or an approved insurance-pricing model.

## Selected models
- Regression: **Ridge (log target)**
- Classification: **Logistic Regression**

## Held-out validation (20% stratified split)
- Claim R²: **0.6803**
- Claim RMSE: **49.1662** (₹ thousand)
- Claim MAE: **21.0181** (₹ thousand)
- Hospitalisation ROC-AUC: **0.7443**
- Accuracy / precision / recall / F1: **0.6500 / 0.2212 / 0.7604 / 0.3427**
- Operating threshold: **0.4122** (selected to retain at least 75% recall when possible)
- Combined local score: **58.44 / 100**
- Plain Linear + Logistic baseline on the same holdout: **53.34 / 100**
- Improvement over baseline: **+5.11 points**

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
