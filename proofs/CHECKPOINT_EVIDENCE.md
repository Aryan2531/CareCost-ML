# CareCost checkpoint evidence

| Requirement | Evidence produced |
|---|---|
| EDA: skew, gaps, outliers, class balance, five insights | `outputs/eda/` |
| Leakage-safe feature/pipeline | `src/features.py`, `src/pipeline.py` |
| Regression family | `outputs/regression_model_comparison.csv`, `outputs/regression_coefficients.csv` |
| Tree, bagging, random forest | `outputs/trees/`, `outputs/oob_scores.csv` |
| AdaBoost and XGBoost | both model comparison CSV files |
| ANN for both targets, early stopping and epoch-wise learning curves | `outputs/ann/` (PNG plots, CSV epoch logs and JSON training evidence) |
| CV mean ± std and holdout metrics | both model comparison CSV files |
| Confusion matrix, ROC, PR, residual plot, model card | `outputs/evaluation/`, `outputs/model_card.md` |
| Submission file | `outputs/submission/submission.csv` |
| Small app | `app.py` |

**Important:** the submission's `hospitalised` field contains probabilities for ROC-AUC/Gini scoring. The app separately applies the recall-aware threshold for a yes/no display.

Checkpoint 2 (beat baseline) and checkpoint 3 (target 57.8) must be confirmed by uploading the CSV to the event leaderboard; a local score cannot mark those automatically.
