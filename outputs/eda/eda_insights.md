# EDA findings

1. Annual claims have skewness 6.178; inspect both raw and log1p target distributions because a small number of high-claim members can dominate squared error.
2. Hospitalisation prevalence is 12.0%; the positive class is the minority, so ROC-AUC, recall, class weighting and threshold selection matter more than accuracy alone.
3. BMI is missing in 175 training rows (4.4%); retain rows and median-impute inside the fold-specific pipeline.
4. No exact duplicate full rows were found; keep all labelled members for training.
5. The IQR scan flags the most potential outliers in income_lakh (147 rows); cap/remove none automatically because high claims and health values may be genuine case-study signal.
6. A smoker × obese (BMI ≥ 30) interaction is included as a candidate feature; validate whether it adds signal rather than assuming a causal effect.
7. The `id` column is an identifier, not a member attribute; it is excluded from predictors to reduce ordering/identifier leakage risk.
