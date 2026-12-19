# CareCost — AI-Powered Health Insurance Claim & Hospitalisation Risk Assessment

\<p align="center">   \*\*A Dual-Target Machine Learning Framework for Healthcare Cost Estimation and Hospitalisation Risk Assessment\*\* \</p>

\<p align="center">   ![Python]\([https://img.shields.io/badge/Python-3.10%2B-blue](https://img.shields.io/badge/Python-3.10%2B-blue))   ![Scikit-learn]\([https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange))   ![XGBoost]\([https://img.shields.io/badge/XGBoost-Implemented-red](https://img.shields.io/badge/XGBoost-Implemented-red))   ![Deep Learning]\([https://img.shields.io/badge/Deep%20Learning-ANN-purple](https://img.shields.io/badge/Deep%20Learning-ANN-purple))   ![Leaderboard]\([https://img.shields.io/badge/Public%20Leaderboard-65.0-success](https://img.shields.io/badge/Public%20Leaderboard-65.0-success)) \</p>

---

## 1. Project Overview

CareCost is a Machine Learning-based healthcare insurance analytics solution developed to address two important challenges faced by health insurance providers:

1. Estimating an individual's annual healthcare insurance claim amount.
2. Identifying individuals with a higher probability of hospitalisation.

Traditional insurance pricing often relies on manual assessments and predefined risk categories. CareCost explores how supervised Machine Learning can use demographic, medical, lifestyle and insurance-related attributes to generate more informed predictions.

The project implements two complementary prediction tasks within a unified framework.

### Core Objectives

- Predict annual healthcare claim amounts.
- Estimate individual hospitalisation probabilities.
- Compare multiple Machine Learning model families.
- Improve predictive performance through feature engineering and hyperparameter optimization.
- Maintain a reproducible and leakage-free ML pipeline.
- Develop an interactive application demonstrating both predictions.

---

## 2. Problem Statement

Health insurance providers face several challenges:

- Healthcare expenditure varies significantly between individuals.
- Medical history and lifestyle factors influence healthcare costs.
- Identifying individuals who may require hospitalisation is difficult.
- Manual assessment can be inconsistent and difficult to scale.

CareCost addresses these challenges through a dual-target predictive framework.

### Prediction Tasks

| Task                       | Target Variable  | Problem Type          |
| -------------------------- | ---------------- | --------------------- |
| Annual claim estimation    | `annual_claim_k` | Regression            |
| Hospitalisation assessment | `hospitalised`   | Binary Classification |

The regression target represents total annual claims in ₹ thousand.

The classification target represents whether an individual was hospitalised during the year.

---

## 3. Dataset Description

The project uses the supplied CareCost health insurance case-study dataset.

| Dataset           | Records | Description                        |
| ----------------- | ------: | ---------------------------------- |
| Training          |   4,000 | Features and both target variables |
| Testing           |   1,500 | Features only                      |
| Sample submission |   1,500 | Required submission format         |

### Input Features

The dataset contains 15 predictive attributes.

| Category          | Features                        |
| ----------------- | ------------------------------- |
| Demographics      | age, sex, children              |
| Health            | bmi, smoker, chronic_conditions |
| Lifestyle         | exercise_days_wk, alcohol       |
| Geographic        | region, city_tier               |
| Occupational      | occupation                      |
| Insurance         | policy_type, deductible_inr     |
| Financial/history | prior_claims, income_lakh       |

**Target variables:**

- `annual_claim_k`
- `hospitalised`

### Data Characteristics

- BMI contains missing observations.
- Annual claim amounts exhibit a strongly right-skewed distribution.
- Hospitalisation is an imbalanced classification target.
- The dataset includes outliers and variations in member characteristics.

Missing values and outliers are handled through appropriate preprocessing and evaluation rather than indiscriminate row removal.

---

## 4. Technical Architecture

CareCost follows a structured Machine Learning workflow.

```text
                 CARECOST DATASET
                        |
                 EXPLORATORY DATA
                    ANALYSIS
                        |
                 DATA PREPROCESSING
                        |
              -----------------------
              |                     |
          NUMERICAL             CATEGORICAL
          FEATURES               FEATURES
              |                     |
          Imputation             Imputation
          Scaling                Encoding
              |                     |
              -----------------------
                        |
                FEATURE ENGINEERING
                        |
                TRAIN / VALIDATION
                        |
                 FIVE-FOLD CV
                        |
              -----------------------
              |                     |
          REGRESSION           CLASSIFICATION
              |                     |
         Model Training        Model Training
              |                     |
         Model Comparison      Model Comparison
              |                     |
         Model Selection       Model Selection
              |                     |
              -----------------------
                        |
                   EVALUATION
                        |
                MODEL PERSISTENCE
                        |
                 STREAMLIT APP
                        |
               FINAL SUBMISSION
```

### Leakage-Free Preprocessing

A Scikit-learn Pipeline and ColumnTransformer are used to maintain consistent preprocessing.

**Numerical preprocessing:**

- Median imputation.
- Missing-value indicators.
- StandardScaler.

**Categorical preprocessing:**

- Most-frequent imputation.
- One-hot encoding.

Preprocessing transformations are fitted within training folds to prevent information leakage from validation data.

### Feature Engineering

Additional features explored include:

- Age groups.
- BMI categories.
- Smoker × obese interaction.
- Log-transformed prior claims.
- Exercise activity groups.
- Multiple chronic conditions indicator.

---

## 5. Machine Learning Models

The project explores seven stages of the Machine Learning model ladder.

### Stage 1 — Exploratory Data Analysis

- Missing-value analysis.
- Target distribution analysis.
- Skewness and outlier detection.
- Correlation analysis.
- Class imbalance analysis.
- Feature relationship exploration.

### Stage 2 — Features and Preprocessing

- Numerical and categorical preprocessing.
- Missing-value imputation.
- Feature scaling and encoding.
- Engineered features.
- Leakage-free Pipeline implementation.

### Stage 3 — Regression and Logistic Regression

Regression models:

- Linear Regression.
- Polynomial Regression.
- Ridge Regression.
- Lasso Regression.
- Elastic Net.

Additional experiments compare raw-target and log-transformed-target regression.

Log transformation is used to address the skewed distribution of annual claims.

Logistic Regression is implemented for the hospitalisation classification task.

### Stage 4 — Decision Trees and Bagging

- Decision Tree Regression.
- Decision Tree Classification.
- Bagging Regressor.
- Bagging Classifier.
- Random Forest Regression.
- Random Forest Classification.

### Stage 5 — Boosting Algorithms

- AdaBoost.
- XGBoost.

Hyperparameter optimization explores learning rate, tree depth, estimator count and regularisation.

### Stage 6 — Artificial Neural Networks

An Artificial Neural Network / Multilayer Perceptron is explored for both prediction tasks.

Training considerations include:

- Scaled input features.
- Early stopping.
- Learning curves.
- Comparison against traditional ML models.

### Stage 7 — Model Evaluation and Selection

All model families are compared using appropriate evaluation metrics and five-fold cross-validation.

---

## 6. Evaluation Metrics

### Regression Metrics

| Metric | Purpose                            |
| ------ | ---------------------------------- |
| R²     | Explained variance                 |
| RMSE   | Penalises larger prediction errors |
| MAE    | Average absolute prediction error  |

### Classification Metrics

| Metric    | Purpose                                |
| --------- | -------------------------------------- |
| Accuracy  | Overall classification correctness     |
| Precision | Correctness of positive predictions    |
| Recall    | Ability to identify positive cases     |
| F1-score  | Balance between precision and recall   |
| ROC-AUC   | Ability to distinguish between classes |

Additional evaluation includes:

- Confusion matrix.
- ROC curve.
- Precision-recall curve.
- Residual analysis.
- Actual versus predicted plots.
- Feature importance.
- Model comparison tables.

---

## 7. Final Competition Results

### Confirmed Public Leaderboard Performance

CareCost achieved a final public leaderboard score of:

# 65.00 / 100

The project exceeded the competition's target score of 57.8.

| Metric                     | Final Public Result |
| -------------------------- | ------------------: |
| Combined leaderboard score |           **65.00** |
| Regression R²              |           **0.822** |
| Regression RMSE            |          **27.711** |
| Regression MAE             |          **16.648** |
| Classification ROC-AUC     |           **0.739** |
| Classification F1-score    |           **0.328** |
| Classification Accuracy    |           **0.726** |

### Competition Scoring Formula

The leaderboard assigns equal importance to the regression and classification tasks.

[
Score = 50 \times R^2 + 50 \times Gini
]

Where:

[
Gini = 2 \times ROC\text{-}AUC - 1
]

Using the public leaderboard metrics:

[
Score = 50(0.822)+50(2(0.739)-1)
]

[
\boxed{Score = 65.0}
]

### Optimization History

| Version          |     Score | Description                         |
| ---------------- | --------: | ----------------------------------- |
| Initial baseline |     58.44 | Initial model implementation        |
| Optimization V2  |     59.06 | Hyperparameter optimization         |
| Optimization V3  |     59.10 | Classification probability blending |
| Final submission | **65.00** | Confirmed public leaderboard result |

The final score represents the public competition result. Earlier scores represent local validation experiments and should not be treated as directly equivalent evaluation sets.

---

## 8. Interactive Prediction Application

CareCost includes a Streamlit application that demonstrates both prediction tasks.

### Application Features

**1. Member Information Input**

Users can enter demographic, lifestyle, medical and insurance-related attributes.

**2. Annual Claim Prediction**

The regression model estimates the member's annual healthcare claim amount.

**3. Hospitalisation Risk Assessment**

The classification model provides a hospitalisation probability and a corresponding risk indication.

**4. Smoking Counterfactual Demonstration**

The application demonstrates how the model output changes when the smoking-status input is modified.

This is a model-based counterfactual scenario, not evidence of a causal effect.

**5. Illustrative Premium Calculation**

An additional demonstration calculates an indicative premium using predicted annual claims and a configurable margin.

The premium calculation is illustrative and is not an approved insurance pricing methodology.

---

## 9. Project Structure

```text
CareCost-ML/
│
├── app.py
├── run.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── scripts/
│   └── task_worker.py
│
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
│
├── models/
│   └── Saved model artifacts
│
├── outputs/
│   ├── eda/
│   ├── evaluation/
│   ├── trees/
│   ├── estimator_feature_importance/
│   ├── regression_model_comparison.csv
│   ├── classification_model_comparison.csv
│   ├── regression_coefficients.csv
│   ├── oob_scores.csv
│   ├── model_card.md
│   └── submission/
│       └── final_submission_65.csv
│
└── proofs/
    └── CHECKPOINT_EVIDENCE.md
```

---

## 10. Installation and Execution

### Requirements

- Python 3.10 or later.
- VS Code or another Python IDE.
- pip package manager.

### Step 1 — Clone Repository

```bash
git clone https://github.com/Aryan2531/CareCost-ML.git
cd CareCost-ML
```

### Step 2 — Create Virtual Environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Run the Complete Training Pipeline

Windows:

```powershell
.\run_all.ps1
```

Linux/macOS:

```bash
bash run_all.sh
```

The complete training workflow includes EDA, model training, five-fold cross-validation, model evaluation and submission generation.

### Step 5 — Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 11. Leaderboard Submission

The competition requires a CSV containing predictions for all 1,500 test records.

### Submission Format

| Column         | Description                           |
| -------------- | ------------------------------------- |
| id             | Test member identifier                |
| annual_claim_k | Predicted annual claim amount         |
| hospitalised   | Predicted hospitalisation probability |

The hospitalisation column contains probabilities between 0 and 1 rather than thresholded binary labels, allowing ROC-AUC-based ranking.

The final public leaderboard submission is preserved in:

```text
outputs/submission/final_submission_65.csv
```

---

## 12. Future Scope

Potential future improvements include:

1. Advanced ensemble learning and systematic hyperparameter optimization.
2. Explainable AI using SHAP and feature attribution.
3. Probability calibration and improved classification thresholds.
4. Subgroup fairness and bias evaluation.
5. Model drift monitoring.
6. Integration with real-world healthcare datasets.
7. Cloud deployment using APIs and scalable infrastructure.
8. Continuous model evaluation and retraining.

---

## 13. Limitations and Responsible Use

CareCost is an educational and competition-oriented Machine Learning prototype built using a limited supplied dataset.

Its outputs should not be used directly for:

- Real-world insurance premium determination.
- Coverage approval or denial.
- Clinical diagnosis.
- Medical triage.
- Automated healthcare decisions.

Before real-world deployment, the framework would require larger representative datasets, independent validation, subgroup fairness assessment, probability calibration, privacy controls and regulatory review.

---

## 14. Technologies Used

| Area               | Technology           |
| ------------------ | -------------------- |
| Programming        | Python               |
| Data processing    | Pandas, NumPy        |
| Data visualization | Matplotlib, Seaborn  |
| Machine Learning   | Scikit-learn         |
| Boosting           | XGBoost, AdaBoost    |
| Deep Learning      | MLP / ANN            |
| Model persistence  | Joblib               |
| Application        | Streamlit            |
| Development        | VS Code, Git, GitHub |

---

## 15. Project Team

**CareCost was developed collaboratively by a five-member team.**

| Team Member           | Position    |
| --------------------- | ----------- |
| **Aryan Yadav**       | Team Lead   |
| Ansh Pathak           | Team Member |
| Udit Singh            | Team Member |
| Vidhi Kishor Bopche   | Team Member |
| Vikas Prakash Gaikwad | Team Member |

### Team Responsibilities

Each member owned a specific technical area of the project and was responsible for implementation, validation and explaining their work during evaluation.

| Role                                    | Responsibility                                                                           |
| --------------------------------------- | ---------------------------------------------------------------------------------------- |
| Team Lead / Evaluation & Story          | Project coordination, evaluation strategy, overall model comparison and presentation     |
| Data Analyst – EDA & Features           | Exploratory data analysis, missing-value analysis, feature engineering and data insights |
| ML Engineer – Regression Family         | Linear, Polynomial, Ridge, Lasso, Elastic Net and Logistic Regression experiments        |
| ML Engineer – Trees, Bagging & Boosting | Decision Trees, Bagging, Random Forest, AdaBoost and XGBoost                             |
| Deep Learning Engineer – ANN            | Neural network development, training, tuning and model comparison                        |
| MLOps – Pipeline, App & Model Card      | Leakage-free pipelines, model integration, Streamlit application and model documentation |

The team collaboratively contributed to the development, experimentation, optimization and final competition submission.

### Competition Achievement

**Final Public Leaderboard Score: 65.00 / 100**

---

## 16. Conclusion

CareCost demonstrates how Machine Learning can combine healthcare expenditure estimation and hospitalisation risk assessment within a single predictive framework.

Through systematic data exploration, feature engineering, multiple model-family comparisons, cross-validation and model optimization, the project achieved a public competition score of 65.00.

The project provides a foundation for further research into explainable, scalable and responsible healthcare analytics.

---

\<p align="center">
&#x20; \*\*CareCost — Smarter Healthcare Decisions Through Predictive Intelligence.\*\*
\</p>
