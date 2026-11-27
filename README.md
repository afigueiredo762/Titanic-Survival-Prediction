# Titanic Survival Prediction

## 📌 Project Overview
This project builds a machine learning classification model to predict passenger survival on the Titanic. The goal was to demonstrate a rigorous, end-to-end data science workflow: from exploratory data analysis (EDA) and feature engineering to model tuning, evaluation, and deployment-ready pipeline creation.

**TL;DR:** Logistic Regression (F1 0.766, ROC-AUC 0.862) outperformed the Random Forest baseline (F1 0.755) after rigorous feature engineering and threshold tuning. Missing values were handled with conditional imputation; feature ablation was performed separately for each model. The production-ready pipeline is saved as a `.joblib` file.

## 📂 Data Source

The dataset used in this project is the **Titanic - Machine Learning from Disaster**, available on Kaggle.

- **Source:** [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic) *(insert the exact link here)*
- **File used:** `train.csv` (891 rows, 12 columns)
- **Target variable:** `Survived` (0 = Did not survive, 1 = Survived)
- **License:** The dataset is publicly available for educational and non-commercial purposes. Please refer to the Kaggle page for the full terms of use.

## 📊 Problem Definition
- **Business Context:** Survival prediction is a classic binary classification problem, useful for demonstrating feature engineering, handling missing data, and model evaluation under class imbalance.
- **Problem Type:** Supervised binary classification.
- **Target Variable:** `Survived` (0 = No, 1 = Yes). The positive class represents ~38.4% of the data.
- **Predictors:** 11 features (5 numeric, 6 categorical) including age, fare, sex, passenger class, title, and family size.
- **Success Metrics:** F1-Score and PR-AUC. Accuracy is not used because a dummy model predicting "did not survive" would achieve ~61.6% accuracy but be useless for the business.

## 🛠️ Methodology & Key Decisions

### Data Cleaning & Missing Values
- **`Cabin` (77% missing):** Dropped. Created `HasCabin` (binary flag) and `Deck` (first letter of cabin, with `'Unknown'` for missing). The `Deck` feature captures cabin location, which correlates with proximity to lifeboats.
- **`Age` (20% missing):** Conditional imputation by `Sex` + `Pclass`. A comparison of MICE, KNN, and conditional imputation showed marginal MAE differences (~0.6 years); conditional imputation was chosen for interpretability.
- **`Embarked` (2 missing):** Imputed by mode (`'S'`).

### Feature Engineering
- **`Title`:** Extracted from `Name` via regex (Mr, Mrs, Miss, Master, Rare). This captures the interaction between `Sex` and `Age` and is one of the most predictive features (lift 2.08 for `Mrs`).
- **`FamilySize`:** `SibSp + Parch + 1`. The effect on survival is non-linear (inverted U): families of 2–4 had higher survival than solo travelers or large families.
- **`IsFreeFare`:** 15 passengers with `Fare = 0` (all male, solo, 6.7% survival). A binary flag was created to isolate this high-risk group.
- **`LogFare`:** Used in the linear model to linearize the relationship between fare and survival.

### Feature Ablation
- Ablation studies were performed **separately for each model** (Random Forest and Logistic Regression).
- **`Deck`** improved the Linear model (F1 +0.007) but worsened the RF (overfitting on rare categories like `T` with n=1). This confirmed that feature importance is model-dependent.
- **`IsAlone`** was dropped from the Linear model due to multicollinearity with `FamilySize`.

## 🏆 Results (Test Set)

The champion model is a **Logistic Regression** (C tuned via `RandomizedSearchCV`).

| Metric | Random Forest | Logistic Regression |
| :--- | :--- | :--- |
| **F1-Score** | 0.7550 | **0.7660** |
| **PR-AUC** | **0.8252** | 0.8250 |
| **ROC-AUC** | 0.8480 | **0.8618** |
| Precision | 0.6951 | **0.7500** |
| Recall | **0.8261** | 0.7826 |
| Threshold | 0.43 | 0.50 |

**Why did the Linear model win?**
- The Titanic dataset has predominantly linear relationships in log-odds. Features like `Sex`, `Pclass`, and `Title` have additive effects.
- The Linear model has better calibration: its optimal threshold is 0.50 (the default), while the RF needed 0.43, indicating less calibrated probabilities.
- Interpretability: the linear coefficients allow direct explanation of feature impact (e.g., "being female increases log-odds by X").

## 🧠 Model Card

- **Model:** LogisticRegression (`class_weight='balanced'`, `max_iter=2000`).
- **Artifact:** `Models/titanic_linear_pipeline.joblib`
- **Preprocessing:** Included in the pipeline (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(drop='first')`).
- **Test Metrics:** F1 = 0.766 | PR-AUC = 0.825 | ROC-AUC = 0.862
- **Optimal Threshold:** 0.50 (chosen via out-of-fold predictions on the training set).
- **Limitations:**
  - Small dataset (891 rows); high variability across splits.
  - `Sex` and `Pclass` are sensitive attributes; a production system would require fairness evaluation.
  - The model is predictive, not causal.
- **Usage:**
  ```python
  import joblib
  import pandas as pd
  import numpy as np

  saved = joblib.load('Models/titanic_linear_pipeline.joblib')
  model, threshold = saved['model'], saved['threshold']

  new_passenger = pd.DataFrame([{
      'Age': 25, 'SibSp': 0, 'Parch': 0, 'LogFare': np.log1p(7.25),
      'FamilySize': 1, 'Sex': 'male', 'Pclass': 3, 'Embarked': 'S',
      'Title': 'Mr', 'HasCabin': 0, 'Deck': 'Unknown', 'IsFreeFare': 0,
  }])
  proba = model.predict_proba(new_passenger)[:, 1]
  pred = int(proba >= threshold)
  print(f"Probability of survival: {proba[0]:.2%} | Prediction: {'Survived' if pred else 'Did not survive'}")

# 📓 Notebooks & Reproducibility
Notebook	Description	Key Contents
01_eda.ipynb	Exploratory Data Analysis	Missing values (Cabin, Age, Embarked), bivariate lift analysis, feature engineering, ablation
02_modeling.ipynb	Modeling & Evaluation	Linear pipeline, RandomizedSearchCV, threshold tuning, model export

# How to Reproduce: 
```
git clone <repo-url>
cd <repo-name>
pip install -r requirements.txt
jupyter notebook
```

# 📁 Repository Structure

```
├── data/
│   └── train.csv
├── Models/
│   └── titanic_linear_pipeline.joblib
├── Notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_model_training.ipynb
├── requirements.txt
└── README.md
```

# 🚀 Quick Start

```
import joblib
import pandas as pd
import numpy as np

# Load the saved pipeline
saved = joblib.load('Models/titanic_linear_pipeline.joblib')
model, threshold = saved['model'], saved['threshold']

# Create a new passenger (example)
new_passenger = pd.DataFrame([{
    'Age': 25, 'SibSp': 0, 'Parch': 0, 'LogFare': np.log1p(7.25),
    'FamilySize': 1, 'Sex': 'male', 'Pclass': 3, 'Embarked': 'S',
    'Title': 'Mr', 'HasCabin': 0, 'Deck': 'Unknown', 'IsFreeFare': 0,
}])

# Predict
proba = model.predict_proba(new_passenger)[:, 1]
pred = int(proba >= threshold)
print(f"Probability of survival: {proba[0]:.2%} | Prediction: {'Survived' if pred else 'Did not survive'}")
```

# ⚠️ Limitations & Next Steps
- Small Dataset: 891 rows. High variability across splits, especially for the RF.

- Threshold Tuning: The optimal threshold (0.50) was chosen via out-of-fold cross_val_predict on the training set. In production, the threshold should be aligned with the business cost of false positives vs. false negatives.

- Calibration: The RF probabilities are less calibrated (optimal threshold 0.43 vs. 0.50). If the RF were chosen, CalibratedClassifierCV would be recommended.

- Next Steps: Explore Gradient Boosting (XGBoost/LightGBM) with proper regularization; implement SHAP for model explainability; deploy the pipeline via Streamlit for interactive predictions.