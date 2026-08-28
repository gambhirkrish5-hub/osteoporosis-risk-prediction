# Osteoporosis Risk Prediction — Machine Learning Pipeline

Predicting osteoporosis risk in patients using classification models, to support earlier
clinical intervention and better allocation of diagnostic resources (e.g. DEXA scans).

## Overview

This project builds and compares four machine learning models on a patient-level dataset
to predict osteoporosis risk, then digs into *why* the models predict what they predict —
using feature importance and formal statistical tests (chi-square, Cramér's V, t-test)
across four clinically-relevant factor groups: age/hormones/nutrition, lifestyle,
medical history/medications, and family history/demographics.

## Tools & Libraries

- **Python** — pandas, NumPy
- **Modeling** — scikit-learn (Logistic Regression, Decision Tree, Random Forest, SVC)
- **Statistics** — SciPy (chi-square test, Cramér's V, independent t-test)
- **Visualization** — Matplotlib, Seaborn
- **Environment** — Jupyter Notebook

## What I Did

1. **Data cleaning** — handled missing values by encoding them as an explicit `"None"`
   category (rather than statistical imputation) since missingness represented the
   genuine absence of a condition/behavior, not a data gap.
2. **EDA** — examined target class balance, age distribution by outcome, and categorical
   risk factors against the target.
3. **Feature engineering** — label encoding for binary categoricals, one-hot encoding for
   multi-level nominal categoricals (e.g. Race/Ethnicity, Medical Conditions, Medications).
4. **Modeling** — trained and compared 4 classifiers (Logistic Regression, Decision Tree,
   Random Forest, SVC) with stratified train/test split, feature scaling, and 5-fold
   cross-validation.
5. **Evaluation** — compared models on Accuracy, Precision, Recall, F1-score, and ROC-AUC;
   visualized ROC curves, confusion matrices, and cross-validation stability.
6. **Feature importance & statistical testing** — used Random Forest importances and
   Logistic Regression coefficients, backed by chi-square/Cramér's V and t-tests, to
   assess which risk factors actually drive predictions.
7. **Model persistence** — saved the best model, scaler, and evaluation metrics as
   reusable artifacts.

## Key Results

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| **Decision Tree** (best) | 86.7% | 0.851 | 0.883 |
| Random Forest | close behind | — | 0.886 (highest) |
| Logistic Regression | lower | — | — |
| Support Vector Classifier | lower | — | — |

- **Age is the dominant predictor**, accounting for ~66% of the Random Forest's feature
  importance — consistent with established clinical knowledge that bone density declines
  with age.
- Most individual lifestyle and clinical-history factors (smoking, alcohol use, medical
  conditions, medications, family history) showed close to even splits against the
  outcome in this dataset — a data characteristic worth validating against real-world
  clinical data, since these are well-documented risk factors in the broader literature.
- All four models comfortably beat random chance (ROC-AUC 0.877–0.886), with tree-based
  models outperforming linear/kernel methods on this feature set.

## Notebook

See [`Osteoporosis_Risk_Prediction.ipynb`](./Osteoporosis_Risk_Prediction.ipynb) for the
full analysis, code, and visualizations.
