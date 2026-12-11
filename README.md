# Evaluating the Performance of Different Classification Models in Predicting Credit Risk Default

## Overview

This project compares nine classification models for predicting whether a customer will default on a loan within 12 months. The goal is to find the strongest individual model and to test whether combining two complementary models improves the identification of defaulters, the customers a lender most needs to catch.

## Dataset

`credit_default.xlsx` contains 3,000 customers and no missing values.

| Column | Description |
| --- | --- |
| `Customer_ID` | Unique identifier (**not used as a predictor**) |
| `Income_Monthly_INR` | Monthly income in INR |
| `EMI_Monthly_INR` | Monthly loan instalment (EMI) in INR |
| `EMI_to_Income_Ratio` | EMI divided by monthly income |
| `Credit_Score` | Credit score |
| `Tenure_Months` | Loan tenure in months |
| `Past_Delinquencies` | Number of past missed payments |
| `Default_12M` | Target: 1 = defaulted within 12 months, 0 = did not |

About 18.5% of customers defaulted, so the classes are imbalanced. For that reason, models are judged on recall, precision and ROC-AUC rather than accuracy alone.

## Data Preparation

- Checked every column for missing values; none were found.
- Dropped `Customer_ID` from the predictors in every model. An identifier has no relationship with default risk, and including it adds noise and misleading feature importance.
- Split the data 80/20 into training and test sets, stratified on `Default_12M` so both sets keep the same default rate (600 test customers, 111 defaulters).
- Applied `StandardScaler` (fitted on the training data only) for Logistic Regression, KNN and Naive Bayes.

## Modelling Approach

1. **Individual models.** Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost and LightGBM were each trained and evaluated. For Logistic Regression, variables with p-values above 0.05 were removed and the final equation reported.
2. **Model ranking with Borda Count.** Each model was ranked on recall, ROC-AUC and precision for the default class, and the three ranks were added together. The lowest total wins.
3. **Ensemble.** Logistic Regression (with balanced class weights) was combined with LightGBM in a soft-voting ensemble (weights 1:2). LightGBM was chosen as a complement because tree-based boosting can capture non-linear patterns and interactions that Logistic Regression cannot, and it trains efficiently thanks to leaf-wise tree growth and Gradient-based One-Side Sampling (GOSS).

## Results

### Borda Count ranking

| Rank | Model | Precision | Recall | ROC-AUC | Borda Score |
| --- | --- | --- | --- | --- | --- |
| 1 | **Logistic Regression** | 0.525 | 0.189 | **0.711** | **7.5** |
| 2 | Naive Bayes | 0.413 | 0.297 | 0.696 | 11.0 |
| 2 | AdaBoost | 0.500 | 0.180 | 0.700 | 11.0 |
| 4 | Random Forest | 0.467 | 0.189 | 0.663 | 13.5 |
| 5 | Gradient Boosting | 0.463 | 0.171 | 0.693 | 16.5 |
| 6 | KNN | 0.400 | 0.216 | 0.641 | 17.0 |
| 7 | Decision Tree | 0.297 | 0.315 | 0.573 | 19.0 |
| 8 | LightGBM | 0.422 | 0.171 | 0.649 | 19.5 |
| 9 | XGBoost | 0.365 | 0.207 | 0.632 | 20.0 |

Logistic Regression was the strongest individual model, but it identified only 18.92% of defaulters (21 of 111).

### Final Logistic Regression equation (standardised variables)

```
logit(p) = -1.7339 - 0.2028*Income_Monthly_INR + 0.6220*EMI_to_Income_Ratio
           - 0.2140*Credit_Score + 0.1941*Tenure_Months + 0.5518*Past_Delinquencies
```

Past delinquencies and a high EMI-to-income ratio are the strongest drivers of default. A higher credit score and higher income reduce risk. `EMI_Monthly_INR` was removed as not significant (p > 0.05).

### Ensemble result

| Model | Default-class recall | Precision | ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | 18.92% (21 of 111) | 0.525 | 0.711 |
| **LR + LightGBM soft voting** | **29.73% (33 of 111)** | 0.46 | 0.689 |

At the 0.50 threshold, the ensemble caught 12 more defaulters, a relative improvement in recall of about **57%**. The trade-off is slightly lower precision and ROC-AUC.

## Conclusion

Comparing several models before choosing one matters: Logistic Regression ranked best overall on the combined Borda Count, while the Logistic Regression + LightGBM ensemble was better at the task that matters most to a lender, catching defaulters.

## Limitations and Next Steps

- **Threshold.** All results use a 0.50 cut-off. Lowering it would raise recall further at the cost of more false alarms; the threshold should be set from the lender's cost of a missed default versus a rejected good customer.
- **Tuning metric.** Hyperparameters for the individual models were tuned on accuracy, which favours the majority class. Tuning on ROC-AUC or recall would suit the imbalanced data better.
- **Validation.** A single random split was used. Cross-validation, or an out-of-time test on later data, would give a more reliable estimate.
- **Calibration.** Predicted probabilities were not checked for calibration, which matters if they are used as probabilities of default (PD).
- **Reproducibility.** Random Forest and Decision Tree in the comparison cells have no fixed `random_state`, so their numbers vary slightly between runs.

## How to Run

1. Open `Credit_Risk_Default_Modelling.ipynb` in Google Colab or Jupyter.
2. Upload `credit_default.xlsx` (in Colab, to `/content/`).
3. Install the boosting libraries if needed: `pip install xgboost lightgbm`
4. Run all cells from top to bottom.

## Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- Statsmodels
- XGBoost, LightGBM
- Matplotlib, Seaborn
- Jupyter Notebook / Google Colab
