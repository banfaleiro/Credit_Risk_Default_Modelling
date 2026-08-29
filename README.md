# Evaluating the Performance of Different Classification Models in Predicting Credit Risk Default

## Overview

This project evaluates different classification models for predicting credit risk default. The objective is to identify an effective model for distinguishing between customers who are likely to default and those who are not, and to explore whether combining complementary models can improve the identification of default cases.

## Dataset

The analysis uses a credit default dataset containing customer-level financial and credit-related variables. The target variable is:

- `Default_12M` — indicates whether the customer defaulted within 12 months.

`Customer_ID` is treated as an identifier and is excluded from model development.

## Data Preparation

The dataset was checked for missing values and no missing values were found. `Customer_ID` was removed from the predictor variables before model development.

## Modelling Approach

Multiple classification models were evaluated to determine the strongest individual model.

Borda Count ranking was then used to aggregate model performance and identify the best-performing individual model. Logistic Regression emerged as the strongest individual model, although its recall for the default class was relatively low.

LightGBM was introduced as a complementary model to capture patterns that Logistic Regression may not capture. It was also considered for its computational efficiency through leaf-wise (best-first) tree growth and Gradient-based One-Side Sampling (GOSS).

Finally, Logistic Regression and LightGBM were combined using a soft-voting ensemble to assess whether their combined predictions could improve the identification of default cases.

## Key Result

Logistic Regression achieved a default-class recall of 18.92%. The Logistic Regression + LightGBM soft-voting ensemble increased recall to 29.73% at the 0.50 classification threshold.

This represents a relative improvement of approximately 56.9% in recall.

## Conclusion

The analysis demonstrates the importance of comparing multiple classification models before selecting a final approach. Logistic Regression provided the strongest individual model according to the Borda Count ranking, while the Logistic Regression + LightGBM soft-voting ensemble improved the identification of default cases.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Jupyter Notebook
