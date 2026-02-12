# Retail Income Classification & Customer Segmentation

## Project Overview

This project was developed as part of a data science take-home challenge
for a retail business client. The objectives were:

1.  **Classification Task** -- Predict whether an individual earns more
    than \$50,000 annually.
2.  **Segmentation Task** -- Develop an unsupervised customer
    segmentation model to support marketing strategy optimization.

The dataset is based on weighted U.S. Census survey data containing
demographic and employment-related variables.

------------------------------------------------------------------------

# Requirements

Python 3.9+

Install required packages:

pip install numpy pandas matplotlib seaborn scikit-learn

------------------------------------------------------------------------

# How to Run

## Open the Notebook

``` bash
jupyter notebook CCB_Data_Challenge.ipynb
```

Run all cells sequentially.

------------------------------------------------------------------------

# Part 1: Income Classification Model

## Run all cells under: Step 4: Model Objective 1

## Objective

Predict whether an individual earns:

-   \<= 50K

-   50K

## What This Section Does

-   Cleans and preprocesses data
-   Handles missing values
-   One-hot encodes categorical variables
-   Scales numerical features
-   Splits data into training and test sets
-   Trains:
    -   Logistic Regression
    -   Random Forest
-   Evaluates models using:
    -   Accuracy
    -   Precision
    -   Recall
    -   F1-score
    -   Confusion Matrix
    -   ROC-AUC

## Expected Results

-   Logistic Regression ROC-AUC ≈ 0.946\
-   Random Forest ROC-AUC ≈ 0.931\
-   Logistic Regression selected as primary deployment model

------------------------------------------------------------------------

# Part 2: Customer Segmentation Model

## Run all cells under: Step 5: Segmentation Objective 2

## Objective

Identify meaningful customer segments for marketing personalization
using unsupervised learning.

## What This Section Does

-   Removes income label (unsupervised setup)
-   Performs median and mode imputation
-   One-hot encodes categorical features
-   Scales features
-   Applies TruncatedSVD for dimensionality reduction
-   Uses KMeans clustering
-   Determines optimal number of clusters using silhouette score
-   Visualizes clusters using PCA
-   Profiles segments using economic indicators

## Final Segmentation Summary

Three segments were identified:

-   **Segment 1** -- Low economic activity group\
-   **Segment 0** -- Moderate workforce group\
-   **Segment 2** -- High economic activity group

Segment 2 shows the highest wage levels, capital gains, dividends, and
weeks worked per year.

------------------------------------------------------------------------

# Outputs Generated

Running the notebook will generate:

-   Classification reports
-   Confusion matrices
-   ROC-AUC scores
-   Feature importance plots
-   Silhouette score plot
-   PCA cluster visualization
-   Segment comparison charts

------------------------------------------------------------------------

# Scalability & Future Improvements

-   Logistic Regression scales efficiently for larger datasets
-   MiniBatch KMeans can support large-scale clustering
-   Automated retraining pipelines recommended
-   Model monitoring for drift detection
-   Threshold tuning for marketing optimization

------------------------------------------------------------------------

# Ethical Considerations

The dataset includes sensitive demographic attributes such as race, sex,
and citizenship. Fairness evaluation is recommended prior to deployment.
Models should support marketing prioritization and personalization
rather than exclusionary decision-making.

------------------------------------------------------------------------


