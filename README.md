# 1. Introverts vs. Extroverts
   
[Kaggle competition](https://www.kaggle.com/competitions/playground-series-s5e7/overview)

Description: The best result from combining 4 different datasets (with and without NaN and Scaled values) compared between 8 different models single and bagged was **XGBoost using Bagging** and no transformations needed, meaning the data can include datapoints with NaN and unscaled values.
## Results:

Holdout split (35% of train, never used for training): accuracy 0.968, F1 (Introvert, minority class) 0.938, ROC AUC 0.968.

Kaggle public score: 0.975708

Kaggle private score: 0.968421
