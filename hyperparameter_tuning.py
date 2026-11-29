from itertools import product
from sklearn.metrics import fbeta_score, average_precision_score
import pandas as pd
from pandas.tseries.offsets import DateOffset
from exploratory_analysis import get_numeric_cols, get_binary_cols
from sklearn.ensemble import HistGradientBoostingClassifier
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

# The only necessary information
y_var = "Default Next 12"
date_col = "Period"
OOS_start = "2012-01-01"
os.environ["LOKY_MAX_CPU_COUNT"] = "2"

def hyperparameter_eval(df,param_dict,window):
    numeric_cols = get_numeric_cols(df)
    binary_cols = get_binary_cols(df)

    keys = param_dict.keys()
    combinations = product(*param_dict.values())

    # Convert to a list of dictionaries
    grid = [dict(zip(keys, values)) for values in combinations]

    cv_results = []

    for param_set in grid:
        learning_rate = param_set["learning_rate"]
        max_iter = param_set["max_iter"]
        max_depth = param_set["max_depth"]
        yearly_scores = []

        dataset_start = df[date_col].min()
        curr_period = dataset_start + DateOffset(years=window) - DateOffset(months=1) 
        while curr_period < (pd.Timestamp(OOS_start) - DateOffset(years=2)):
            X_train = df.loc[(df[date_col] > curr_period - DateOffset(years=window)) & (df[date_col] <= curr_period),numeric_cols + binary_cols]
            y_train = df.loc[(df[date_col] > curr_period - DateOffset(years=window)) & (df[date_col] <= curr_period),y_var]

            X_test = df.loc[(df[date_col] > curr_period + DateOffset(years=1)) &
                            (df[date_col] <= curr_period + DateOffset(years=2)),numeric_cols + binary_cols]
            y_test = df.loc[(df[date_col] > curr_period + DateOffset(years=1)) &
                            (df[date_col] <= curr_period + DateOffset(years=2)),y_var]

            est_gb = (HistGradientBoostingClassifier(random_state=0,learning_rate=learning_rate,max_iter=max_iter,max_depth=max_depth)
                     .fit(X_train,y_train))

            y_pred_prob = est_gb.predict_proba(X_test)[:,1]
            score = average_precision_score(y_test,y_pred_prob)
            yearly_scores.append(score)
            curr_period = curr_period + DateOffset(years=1)

        cv_results.append(sum(yearly_scores) / len(yearly_scores))

    best_params = grid[np.argmax(cv_results)]
    print(f"Best hyperparameters for gradient boosting: {best_params}")

    return best_params


def threshold_eval(df,threshold_grid,est,window):
    numeric_cols = get_numeric_cols(df)
    binary_cols = get_binary_cols(df)
    cv_results = []

    for threshold in threshold_grid:
        yearly_scores = []

        dataset_start = df[date_col].min()
        curr_period = dataset_start + DateOffset(years=window) - DateOffset(months=1)
        while curr_period <= (pd.Timestamp(OOS_start) - DateOffset(years=2)):
            scaler = StandardScaler()
            X_train = df.loc[(df[date_col] > curr_period - DateOffset(years=window)) & (df[date_col] <= curr_period),numeric_cols + binary_cols]
            y_train = df.loc[(df[date_col] > curr_period - DateOffset(years=window)) & (df[date_col] <= curr_period),y_var]

            X_test = df.loc[(df["Period"] > curr_period + DateOffset(years=1)) &
                            (df["Period"] <= curr_period + DateOffset(years=2)),numeric_cols + binary_cols]
            y_test = df.loc[(df["Period"] > curr_period + DateOffset(years=1)) &
                            (df["Period"] <= curr_period + DateOffset(years=2)),y_var]

            X_train[numeric_cols] = X_train[numeric_cols].astype(float)
            X_test[numeric_cols] = X_test[numeric_cols].astype(float)
            X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
            X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

            y_pred = (est.fit(X_train,y_train).predict_proba(X_test)[:,1] > threshold)

            # As missing defaults is more costly than misclassifying defaults (i.e. providing assistance to those who don't need it),
            # we use an f2 score
            score = fbeta_score(y_test, y_pred, beta=2)
            yearly_scores.append(score)
            curr_period = curr_period + DateOffset(years=1)
        
        cv_results.append(sum(yearly_scores) / len(yearly_scores))


    best_threshold = threshold_grid[np.argmax(cv_results)]
    print(f"Best decision threshold: {best_threshold}")

    return best_threshold