# src/linear_models.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def run_multiple_regression(df: pd.DataFrame, target_col: str, feature_cols: list):
    """
    Runs a multiple linear regression and calculates key metrics.
    """
    # Drop rows with NaN values in our selected columns to avoid math errors
    clean_df = df.dropna(subset=[target_col] + feature_cols)
    
    X = clean_df[feature_cols]
    y = clean_df[target_col]
    
    # Fit the model
    model = LinearRegression()
    model.fit(X, y)
    
    # Predictions
    y_pred = model.predict(X)
    
    # Metrics
    r2 = r2_score(y, y_pred)
    n = len(X)
    p = len(feature_cols)
    
    # Adjusted R-squared formula
    # Penalizes the model if you just throw useless variables at it
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    # Format coefficients into a readable dictionary
    coefficients = dict(zip(feature_cols, model.coef_))
    
    return {
        "model": model,
        "r2": r2,
        "adj_r2": adj_r2,
        "coefficients": coefficients,
        "intercept": model.intercept_,
        "clean_data_size": n
    }