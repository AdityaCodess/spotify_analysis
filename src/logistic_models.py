# src/logistic_models.py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

def sigmoid(x):
    """The mathematical Sigmoid function to bend straight lines into probabilities (0 to 1)."""
    return 1 / (1 + np.exp(-x))

def run_logistic_regression(df: pd.DataFrame, target_col: str, feature_cols: list, multi_class_type='auto'):
    """
    Runs classification. 
    multi_class_type can be 'ovr' (Binomial/Binary) or 'multinomial'.
    """
    X = df[feature_cols]
    y = df[target_col]
    
    # Initialize the model. solver='lbfgs' is the standard for multinomial
    model = LogisticRegression(multi_class=multi_class_type, solver='lbfgs', max_iter=1000)
    model.fit(X, y)
    
    # Predict categories
    y_pred = model.predict(X)
    
    # Predict probabilities (e.g., 85% chance of being "High Risk")
    y_prob = model.predict_proba(X)
    
    accuracy = accuracy_score(y, y_pred)
    
    return {
        "model": model,
        "accuracy": accuracy,
        "predictions": y_pred,
        "probabilities": y_prob
    }