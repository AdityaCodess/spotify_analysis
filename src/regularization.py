# src/regularization.py
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score

def run_regularized_model(df: pd.DataFrame, target_col: str, feature_cols: list, model_type: str, alpha: float, l1_ratio: float = 0.5):
    """
    Runs L1, L2, or Elastic Net regularization.
    Alpha controls the strength of the penalty.
    """
    X = df[feature_cols]
    y = df[target_col]
    
    if model_type == "L1 (Lasso)":
        # We use a slight tolerance tweak to prevent scikit-learn warnings on small datasets
        model = Lasso(alpha=alpha, max_iter=10000, tol=1e-3)
    elif model_type == "L2 (Ridge)":
        model = Ridge(alpha=alpha)
    else: # Elastic Net
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, tol=1e-3)
        
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    
    # Bundle up the coefficients to send to the UI
    coefficients = dict(zip(feature_cols, model.coef_))
    
    # Count how many features survived (didn't get shrunk to absolute 0)
    features_kept = sum(1 for coef in model.coef_ if abs(coef) > 1e-5)
    
    return {
        "model": model,
        "r2": r2,
        "coefficients": coefficients,
        "features_kept": features_kept
    }