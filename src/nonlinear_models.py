# src/nonlinear_models.py
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
from scipy.optimize import curve_fit

def fit_polynomial(X, y, degree=2):
    """Fits a polynomial curve (degree 2 for Quadratic, degree 3 for Cubic)."""
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X.reshape(-1, 1))
    
    model = LinearRegression()
    model.fit(X_poly, y)
    
    y_pred = model.predict(X_poly)
    r2 = r2_score(y, y_pred)
    
    return model, poly, y_pred, r2

# --- Custom Curve Functions for SciPy ---
def exponential_func(x, a, b, c):
    return a * np.exp(b * x) + c

def cosine_func(x, a, b, c, d):
    return a * np.cos(b * x + c) + d

def fit_custom_curve(X, y, curve_type="exponential"):
    """Fits exponential or cosine curves using SciPy optimization."""
    # Flatten arrays for SciPy
    x_flat = X.flatten()
    
    try:
        if curve_type == "exponential":
            # Initial guesses for a, b, c
            popt, _ = curve_fit(exponential_func, x_flat, y, p0=(1, 0.1, 1), maxfev=5000)
            y_pred = exponential_func(x_flat, *popt)
        elif curve_type == "cosine":
            # Initial guesses for a (amplitude), b (frequency), c (phase), d (shift)
            popt, _ = curve_fit(cosine_func, x_flat, y, p0=(1, 1, 1, np.mean(y)), maxfev=5000)
            y_pred = cosine_func(x_flat, *popt)
            
        r2 = r2_score(y, y_pred)
        return popt, y_pred, r2
        
    except Exception as e:
        # If the math fails to converge, return None safely
        return None, None, 0