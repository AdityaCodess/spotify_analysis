# src/time_series.py
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

def simulate_user_timeline(base_depression_score: float, days: int = 365):
    """
    Simulates a year of daily mental health data for a specific user,
    injecting seasonality (worse in winter) and random daily noise.
    """
    np.random.seed(42)
    date_rng = pd.date_range(start='2024-01-01', periods=days, freq='D')
    
    # Create a base timeline
    df = pd.DataFrame(date_rng, columns=['Date'])
    
    # 1. Add Seasonality (Cosine wave peaking in winter months - Jan/Feb & Nov/Dec)
    # Cosine wave where peak amplitude is added to the depression score
    day_of_year = df['Date'].dt.dayofyear
    seasonality = np.cos(2 * np.pi * (day_of_year - 15) / 365) * 1.5 
    
    # 2. Add random daily noise
    noise = np.random.normal(0, 0.8, days)
    
    # 3. Combine to create the daily score
    daily_scores = base_depression_score + seasonality + noise
    df['Depression_Score'] = np.clip(daily_scores, 0, 10)
    
    return df

def apply_forecasting(df: pd.DataFrame, method: str, window: int = 7):
    """Applies Naive or Moving Average forecasting."""
    
    df = df.copy()
    
    if method == "Naive":
        # Forecast for tomorrow is exactly what happened today
        df['Forecast'] = df['Depression_Score'].shift(1)
    
    elif method == "Moving Average":
        # Forecast for tomorrow is the average of the last N days
        df['Forecast'] = df['Depression_Score'].rolling(window=window).mean().shift(1)
        
    # Drop rows where forecast is NaN (the beginning of the timeline)
    eval_df = df.dropna()
    
    mae = 0
    if not eval_df.empty:
        mae = mean_absolute_error(eval_df['Depression_Score'], eval_df['Forecast'])
        
    return df, mae