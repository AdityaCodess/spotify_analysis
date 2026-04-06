# src/data_loader.py
import pandas as pd
import streamlit as st
import os

@st.cache_data
def load_and_clean_data():
    """
    Loads the Kaggle CSV, handles missing values, and prepares it for math models.
    Cached so it only runs once per user session.
    """
    # Define the path to the CSV (adjust if your filename is different)
    file_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'mxmh_survey_results.csv')
    
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Could not find the dataset at {file_path}. Please ensure the CSV is in the data/raw folder.")
        return pd.DataFrame() # Return empty dataframe to prevent hard crashes
        
    # --- CLEANING THE DATA ---
    
    # 1. Standardize column names (replace spaces with underscores so code is cleaner)
    df.columns = df.columns.str.replace(' ', '_').str.replace('[\[\]]', '', regex=True)
    
    # 2. Drop rows where the critical target variables are missing
    df = df.dropna(subset=['Depression', 'Anxiety', 'Insomnia', 'OCD', 'Hours_per_day'])
    
    # 3. Handle missing BPM values (some people don't know the BPM of their favorite genre)
    # We will fill missing BPMs with the median BPM to avoid dropping too much data
    if 'BPM' in df.columns:
        df['BPM'] = pd.to_numeric(df['BPM'], errors='coerce') # Force text like "120" into numbers
        df['BPM'] = df['BPM'].fillna(df['BPM'].median())
        
    # 4. Filter out impossible data (e.g., people claiming to listen to 25 hours of music a day)
    df = df[df['Hours_per_day'] <= 24]
    
    return df