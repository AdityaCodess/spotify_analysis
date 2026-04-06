import streamlit as st
import pandas as pd
import plotly.express as px
from src.regularization import run_regularized_model
from src.data_loader import load_and_clean_data

def run():
    st.header("The Optimizer: Regularization (L1, L2, Elastic Net)")
    
    df = load_and_clean_data()
    if df.empty: return
    
    # We will try to predict Depression using EVERY other numeric column available
    # to deliberately create a noisy, complex model.
    feature_cols = ["Age", "Hours_per_day", "BPM", "Anxiety", "Insomnia", "OCD"]
    # Drop rows with NaNs in our specific feature set
    df_clean = df.dropna(subset=feature_cols + ["Depression"])
    
    st.sidebar.subheader("Tab 5 Controls")
    model_type = st.sidebar.radio("Select Regularization:", ["L1 (Lasso)", "L2 (Ridge)", "Elastic Net"])
    
    st.sidebar.write("---")
    alpha = st.sidebar.slider("Penalty Strength (\u03B1):", min_value=0.01, max_value=20.0, value=0.1, step=0.1)
    
    l1_ratio = 0.5
    if model_type == "Elastic Net":
        l1_ratio = st.sidebar.slider("Elastic Net Mix (0 = purely L2, 1 = purely L1):", 0.0, 1.0, 0.5, 0.1)
        
    results = run_regularized_model(df_clean, "Depression", feature_cols, model_type, alpha, l1_ratio)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        coef_df = pd.DataFrame({"Feature": list(results["coefficients"].keys()), "Coefficient Value": list(results["coefficients"].values())})
        
        fig = px.bar(
            coef_df, 
            x="Feature", 
            y="Coefficient Value", 
            title=f"Feature Weights ({model_type})",
            color="Coefficient Value",
            color_continuous_scale="RdBu",
            range_color=[-1, 1] 
        )
        fig.update_layout(yaxis=dict(range=[-1.5, 1.5]))
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Model Status")
        st.metric("Model R-Squared", f"{results['r2']:.4f}")
        st.metric("Active Features", f"{results['features_kept']} / {len(feature_cols)}")