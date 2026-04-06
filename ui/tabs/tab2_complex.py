import streamlit as st
import plotly.graph_objects as go
from src.linear_models import run_multiple_regression
from src.data_loader import load_and_clean_data

def run():
    st.header("The Complexity Engine: Multiple Linear Regression")
    st.write("Mental health is rarely driven by a single factor. Let's see what happens when we combine variables.")
    
    df = load_and_clean_data()
    if df.empty: return
    
    # UI Controls
    st.sidebar.subheader("Tab 2 Controls")
    target_variable = st.sidebar.selectbox("Select Target Variable (Y):", ["Depression", "Anxiety", "Insomnia", "OCD"])
    
    # Using real numeric columns from the Kaggle dataset
    available_features = ["Age", "Hours_per_day", "BPM"] 
    selected_features = st.sidebar.multiselect(
        "Select Predictor Variables (X):", 
        available_features, 
        default=["Hours_per_day", "Age"]
    )
    
    if len(selected_features) < 1:
        st.warning("Please select at least one predictor variable from the sidebar.")
        return

    # --- Run the Math Engine ---
    results = run_multiple_regression(df, target_variable, selected_features)
    
    # --- Display Metrics ---
    st.subheader("Model Performance")
    col1, col2, col3 = st.columns(3)
    col1.metric("R-Squared", f"{results['r2']:.4f}")
    col2.metric("Adjusted R-Squared", f"{results['adj_r2']:.4f}")
    col3.metric("Sample Size (n)", results['clean_data_size'])
    
    st.divider()
    
    # --- Display Coefficients ---
    colA, colB = st.columns([1, 2])
    
    with colA:
        st.subheader("The Math (Coefficients)")
        st.write(f"**Intercept:** {results['intercept']:.2f}")
        for feature, coef in results['coefficients'].items():
            st.write(f"**{feature}:** {coef:.4f}")
            
    with colB:
        st.subheader("Residual Analysis")
        X = df[selected_features].dropna()
        y_actual = df.loc[X.index, target_variable]
        y_pred = results['model'].predict(X)
        residuals = y_actual - y_pred
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_pred, y=residuals, mode='markers', marker=dict(color='orange', opacity=0.5)))
        fig.add_hline(y=0, line_dash="dash", line_color="white")
        fig.update_layout(title="Residuals vs Predicted Values", xaxis_title="Predicted Score", yaxis_title="Residual (Error)")
        st.plotly_chart(fig, use_container_width=True)