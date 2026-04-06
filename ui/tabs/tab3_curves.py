import streamlit as st
import numpy as np
import plotly.graph_objects as go
from src.nonlinear_models import fit_polynomial, fit_custom_curve, exponential_func, cosine_func
from src.data_loader import load_and_clean_data

def run():
    st.header("The Curve Fitter: Linear vs Non-Linear Regression")
    
    df = load_and_clean_data()
    if df.empty: return
    
    st.sidebar.subheader("Tab 3 Controls")
    target_y = st.sidebar.selectbox("Select Target (Y):", ["Depression", "Anxiety", "Insomnia"], key="tab3_y")
    model_type = st.sidebar.radio(
        "Select Regression Model:",
        ["Linear (Degree 1)", "Polynomial (Degree 2)", "Cubic (Degree 3)", "Exponential", "Cosine"]
    )
    
    X = df["Hours_per_day"].values
    y = df[target_y].values
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Actual Data', opacity=0.4))
        
        r2 = 0
        X_smooth = np.linspace(X.min(), X.max(), 200)
        
        if model_type == "Linear (Degree 1)":
            model, poly, y_pred, r2 = fit_polynomial(X, y, degree=1)
            y_smooth_pred = model.predict(poly.transform(X_smooth.reshape(-1, 1)))
            fig.add_trace(go.Scatter(x=X_smooth, y=y_smooth_pred, mode='lines', name='Linear Fit', line=dict(color='red', width=4)))
            
        elif model_type == "Polynomial (Degree 2)":
            model, poly, y_pred, r2 = fit_polynomial(X, y, degree=2)
            y_smooth_pred = model.predict(poly.transform(X_smooth.reshape(-1, 1)))
            fig.add_trace(go.Scatter(x=X_smooth, y=y_smooth_pred, mode='lines', name='Polynomial Fit', line=dict(color='green', width=4)))
            
        elif model_type == "Cubic (Degree 3)":
            model, poly, y_pred, r2 = fit_polynomial(X, y, degree=3)
            y_smooth_pred = model.predict(poly.transform(X_smooth.reshape(-1, 1)))
            fig.add_trace(go.Scatter(x=X_smooth, y=y_smooth_pred, mode='lines', name='Cubic Fit', line=dict(color='purple', width=4)))
            
        elif model_type == "Exponential":
            popt, y_pred, r2 = fit_custom_curve(X, y, "exponential")
            if popt is not None:
                y_smooth_pred = exponential_func(X_smooth, *popt)
                fig.add_trace(go.Scatter(x=X_smooth, y=y_smooth_pred, mode='lines', name='Exponential Fit', line=dict(color='orange', width=4)))
            else:
                st.error("Exponential curve failed to converge on this raw dataset.")
                
        elif model_type == "Cosine":
            popt, y_pred, r2 = fit_custom_curve(X, y, "cosine")
            if popt is not None:
                y_smooth_pred = cosine_func(X_smooth, *popt)
                fig.add_trace(go.Scatter(x=X_smooth, y=y_smooth_pred, mode='lines', name='Cosine Fit', line=dict(color='magenta', width=4)))
            else:
                st.error("Cosine curve failed to converge on this raw dataset.")
                
        fig.update_layout(title=f"Fitting a {model_type} Model", xaxis_title="Hours on Spotify", yaxis_title=f"{target_y} Score")
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Model Stats")
        st.metric("R-Squared", f"{r2:.4f}")