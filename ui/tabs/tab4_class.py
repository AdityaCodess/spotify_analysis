import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.logistic_models import run_logistic_regression, sigmoid
from src.data_loader import load_and_clean_data

def run():
    st.header("The Categorizer: Logistic Regression")
    
    df = load_and_clean_data()
    if df.empty: return
    
    # We must dynamically create Categories (Binomial/Multinomial) from the raw 0-10 scores
    # Binary: 7 or higher is "At Risk" (1), lower is "Not at Risk" (0)
    df['At_Risk_Binary'] = (df['Depression'] >= 7).astype(int)
    # Ordinal: 0-3 Low, 4-6 Medium, 7-10 High
    df['Severity_Level'] = pd.cut(df['Depression'], bins=[-1, 3, 6, 10], labels=['Low', 'Medium', 'High'])
    
    st.sidebar.subheader("Tab 4 Controls")
    regression_type = st.sidebar.radio(
        "Select Classification Type:",
        ["Binomial (Binary: 0 or 1)", "Multinomial/Ordinal (Low, Med, High)"]
    )
    
    if "Binomial" in regression_type:
        st.subheader("Binomial Logistic Regression & The Sigmoid Curve")
        results = run_logistic_regression(df, "At_Risk_Binary", ["Hours_per_day"], multi_class_type='ovr')
        
        col1, col2 = st.columns([3, 1])
        with col1:
            fig = go.Figure()
            # Actual Data points at 0 and 1
            fig.add_trace(go.Scatter(x=df["Hours_per_day"], y=df["At_Risk_Binary"], mode='markers', name='Actual User Status', marker=dict(color='cyan', opacity=0.3)))
            
            # Sigmoid Curve rendering
            model = results["model"]
            x_smooth = np.linspace(df["Hours_per_day"].min(), df["Hours_per_day"].max(), 100).reshape(-1, 1)
            y_smooth_prob = model.predict_proba(x_smooth)[:, 1] 
            
            fig.add_trace(go.Scatter(x=x_smooth.flatten(), y=y_smooth_prob, mode='lines', name='Sigmoid Probability Curve', line=dict(color='orange', width=4)))
            fig.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="50% Decision Boundary")
            fig.update_layout(xaxis_title="Hours on Spotify", yaxis_title="Probability of being 'At Risk' (0 to 1)")
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.metric("Model Accuracy", f"{results['accuracy']*100:.1f}%")
            
    else:
        st.subheader("Multinomial Classification")
        results = run_logistic_regression(df, "Severity_Level", ["Hours_per_day"], multi_class_type='multinomial')
        
        col1, col2 = st.columns([3, 1])
        with col1:
            fig = px.box(df, x="Severity_Level", y="Hours_per_day", color="Severity_Level", category_orders={"Severity_Level": ["Low", "Medium", "High"]})
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.metric("Model Accuracy", f"{results['accuracy']*100:.1f}%")