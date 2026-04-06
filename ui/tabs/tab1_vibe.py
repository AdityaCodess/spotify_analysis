import streamlit as st
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from src.data_loader import load_and_clean_data

def run():
    st.header("The Vibe Check: Direct Correlations")
    
    df = load_and_clean_data()
    if df.empty: return
    
    # UI Controls
    st.sidebar.subheader("Tab 1 Controls")
    show_trendline = st.sidebar.checkbox("Show Best Fit Line (Least Squares)", value=True)
    target_y = st.sidebar.selectbox("Select Mental Health Metric (Y):", ["Depression", "Anxiety", "Insomnia", "OCD"])
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Create Scatter Plot
        fig = px.scatter(
            df, 
            x="Hours_per_day", 
            y=target_y, 
            title=f"Spotify Usage vs. Reported {target_y}",
            labels={"Hours_per_day": "Hours Listened per Day", target_y: f"{target_y} Score (0-10)"},
            opacity=0.5
        )
        
        # Calculate and add Regression Line
        if show_trendline:
            model = LinearRegression()
            X = df[["Hours_per_day"]].values
            y = df[target_y].values
            model.fit(X, y)
            
            # Predict values for the trendline
            x_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
            y_pred = model.predict(x_range)
            
            fig.add_scatter(x=x_range.flatten(), y=y_pred, mode='lines', name='Linear Regression Line', line=dict(color='red', width=3))
            
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Statistical Output")
        if show_trendline:
            st.metric("Slope (Coefficient)", f"{model.coef_[0]:.4f}")
            st.metric("Intercept", f"{model.intercept_:.4f}")
            st.write(f"Interpretation: For every additional hour of listening, the predicted {target_y} score changes by the slope value.")