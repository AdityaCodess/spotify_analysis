import streamlit as st
import plotly.graph_objects as go
from src.time_series import simulate_user_timeline, apply_forecasting

def run():
    st.header("The Timeline: Time-Series & Forecasting")
    st.write("Because the survey data lacks dates, we use a mathematical engine to synthesize a 365-day listening history, allowing us to apply Seasonality and Forecasting.")
    
    st.sidebar.subheader("Tab 6 Controls")
    base_score = st.sidebar.slider("User's Baseline Depression Score:", 2.0, 8.0, 5.0, 0.5)
    
    st.sidebar.write("---")
    forecast_method = st.sidebar.radio("Select Forecasting Method:", ["Naive", "Moving Average"])
    
    window_size = 7
    if forecast_method == "Moving Average":
        window_size = st.sidebar.slider("Moving Average Window (Days):", 3, 30, 7)

    raw_timeline = simulate_user_timeline(base_score, 365)
    forecasted_timeline, mae = apply_forecasting(raw_timeline, forecast_method, window_size)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=forecasted_timeline['Date'], y=forecasted_timeline['Depression_Score'], mode='lines', name='Actual Reported Score', line=dict(color='cyan', width=1, dash='dot')))
        fig.add_trace(go.Scatter(x=forecasted_timeline['Date'], y=forecasted_timeline['Forecast'], mode='lines', name=f'{forecast_method} Forecast', line=dict(color='orange', width=2)))
        fig.update_layout(title="1-Year Simulated Mental Health Tracking with Seasonality", xaxis_title="Date", yaxis_title="Depression Score", yaxis=dict(range=[0, 10]))
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Evaluation")
        st.metric("Mean Absolute Error", f"{mae:.2f}")