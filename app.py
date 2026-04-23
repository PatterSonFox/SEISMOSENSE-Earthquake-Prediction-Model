import streamlit as st
import pickle
import numpy as np
import pandas as pd
import time
import joblib

# --- Page Configuration ---
st.set_page_config(
    page_title="Seismosense | Earthquake Forecasting",
    page_icon="🌋",
    layout="wide"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main { background-color: #f8fafc; }
    .prediction-card {
        background-color: #ffffff;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
        text-align: center;
        border-top: 5px solid #3b82f6;
    }
    .main-header {
        font-family: 'Inter', sans-serif;
        color: #1e293b;
        text-align: center;
        font-weight: 800;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Model Loading ---
@st.cache_resource
def load_bundle():
    try:
        # Changed from pickle.load to joblib.load
        return joblib.load('model_bundle.joblib')
    except FileNotFoundError:
        return None

# Assign the loaded bundle to a variable
bundle = load_bundle()

# --- Title Section ---
st.markdown("<h1 class='main-header'>SEISMOSENSE</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #64748b;'>Advanced Earthquake Prediction Model</p>", unsafe_allow_html=True)
st.divider()

if bundle is None:
    st.error("**System Error:** `model_bundle.pkl` not found. Please run `model.py` to train the models first.")
    st.stop()

models = bundle['models']
scaler = bundle['scaler']

# --- Layout ---
col_input, col_result = st.columns([1, 2], gap="large")

with col_input:
    st.subheader("⌨️ Input Parameters")
    with st.container(border=True):
        lat = st.number_input("Latitude", format="%.4f", value=27.7172)
        lon = st.number_input("Longitude", format="%.4f", value=85.3240)
        depth = st.slider("Depth (km)", 0, 700, 15)
        
        st.markdown("**Accuracy Reliability**")
        d_error = st.number_input("Depth Error (km)", value=1.2, step=0.1)
        m_error = st.number_input("Magnitude Error", value=0.10, step=0.01)
        
        predict_btn = st.button("Generate Prediction", use_container_width=True, type="primary")

with col_result:
    st.subheader(" Forecasting Results")
    
    if predict_btn:
        with st.status("Processing Seismic Vectors...", expanded=False) as status:
            # Prepare and Scale Data
            input_features = np.array([[lat, lon, depth, d_error, m_error]])
            scaled_features = scaler.transform(input_features)
            
            # Inference
            res_lr = models['lr'].predict(scaled_features)[0]
            res_svr = models['svr'].predict(scaled_features)[0]
            res_rf = models['rf'].predict(scaled_features)[0]
            
            time.sleep(0.5)
            status.update(label="Analysis Complete", state="complete")

        # Display Results in Cards
        res_col1, res_col2, res_col3 = st.columns(3)
        
        with res_col1:
            st.markdown(f"""<div class='prediction-card'>
                <p style='color: #64748b; font-size: 0.9rem;'>Linear Regression</p>
                <h2 style='color: #3b82f6;'>{res_lr:.2f}</h2>
                <p style='font-size: 0.8rem;'>Mw Magnitude</p>
            </div>""", unsafe_allow_html=True)
            
        with res_col2:
            st.markdown(f"""<div class='prediction-card'>
                <p style='color: #64748b; font-size: 0.9rem;'>SVM (SVR)</p>
                <h2 style='color: #3b82f6;'>{res_svr:.2f}</h2>
                <p style='font-size: 0.8rem;'>Mw Magnitude</p>
            </div>""", unsafe_allow_html=True)
            
        with res_col3:
            st.markdown(f"""<div class='prediction-card' style='border-top: 5px solid #10b981;'>
                <p style='color: #64748b; font-size: 0.9rem;'>Random Forest</p>
                <h2 style='color: #10b981;'>{res_rf:.2f}</h2>
                <p style='font-size: 0.8rem;'>Mw Magnitude</p>
            </div>""", unsafe_allow_html=True)

        st.success(f"**Insight:** The Random Forest model provides the most reliable estimate for these coordinates.")
    else:
        st.info("Adjust the parameters on the left and click 'Generate Prediction' to view the seismic analysis.")

# --- Analysis Section ---
st.divider()
st.subheader("Model Performance History")
try:
    st.image('performance_plot.png', use_container_width=True, caption="Model validation: Actual vs Predicted values.")
except:
    st.caption("Training plot not found. Ensure `model.py` generates `performance_plot.png`.")

st.markdown("<br><p style='text-align: center; color: #94a3b8;'>Seismosense v1.0 | Academic Research Project</p>", unsafe_allow_html=True)