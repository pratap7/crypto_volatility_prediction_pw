import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load('volatility_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("Cryptocurrency Volatility Predictor")
st.write("Enter the latest features for a coin to predict the next 5-day annualized volatility.")

# Input fields (example)
vol_20d = st.number_input("20-day historical volatility", value=0.5)
parkinson_20d = st.number_input("20-day Parkinson volatility", value=0.6)
atr_14d = st.number_input("14-day ATR (price units)", value=100.0)
bb_width = st.number_input("Bollinger Band width", value=0.15)
liq_ratio = st.number_input("Volume / MarketCap", value=0.02)
vol_change = st.number_input("Volume change (1-day %)", value=0.05)
spread = st.number_input("OHLC spread ((High-Low)/Close)", value=0.03)
return_ = st.number_input("Latest daily return", value=0.01)

if st.button("Predict Volatility"):
    features = np.array([[vol_20d, parkinson_20d, atr_14d, bb_width, liq_ratio, vol_change, spread, return_]])
    features_scaled = scaler.transform(features)
    pred = model.predict(features_scaled)[0]
    st.success(f"Predicted annualized volatility (next 5 days): **{pred:.2f}**")