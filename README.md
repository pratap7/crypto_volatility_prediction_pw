# Cryptocurrency Volatility Prediction

A machine learning system that predicts future volatility (next 5 days, annualized) for multiple cryptocurrencies using historical OHLCV and market cap data.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset Requirements](#dataset-requirements)
- [Setup Instructions](#setup-instructions)
- [How to Run](#how-to-run)
- [Example Prediction](#example-prediction)
- [Model Performance](#model-performance)
- [Key Features](#key-features)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## 🚀 Project Overview

- **Goal**: Forecast periods of high volatility to assist traders and financial institutions with risk management.
- **Approach**: Feature engineering (technical indicators) + Random Forest regression.
- **Output**: Predicted annualized volatility percentage.
- **Deployment**: Streamlit web app for interactive predictions.

---

## 📁 Repository Structure
crypto_volatility_project/
│
├── data_preprocessing.py # Load, clean, and validate raw CSV
├── feature_engineering.py # Add rolling volatility, ATR, BB, liquidity ratios
├── train_model.py # Train Random Forest, evaluate, save model+scaler
├── eda_report.py # Generate EDA plots (time series, correlation, distribution)
├── streamlit_app.py # Interactive prediction interface
├── requirements.txt # Python dependencies
├── README.md # This file
│
├── (generated after running)
├── volatility_model.pkl # Trained model
├── scaler.pkl # Fitted StandardScaler
├── btc_volatility.png # EDA plot 1
├── correlation_heatmap.png # EDA plot 2
├── target_dist.png # EDA plot 3


---

## 📊 Dataset Requirements

Place a CSV file named `crypto_data.csv` in the project root. It must contain the following columns (exact names):

- `Date` (datetime, e.g., YYYY-MM-DD)
- `Symbol` (e.g., BTC, ETH)
- `Open`, `High`, `Low`, `Close` (numeric prices)
- `Volume` (numeric)
- `MarketCap` (numeric)

> **Recommended source**: [Kaggle – Cryptocurrency Historical Prices](https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory)

---

## 🛠️ Setup Instructions

### 1. Create the project folder

```bash
mkdir crypto_volatility_project
cd crypto_volatility_project

2. Install dependencies (recommended: use a virtual environment)

python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

3. Add dataset
Download crypto_data.csv and place it in the project folder.
 
4. License
This project is for educational purposes only.