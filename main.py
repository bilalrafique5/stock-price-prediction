# streamlit_stock_predictor_pkl.py
import streamlit as st
import pandas as pd
import yfinance as yf
import pickle
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Price Predictor (Saved Model)", layout="wide")
st.title("📈 Stock Price Predictor using Saved Model")

# --- Sidebar: Stock selection and dates ---
stock_ticker = st.sidebar.text_input("Enter Stock Ticker:", "AAPL")
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2018-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2025-01-01"))

# Load the saved model
model_path = "AAPL_best_model.pkl"  # Replace with your actual model file path
with open(model_path, "rb") as f:
    best_model = pickle.load(f)

if st.sidebar.button("Load Data & Predict"):
    # Fetch historical data
    data = yf.download(stock_ticker, start=start_date, end=end_date)
    
    if data.empty:
        st.warning("No data found for this stock!")
    else:
        st.success(f"Data loaded for {stock_ticker}")
        st.subheader("📊 Historical Stock Data")
        st.dataframe(data.tail(10))

        # Prepare features (Open, High, Low, Volume)
        X = data[["Open", "High", "Low", "Volume"]].copy()
        
        # Drop rows with missing values
        X.dropna(inplace=True)

        # Predict closing prices
        predictions = best_model.predict(X)

        # Show last prediction as next-day close price
        next_day_price = predictions[-1]
        st.subheader("🔮 Next Day Prediction")
        st.success(f"Predicted next day closing price for {stock_ticker}: ${next_day_price:.2f}")

        # Plot actual vs predicted (for visual comparison)
        if "Close" in data.columns:
            st.subheader("📊 Actual vs Predicted Close Prices")
            plt.figure(figsize=(12,6))
            plt.plot(data["Close"].values[-len(predictions):], label="Actual Close Price")
            plt.plot(predictions, label="Predicted Close Price")
            plt.xlabel("Days")
            plt.ylabel("Price USD")
            plt.title(f"{stock_ticker} Actual vs Predicted Closing Prices")
            plt.legend()
            st.pyplot(plt)
