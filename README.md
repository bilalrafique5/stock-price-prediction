# Short-Term Stock Price Prediction

## Task Objective

Predict the next day’s closing price of a stock using historical stock data and multiple regression models.

## Dataset

* Historical stock data fetched from [Yahoo Finance](https://finance.yahoo.com/) using the `yfinance` Python library.
* Features: Open, High, Low, Volume
* Target: Next day Close price

## Models Applied

* Linear Regression
* Random Forest Regressor
* Gradient Boosting Regressor

## Project Workflow

1. **Data Loading & Preprocessing**

   * Fetch historical stock data
   * Handle missing values
   * Create target variable (next-day closing price)
   * Split data into train and test sets (time-series split)

2. **Exploratory Data Analysis (EDA)**

   * Visualize stock price trends
   * Check correlations between features and target
   * Explore distributions of key features

3. **Model Training & Evaluation**

   * Train multiple models:

     * Linear Regression
     * Random Forest Regressor
     * Gradient Boosting Regressor
   * Evaluate models using:

     * Mean Absolute Error (MAE)
     * Root Mean Squared Error (RMSE)
   * Select the best model based on RMSE

4. **Prediction & Visualization**

   * Predict the next day’s closing price
   * Plot actual vs predicted closing prices

## Key Results & Findings

* Tree-based models (Random Forest and Gradient Boosting) performed better than Linear Regression for short-term stock prediction.
* The model with the lowest RMSE was selected as the best-performing model.
* Visualizations show how predicted prices closely follow actual prices.
* Provides a reliable next-day closing price prediction for informed decision-making.

## Files in the Repository

* `Stock_Prediction.ipynb` – Jupyter Notebook containing all steps, code, and visualizations
* `streamlit_stock_predictor.py` – Streamlit application for interactive stock prediction
* `README.md` – Project overview and documentation

## Usage

1. Open `Stock_Prediction.ipynb` in Jupyter Notebook to explore and run step-by-step.
2. To use the Streamlit app:

   ```bash
   pip install streamlit yfinance pandas numpy scikit-learn matplotlib
   streamlit run streamlit_stock_predictor.py
   ```
3. Interactively predict next-day stock prices for any stock ticker.

## Optional Enhancements

* Add lag features (Close(t-1), Close(t-2))
* Include technical indicators (Moving Average, RSI)
* Deploy via Streamlit sharing or Render
* Save and load trained models using `pickle`
