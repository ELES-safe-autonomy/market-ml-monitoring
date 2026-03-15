\# Market Volatility Monitoring \& Price Forecasting System



\## Project Goal



This project explores building a \*\*machine learning pipeline for financial time-series prediction\*\* using market data.



The goal is not to build a profitable trading strategy, but to demonstrate:



\- financial data ingestion

\- feature engineering for time-series

\- supervised learning pipelines

\- model evaluation and experiment tracking



\---



\# Data Pipeline



The pipeline currently consists of the following stages:



Market Data → Feature Engineering → ML Model → Evaluation





\### 1. Data Ingestion



Market data is downloaded using `yfinance` for:



\- AAPL

\- SPY

\- BTC-USD



The dataset contains daily:



\- Open

\- High

\- Low

\- Close

\- Volume



\---



\### 2. Feature Engineering



Several common financial indicators are computed:



| Feature | Description |

|------|------|

| Return | Log return of closing price |

| Volatility | 20-day rolling standard deviation of returns |

| Moving Average | 20-day moving average |

| Momentum | 10-day price momentum |



The target variable is:





target\_return = next\_day\_return





which allows the model to learn:





features today → predict tomorrow's return





\---



\### 3. Model



A baseline \*\*Linear Regression model\*\* is trained using:





X = \[return, volatility20, ma20, momentum10]

y = target\_return





Data is split chronologically:





80% training

20% testing





to respect time-series ordering.



\---



\### 4. Results



The figure below shows \*\*teacher-forced predictions\*\* comparing predicted values with the true time-series signals.



!\[Prediction Results](results/teacher\_forced\_predictions.png)



The model captures general trends but struggles during volatile periods.



This is expected because financial returns are highly noisy and difficult to predict.



\---



\### 5. Saved Outputs



Each experiment automatically saves:





results/

teacher\_forced\_predictions.png

predictions.csv

metrics.csv





This allows easy comparison between models in future experiments.



\---



\# Key Lessons So Far



Working with financial time-series introduces several challenges:



\- missing values due to market calendars

\- rolling-window feature engineering

\- non-stationary price signals

\- noisy return predictions



Future improvements may include:



\- tree-based models (Random Forest, XGBoost)

\- volatility regime detection

\- multi-asset modeling

\- LSTM / Transformer models





\## Walk-Forward Backtesting



Financial time-series models must respect chronological order.  

Instead of a single train/test split, the project now uses \*\*walk-forward validation\*\*.



This approach simulates real trading conditions by retraining the model as new data becomes available.



\### Walk-Forward Procedure



For each time step:



1\. Train the model using all data available before time \*t\*

2\. Predict the return at time \*t\*

3\. Move forward one step and repeat



Conceptually:





Train: Day 1 → Day 200 → Predict Day 201

Train: Day 1 → Day 201 → Predict Day 202

Train: Day 1 → Day 202 → Predict Day 203





This prevents \*\*data leakage\*\* and better reflects how models would behave in production.



\---



\# Random Forest Model



A \*\*Random Forest Regressor\*\* is used to capture non-linear relationships between technical indicators and next-day returns.



Model configuration:





RandomForestRegressor(

n\_estimators=200,

max\_depth=10,

min\_samples\_leaf=5,

random\_state=42

)





Random Forest models are robust to noisy signals and work well with small financial datasets.



\---



\# Model Evaluation



Two evaluation metrics are currently used:



\### Mean Squared Error (MSE)



Measures how close predicted returns are to actual returns.



\### Direction Accuracy



Measures whether the model correctly predicts the \*\*direction of the next market move\*\*.





direction = return > 0





This metric is often more meaningful in financial prediction tasks.



\---



\# Example Results



Random Forest predictions vs true market returns:



!\[Random Forest Predictions](results/figures/random\_forest\_predictions.png)



Observations:



\- The model captures some small directional structure.

\- Predictions remain close to zero, which is expected due to the noisy nature of financial returns.

\- Extreme market spikes remain difficult to predict.



\---



\# Saved Experiment Outputs



Each experiment automatically saves:





results/

metrics.csv

predictions.csv

figures/

random\_forest\_predictions.png





This allows easy comparison across models.



\---



\# Project Pipeline



The current pipeline:





Market Data

↓

Feature Engineering

↓

Walk-Forward Backtesting

↓

Machine Learning Model

↓

Prediction Evaluation

↓

Result Tracking





\---



\# Future Improvements



Planned upgrades include:



\- Random Forest feature importance analysis

\- Direction classification models

\- Gradient Boosting / XGBoost

\- Multi-asset modeling

\- Strategy backtesting and Sharpe ratio evaluation



