'''
Symbols:

APPL (Apple Inc.)
SPY (SPDR S&P 500 ETF Trust)
BTC-USD (Bitcoin US Dollar)

download stock data using yfinance.

'''

import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt 

data = yf.download(["AAPL", "SPY", "BTC-USD"], start="2020-01-01", end="2023-01-01")

data.to_csv("data/market_data.csv")

'''

#print(data.columns)
#print(data.shape)

#print(data.index)
#print(data.index.name)

#print(data.isna().sum())


#print(data.loc["2020-01-04"])

aapl_close = data['Close']['AAPL'].dropna()
print("appl_close heads: ", aapl_close.head(10))

log_returns = np.log(aapl_close/ aapl_close.shift(1))


print("log_returns heads: ", log_returns.head(10))
print(log_returns.isna().sum())

#print(log_returns.head())

volatility = log_returns.rolling(5).std()
volatility_clean = volatility.dropna()
print("volatility heads: ", volatility.head(25))
print(volatility.isna().sum())

plt.figure(figsize=(10,4))
plt.plot(volatility)
plt.title("APPL 20-Day Volatility")
plt.show()


ma20 = aapl_close.rolling(20).mean()
print(ma20.head(30))

momentum_10 = aapl_close / aapl_close.shift(10)-1
print(momentum_10.head(30))
'''
