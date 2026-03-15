'''
raw prices
↓
generate features
↓
return clean ML dataset

date | return | volatility20 | MA20 | momentum10 | target_return (next day return) 
'''


import numpy as np
import pandas as pd

def build_features(data):
    close = data['Close']['AAPL'].dropna()

    # log returns
    log_returns = np.log(close/close.shift(1))

    # Volatility
    volatility20 = log_returns.rolling(20).std()

    # MA20
    ma20 = close.rolling(20).mean()

    # momentum10
    momentum10 = close/close.shift(10)-1

    # target_return
    target_return = log_returns.shift(-1)
    return_lag1 = log_returns.shift(1)
    return_lag2 = log_returns.shift(2)
    return_lag3 = log_returns.shift(3)

    ma_ratio = close / ma20 - 1
    momentum3 = close / close.shift(3) - 1
    momentum20 = close / close.shift(20) - 1
    volatility5 = log_returns.rolling(5).std()
    

    df = pd.DataFrame({"return": log_returns,
                       "volatility20": volatility20,
                       "volatility5": volatility5,
                       "ma_ratio": ma_ratio,
                       "ma20": ma20,
                       "momentum3" : momentum3,
                       "momentum10" : momentum10,
                       "momentum20" : momentum20,
                       "return_lag1": return_lag1,
                       "return_lag2": return_lag2,
                       "return_lag3": return_lag3,
                       "target_return": target_return})

    #remove Nan rows
    df = df.dropna()

    return df



