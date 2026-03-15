from features.technical_indicators import build_features
import pandas as pd

data = pd.read_csv("data/market_data.csv", header=[0,1], index_col=0)

features = build_features(data)

print(features.head())
print(features.shape)
