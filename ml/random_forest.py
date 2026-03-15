import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from features.technical_indicators import build_features


# load data
data = pd.read_csv("data/market_data.csv", header = [0,1], index_col = 0)
data.index = pd.to_datetime(data.index)

# build features
features = build_features(data)

print(features.head())
print(features.shape)

# ML dataset
X = features.drop(columns=["target_return"])
y = features['target_return']

split = int(len(features) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# model
model = RandomForestRegressor(
    n_estimators = 200,
    max_depth = 10,
    random_state=42,
    min_samples_leaf=5
    )

# walk-forward prediction
predictions = []
start_train = 200

for i in range(start_train, len(X)):
    X_train = X.iloc[:i]
    y_train = y.iloc[:i]

    X_test = X.iloc[i:i+1]
    
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    predictions.append(pred[0])

# align true values with predictions
y_true = y.iloc[start_train:]


# direction accuracy
dierction_true = (y_true > 0)
direction_pred = (np.array(predictions)>0)

accuracy = (dierction_true == direction_pred).mean()
    

print("Direction Accuracy:", accuracy)

# MSE
mse = mean_squared_error(y_true, predictions)

print("MSE_Random_forest:", mse)


# plot
plt.figure(figsize=(10,4))
plt.plot(y_true.values, label='GroundTruth')
plt.plot(predictions, label='Predictions')

plt.legend()
plt.title("Random Forest Predictions")
plt.xlabel("time (day)")
plt.ylabel("Returns")

plt.tight_layout()
plt.savefig("results/figures/random_forest_predictions.png")
plt.close()


# save predictions
results_df = pd.DataFrame({
    "true_return_rn": y_true.values,
    "prediction_return_rn": predictions
})

results_df.to_csv("results/predictions.csv", index=False)


# save metrics
metrics_df = pd.DataFrame({
    "model": ["Random_Forest"],
    "mse_rn": [mse],
    "direction_accuracy_rn": [accuracy]
})

metrics_df.to_csv("results/metrics.csv", index=False)
