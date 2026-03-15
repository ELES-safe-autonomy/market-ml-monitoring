from features.technical_indicators import build_features
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/market_data.csv", header = [0,1], index_col=0)

features = build_features(data)

print(features.head())
print(features.shape)


X = features[['return', 'volatility20', 'ma20', 'momentum10']]
y = features['target_return']

split = int(len(features) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]



model = LinearRegression()
model.fit(X_train,y_train)

predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)

print("MSE: ", mse)

plt.figure(figsize=(10,4))
plt.plot(y_test, label = 'GroundTruth')

plt.plot(predictions, label = 'Predictions')
plt.legend()
plt.title('Results')
plt.xlabel("time (day)")
plt.ylabel("Returns")
#plt.show()

plt.tight_layout()
plt.savefig("results/figures/teacher_forced_predictions.png")

plt.close()

results_df = pd.DataFrame({
    "true_return": y_test,
    "prediction_return": predictions
    })
results_df.to_csv("results/predictions.csv", index=True)

metrics_df = pd.DataFrame({
    "model": ["Linear_regression"],
    "mse":[mse]
    })
