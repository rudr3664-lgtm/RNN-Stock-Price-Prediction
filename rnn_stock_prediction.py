import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout

# 1. Download Dataset
data = yf.download("AAPL", start="2015-01-01",
                   end="2025-01-01", auto_adjust=True)

# 2. Select Closing Price
prices = data[['Close']].values

# 3. Normalize Data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(prices)

# 4. Create Sequences
X = []
y = []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

# 5. Reshape for RNN
X = X.reshape(X.shape[0], X.shape[1], 1)

# 6. Train Test Split (Chronological)
split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# 7. Build RNN Model
model = Sequential([
    SimpleRNN(50, activation='tanh',
              return_sequences=True,
              input_shape=(60, 1)),

    Dropout(0.2),

    SimpleRNN(50, activation='tanh'),

    Dropout(0.2),

    Dense(25, activation='relu'),

    Dense(1)
])

# 8. Compile Model
model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# 9. Train Model
model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1
)

# 10. Predictions
predictions = model.predict(X_test)

# 11. Inverse Scaling
predictions = scaler.inverse_transform(predictions)

actual_prices = scaler.inverse_transform(
    y_test.reshape(-1, 1)
)

# 12. Evaluation
mse = mean_squared_error(actual_prices, predictions)
mae = mean_absolute_error(actual_prices, predictions)

print("MSE:", mse)
print("MAE:", mae)

# 13. Plot Results
plt.figure(figsize=(12, 6))

plt.plot(actual_prices, label="Actual Price")
plt.plot(predictions, label="Predicted Price")

plt.title("RNN Stock Price Prediction")
plt.xlabel("Days")
plt.ylabel("Stock Price (USD)")

plt.legend()
plt.show()

# 14. Save Model
model.save("rnn_stock_model.keras")

print("Model Saved Successfully!")