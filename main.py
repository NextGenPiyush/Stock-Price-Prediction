# installs (Colab) — run once if needed
%pip install --quiet yfinance tensorflow

# imports
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

from sklearn.preprocessing import MinMaxScaler
import math
from keras.models import Sequential
from keras.layers import Dense, LSTM, Input

from datetime import datetime
end = datetime.now()
start = datetime(end.year - 15, end.month, end.day)

stock = "GOOG"
google_data = yf.download(stock, start=start, end=end, progress=False)[['Open','High','Low','Close','Volume']].dropna()

print("Rows downloaded:", len(google_data))
# minimal peek
google_data.tail(2)

# Use Close only (same logic as your original script)
Adj_close_price = google_data[['Close']].copy()

# scale entire Close series (keeps your original behavior)
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(Adj_close_price.values)

# build sequences window=100 (same as your code)
window = 100
x_data = []
y_data = []
for i in range(window, len(scaled_data)):
    x_data.append(scaled_data[i-window:i])
    y_data.append(scaled_data[i])

x_data = np.array(x_data)   # shape (samples, window, 1)
y_data = np.array(y_data)   # shape (samples, 1)

# 70/30 split (same splitting approach)
splitting_len = int(len(x_data) * 0.7)
x_train = x_data[:splitting_len]
y_train = y_data[:splitting_len]
x_test  = x_data[splitting_len:]
y_test  = y_data[splitting_len:]

print("Sequence shapes -> x_train, y_train:", x_train.shape, y_train.shape)
print("x_test, y_test:", x_test.shape, y_test.shape)
print("Test samples:", x_test.shape[0])

# build model (exactly the same architecture you used)
model = Sequential()
model.add(Input(shape=(x_train.shape[1], 1)))
model.add(LSTM(128, return_sequences=True))
model.add(LSTM(64, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# train (same as your code)
history = model.fit(x_train, y_train, batch_size=1, epochs=5, verbose=1)


# predictions (scaled)
predictions_scaled = model.predict(x_test)

# inverse transform to price units
inv_predictions = scaler.inverse_transform(predictions_scaled)
inv_y_test = scaler.inverse_transform(y_test)

# metrics
rmse = np.sqrt(np.mean((inv_predictions - inv_y_test) ** 2))
mean_actual = np.mean(inv_y_test)
relative_error = (rmse / mean_actual) * 100

print(f"Test samples: {len(inv_y_test)}")
print(f"RMSE (price units) = {rmse:.6f}")
print(f"Relative error (%) = {relative_error:.2f}%")

# Prepare indexed series aligned with original dates for plotting
# test start index in original dataframe:
test_start_idx = window + splitting_len
dates = google_data.index

test_dates = dates[test_start_idx : test_start_idx + len(inv_y_test)]

# 1) Plot: Predicted vs Actual (test period only)
plt.figure(figsize=(12,5))
plt.plot(test_dates, inv_y_test.flatten(), label='Actual Close (test)', linewidth=1)
plt.plot(test_dates, inv_predictions.flatten(), label='Predicted Close (test)', linewidth=1)
plt.title(f"{stock} — Predicted vs Actual (Test) | RMSE={rmse:.4f}")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()

# 2) Plot: Whole series with test predictions appended (helpful for presentation)
plt.figure(figsize=(12,5))
plt.plot(dates, google_data['Close'].values, label='Historical Close', linewidth=1)
# overlay predictions onto the tail of the series
plt.plot(test_dates, inv_predictions.flatten(), label='Predicted Close (test)', color='orange', linewidth=1)
plt.title(f"{stock} — Historical Close with Test Predictions")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()