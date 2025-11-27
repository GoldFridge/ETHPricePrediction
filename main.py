import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping



df = pd.read_csv("data/ETH_1min.csv")

df = df[["Unix Timestamp", "Open", "High", "Low", "Close", "Volume"]]

scaler = MinMaxScaler()
scaled = scaler.fit_transform(df)



def create_dataset(data, lookback=30):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback][3])
    return np.array(X), np.array(y)

lookback = 30
X, y = create_dataset(scaled, lookback)

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]


model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, X.shape[2])),
    LSTM(32),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')


es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=50,
    batch_size=32,
    callbacks=[es]
)


pred = model.predict(X_test)

close_index = 3

true_test = np.zeros((len(pred), scaled.shape[1]))
true_test[:, close_index] = pred[:, 0]
predicted_close = scaler.inverse_transform(true_test)[:, close_index]

