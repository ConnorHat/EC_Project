import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
import plotly.graph_objects as go


def fetch_stock_data(tickers, start_date, end_date):
    data = {}
    for ticker in tickers:
        stock_data = yf.download(ticker, start=start_date, end=end_date)
        data[ticker] = stock_data['Close']
    return data


def prepare_data(data):
    df = pd.DataFrame(data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)
    return scaled_data, scaler


def create_dataset(data, sequence_length):
    X, Y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length, :])
        Y.append(data[i + sequence_length, :])
    return np.array(X), np.array(Y)


def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(50))
    model.add(Dense(input_shape[1]))
    model.compile(loss='mean_squared_error', optimizer='adam')
    return model


def train_model(model, X_train, Y_train, epochs, batch_size):
    history = model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size, verbose=1)
    return history


def predict_portfolio(model, X_test, scaler):
    predicted_values = model.predict(X_test)
    unscaled_predictions = scaler.inverse_transform(predicted_values)
    portfolio_value = np.sum(unscaled_predictions, axis=1)
    return portfolio_value


def plot_results(actual_portfolio, predicted_portfolio, date_range):
    fig = go.Figure()

    fig.add_trace(go.Scatter(x=date_range, y=actual_portfolio, name='Actual Portfolio Value',
                             line=dict(color='blue')))

    fig.add_trace(go.Scatter(x=date_range, y=predicted_portfolio, name='Predicted Portfolio Value',
                             line=dict(color='red')))

    fig.update_layout(title='Portfolio Value Prediction',
                      xaxis_title='Date',
                      yaxis_title='Portfolio Value',
                      hovermode='x')

    fig.show()


def plot_mse_history(history):
    mse_history = history.history['loss']
    epochs = list(range(1, len(mse_history) + 1))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=mse_history, mode='lines', name='MSE'))

    fig.update_layout(title='MSE Error History',
                      xaxis_title='Epoch',
                      yaxis_title='MSE',
                      hovermode='x')

    fig.show()


def initialize(tickers, start_date, end_date):
    data = fetch_stock_data(tickers, start_date, end_date)
    date_range = data[tickers[0]].index  # Get the date index from the first ticker
    scaled_data, scaler = prepare_data(data)
    return scaled_data, scaler, date_range


def main(scaled_data, scaler, date_range, sequence_length, train_ratio, batch_size, epochs):
    X, Y = create_dataset(scaled_data, sequence_length)

    train_size = int(len(X) * train_ratio)
    X_train, Y_train = X[:train_size], Y[:train_size]
    X_test, Y_test = X[train_size:], Y[train_size:]

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_model(input_shape)
    history = train_model(model, X_train, Y_train, epochs, batch_size)

    predicted_portfolio = predict_portfolio(model, X_test, scaler)
    actual_portfolio = np.sum(scaler.inverse_transform(Y_test), axis=1)

    test_date_range = date_range[-len(actual_portfolio):]  # Get the date range for the test data
    # plot_results(actual_portfolio, predicted_portfolio, test_date_range)
    # plot_mse_history(history)

    mse = history.history['loss'][-1]
    return mse, actual_portfolio, predicted_portfolio, test_date_range, history


if __name__ == "__main__":
    epochs = 2
    sequence_length = 60
    batch_size = 32
    train_ratio = 0.8

    tickers = [
        "MSFT", "JNJ", "PG", "JPM", "XOM",
        "KO", "AMZN", "HD", "VZ", "INTC",
        "MCD", "BA", "DIS", "NKE", "GS",
        "PFE", "CAT", "CVX", "MMM", "V",
        "WMT", "GE", "T", "MRK", "AAPL"
    ]

    start_date = '2015-01-01'
    end_date = '2023-04-09'

    scaled_data, scaler, date_range = initialize(tickers, start_date, end_date)
    mse, a, b, c, d = main(scaled_data, scaler, date_range, sequence_length, train_ratio, batch_size, epochs)
    print(f"Mean Squared Error = {mse}")

