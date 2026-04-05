import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
import streamlit as st

def preprocess_data(data, look_back=60):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data.reshape(-1, 1))

    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i - look_back:i, 0])
        y.append(scaled_data[i, 0])

    X, y = np.array(X), np.array(y)
    # Scikit-Learn MLP needs 2D input (samples, features), so no reshape to 3D here
    return X, y, scaler

def build_model(epochs=10):
    """
    Using an MLPRegressor instead of LSTM for native compatibility with newer Python versions
    that lack stable TensorFlow releases. It still acts as a powerful deep neural network.
    """
    model = MLPRegressor(
        hidden_layer_sizes=(100, 50), 
        activation='relu',
        solver='adam',
        max_iter=epochs,
        batch_size=32,
        random_state=42
    )
    return model