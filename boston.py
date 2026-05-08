# ============================================================
# Boston Housing Price Prediction using Deep Neural Network
# ============================================================

# -----------------------------
# Import Required Libraries
# -----------------------------

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Load Boston Housing Dataset
# -----------------------------

# Dataset contains information about houses
# such as crime rate, number of rooms, tax etc.

# Target variable = house price

from tensorflow.keras.datasets import boston_housing

(x_train, y_train), (x_test, y_test) = boston_housing.load_data()

# -----------------------------
# Display Dataset Shape
# -----------------------------

print("Training Data Shape:", x_train.shape)
print("Testing Data Shape:", x_test.shape)

# -----------------------------
# Normalize the Data
# -----------------------------

# Normalization improves training performance
# Formula:
# (value - mean) / standard deviation

mean = x_train.mean(axis=0)
std = x_train.std(axis=0)

x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# -----------------------------
# Build Deep Neural Network Model
# -----------------------------

model = keras.Sequential([

    # First Hidden Layer
    # 64 neurons with ReLU activation
    layers.Dense(
        64,
        activation='relu',
        input_shape=(x_train.shape[1],)
    ),

    # Second Hidden Layer
    layers.Dense(
        64,
        activation='relu'
    ),

    # Output Layer
    # Single neuron because output is one numerical value
    layers.Dense(1)
])

# -----------------------------
# Display Model Summary
# -----------------------------

model.summary()

# -----------------------------
# Compile the Model
# -----------------------------

model.compile(

    # Optimizer used to update weights
    optimizer='adam',

    # Loss function for regression
    loss='mse',

    # Mean Absolute Error metric
    metrics=['mae']
)

# -----------------------------
# Train the Model
# -----------------------------

history = model.fit(

    x_train,
    y_train,

    # Number of epochs
    epochs=100,

    # Number of samples processed together
    batch_size=16,

    # 20% data used for validation
    validation_split=0.2
)

# -----------------------------
# Evaluate the Model
# -----------------------------

loss, mae = model.evaluate(x_test, y_test)

print("\nTest Loss:", loss)
print("Mean Absolute Error:", mae)

# -----------------------------
# Predict House Prices
# -----------------------------

predictions = model.predict(x_test)

# Display first prediction
print("\nPredicted House Price:", predictions[0][0])

# Actual value
print("Actual House Price:", y_test[0])

# -----------------------------
# Plot Training and Validation Loss
# -----------------------------

plt.plot(history.history['loss'], label='Training Loss')

plt.plot(history.history['val_loss'], label='Validation Loss')

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.legend()

plt.show()

# ============================================================
# End of Program
# ============================================================
