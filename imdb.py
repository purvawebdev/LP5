# ============================================================
# IMDB Movie Review Sentiment Classification using DNN
# ============================================================

# -----------------------------
# Import Required Libraries
# -----------------------------

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Load IMDB Dataset
# -----------------------------

# num_words = 10000 means
# only top 10,000 most frequent words are used

from tensorflow.keras.datasets import imdb

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=10000)

# -----------------------------
# Display Dataset Information
# -----------------------------

print("Training Samples:", len(x_train))
print("Testing Samples:", len(x_test))

# -----------------------------
# Pad Sequences
# -----------------------------

# Reviews have different lengths
# Neural networks require equal input size

# maxlen = 200 means
# each review will contain maximum 200 words

x_train = pad_sequences(x_train, maxlen=200)
x_test = pad_sequences(x_test, maxlen=200)

# -----------------------------
# Build Deep Neural Network Model
# -----------------------------

model = keras.Sequential([

    # Embedding Layer
    # Converts words into dense vectors

    layers.Embedding(

        input_dim=10000,   # Vocabulary size
        output_dim=16,     # Vector dimension
        input_length=200   # Review length
    ),

    # Reduces sequence dimensions
    layers.GlobalAveragePooling1D(),

    # Hidden Dense Layer
    layers.Dense(
        16,
        activation='relu'
    ),

    # Output Layer
    # Sigmoid used for binary classification

    layers.Dense(
        1,
        activation='sigmoid'
    )
])

# -----------------------------
# Display Model Summary
# -----------------------------

model.summary()

# -----------------------------
# Compile the Model
# -----------------------------

model.compile(

    # Optimizer
    optimizer='adam',

    # Loss function for binary classification
    loss='binary_crossentropy',

    # Evaluation metric
    metrics=['accuracy']
)

# -----------------------------
# Train the Model
# -----------------------------

history = model.fit(

    x_train,
    y_train,

    # Number of epochs
    epochs=10,

    # Batch size
    batch_size=512,

    # Validation data
    validation_split=0.2
)

# -----------------------------
# Evaluate the Model
# -----------------------------

loss, accuracy = model.evaluate(x_test, y_test)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy)

# -----------------------------
# Make Predictions
# -----------------------------

predictions = model.predict(x_test)

# Convert probability to binary class
predicted_label = 1 if predictions[0] > 0.5 else 0

# Display result
if predicted_label == 1:
    print("\nPredicted Sentiment: Positive")
else:
    print("\nPredicted Sentiment: Negative")

# Actual label
if y_test[0] == 1:
    print("Actual Sentiment: Positive")
else:
    print("Actual Sentiment: Negative")

# -----------------------------
# Plot Accuracy Graph
# -----------------------------

plt.plot(history.history['accuracy'], label='Training Accuracy')

plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")

plt.legend()

plt.show()

# ============================================================
# End of Program
# ============================================================
