# ============================================================
# Fashion MNIST Classification using CNN
# ============================================================

# -----------------------------
# Import Required Libraries
# -----------------------------

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Load Fashion MNIST Dataset
# -----------------------------

# Dataset contains 28x28 grayscale images of clothing items
# Training data = 60,000 images
# Testing data = 10,000 images

fashion_mnist = keras.datasets.fashion_mnist

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# -----------------------------
# Display Dataset Shape
# -----------------------------

print("Training Data Shape:", x_train.shape)
print("Testing Data Shape:", x_test.shape)

# -----------------------------
# Normalize the Image Data
# -----------------------------

# Pixel values range from 0 to 255
# Dividing by 255 converts values to range [0,1]
# This improves training stability and convergence

x_train = x_train / 255.0
x_test = x_test / 255.0

# -----------------------------
# Reshape Data for CNN
# -----------------------------

# CNN expects input shape:
# (height, width, channels)

# Since Fashion MNIST images are grayscale,
# channel size = 1

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# -----------------------------
# Define Class Names
# -----------------------------

class_names = [
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot'
]

# -----------------------------
# Display Sample Image
# -----------------------------

plt.imshow(x_train[0].reshape(28, 28), cmap='gray')
plt.title(class_names[y_train[0]])
plt.show()

# -----------------------------
# Build CNN Model
# -----------------------------

model = keras.Sequential([

    # First Convolution Layer
    # 32 filters of size 3x3
    # ReLU activation function
    layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(28,28,1)
    ),

    # Max Pooling Layer
    # Reduces dimensions
    layers.MaxPooling2D((2,2)),

    # Second Convolution Layer
    layers.Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    # Second Pooling Layer
    layers.MaxPooling2D((2,2)),

    # Flatten converts 2D data to 1D
    layers.Flatten(),

    # Fully Connected Dense Layer
    layers.Dense(
        64,
        activation='relu'
    ),

    # Output Layer
    # 10 neurons because dataset has 10 classes
    # Softmax gives probability distribution
    layers.Dense(
        10,
        activation='softmax'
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

    # Optimizer used for updating weights
    optimizer='adam',

    # Loss function for multi-class classification
    loss='sparse_categorical_crossentropy',

    # Evaluation metric
    metrics=['accuracy']
)

# -----------------------------
# Train the Model
# -----------------------------

history = model.fit(

    x_train,
    y_train,

    # Number of complete passes through dataset
    epochs=10,

    # Validation data used to evaluate performance
    validation_data=(x_test, y_test)
)

# -----------------------------
# Evaluate the Model
# -----------------------------

test_loss, test_acc = model.evaluate(x_test, y_test)

print("\nTest Accuracy:", test_acc)

# -----------------------------
# Make Predictions
# -----------------------------

predictions = model.predict(x_test)

# Predicted class index
predicted_label = np.argmax(predictions[0])

print("\nPredicted Class:", class_names[predicted_label])

print("Actual Class:", class_names[y_test[0]])

# -----------------------------
# Display Predicted Image
# -----------------------------

plt.imshow(x_test[0].reshape(28,28), cmap='gray')

plt.title(
    f"Predicted: {class_names[predicted_label]}\n"
    f"Actual: {class_names[y_test[0]]}"
)

plt.show()

# ============================================================
# End of Program
# ============================================================


# -----------------------------
# Plot Training and Validation Loss
# -----------------------------

plt.plot(history.history['loss'], label='Training Loss')

plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title("Loss vs Epochs")

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.legend()

plt.show()

# -----------------------------
# Plot Training and Validation Accuracy
# -----------------------------

plt.plot(history.history['accuracy'], label='Training Accuracy')

plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title("Accuracy vs Epochs")

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.legend()

plt.show()

# ============================================================
# End of Program
# ============================================================
