
# Deep Learning Practical Viva Notes

# Practical 3: Boston Housing Price Prediction using DNN

## What is Deep Learning?
Deep Learning is a subset of Machine Learning that uses neural networks with multiple hidden layers to automatically learn patterns from data.

## What is a Neural Network?
A Neural Network is a computational model inspired by the human brain consisting of interconnected neurons.

## Why is Boston Housing a Regression Problem?
Because the output is a continuous numerical value (house price).

## What is Regression?
Regression predicts continuous values.

Example:
House Price = 24.5

## What is DNN?
DNN (Deep Neural Network) is a neural network containing multiple hidden layers.

## Why Normalize Data?
Normalization improves:
- convergence
- training stability
- performance

Different features have different ranges.

## Normalization Formula
z = (x - μ) / σ

## What is a Dense Layer?
Fully connected neural network layer.

## Why use ReLU Activation?
f(x) = max(0,x)

Advantages:
- fast computation
- avoids vanishing gradient
- introduces non-linearity

## Why Dense(1) in Output Layer?
Because regression predicts one continuous value.

## Why No Activation Function in Output Layer?
Regression requires unrestricted numerical output.

## What is an Optimizer?
Algorithm used to update weights during training.

## Why Use Adam Optimizer?
- adaptive learning rate
- faster convergence
- efficient performance

## What is Loss Function?
Measures prediction error.

## Why Use MSE Loss?
MSE = (1/n) * Σ(y - ŷ)^2

Used for regression tasks.

## What is MAE?
MAE = (1/n) * Σ|y - ŷ|

Mean Absolute Error measures average prediction error.

## What is Epoch?
One complete pass through training dataset.

## What is Batch Size?
Number of samples processed together during training.

## What is Overfitting?
Model memorizes training data and performs poorly on unseen data.

## How to Reduce Overfitting?
- Dropout
- Early stopping
- Regularization
- More training data

---

# Practical 4: IMDB Sentiment Analysis using DNN

## What is Sentiment Analysis?
Process of identifying emotional tone from text.

## Why is IMDB a Binary Classification Problem?
Because output has only two classes:
- Positive
- Negative

## What is Binary Classification?
Classification with two output classes.

## What is NLP?
NLP (Natural Language Processing) enables computers to process human language.

## What is Tokenization?
Converting words into numerical tokens.

Example:
good → 12
movie → 45

## What is Vocabulary?
Collection of unique words used by the model.

## Why Use num_words=10000?
Limits vocabulary to top 10,000 frequent words.

## What is Padding?
Padding makes all sequences equal length.

## Why Use maxlen=200?
Limits review length to 200 words.

## What is Embedding Layer?
Embedding converts words into dense vector representations.

## Why are Embeddings Better than One-Hot Encoding?

| One-Hot Encoding | Embedding |
|---|---|
| Sparse vectors | Dense vectors |
| No semantic meaning | Captures semantic meaning |

## What is GlobalAveragePooling1D?
Reduces sequence dimensions by averaging features.

## Why Use Sigmoid Activation?
σ(x) = 1 / (1 + e^-x)

Outputs probability between 0 and 1.

## What is Binary Cross Entropy?
Binary classification loss function.

## Why Use Accuracy Metric?
Measures percentage of correct predictions.

## What is Overfitting?
Good training performance but poor testing performance.

---

# Practical 5: Fashion MNIST using CNN

## What is CNN?
CNN (Convolutional Neural Network) is a neural network specialized for image processing.

## Why CNN Better for Images?
CNN captures spatial patterns efficiently using filters.

## What is Fashion MNIST?
Dataset containing:
- 28×28 grayscale clothing images
- 10 classes

## What is Convolution?
Process of applying filters to extract image features.

## What is a Filter/Kernel?
Small matrix used to scan image.

## What is a Feature Map?
Output produced after convolution.

## Why Use ReLU Activation?
f(x) = max(0,x)

## What is Pooling?
Dimensionality reduction operation.

## Why Use MaxPooling?
Keeps important features while reducing computation.

## What is Flatten Layer?
Converts 2D feature maps into 1D vector.

## Why Flatten Needed?
Dense layers require 1D input.

## What is Softmax Activation?
Converts outputs into probability distribution for multiple classes.

## Why Use Softmax?
Because Fashion MNIST has multiple classes.

## Why Normalize Images?
Normalization improves:
- convergence
- stability
- training speed

## Why Divide by 255?
Converts pixel values into range 0 to 1.

## Difference Between Sigmoid and Softmax

| Sigmoid | Softmax |
|---|---|
| Binary classification | Multi-class classification |
| Independent probability | Probability distribution |

## What is Backpropagation?
Process of updating weights using gradients.

## What is Gradient Descent?
Optimization algorithm used to minimize loss.

## What are Weights?
Learnable parameters of neural network.

## What is Accuracy?
Percentage of correct predictions.

---

# Final Comparison Table

| Practical | Problem Type | Output Activation | Loss Function |
|---|---|---|---|
| Boston Housing | Regression | None | MSE |
| IMDB | Binary Classification | Sigmoid | Binary Crossentropy |
| Fashion MNIST | Multi-class Classification | Softmax | Sparse Categorical Crossentropy |

---

# Rapid Fire Viva Questions

| Question | Answer |
|---|---|
| What is epoch? | One full pass through dataset |
| What is batch size? | Number of samples processed together |
| What is optimizer? | Algorithm that updates weights |
| Why use ReLU? | Fast and avoids vanishing gradients |
| What is overfitting? | Good training, poor testing performance |
| What is deep learning? | Neural networks with multiple layers |
| What is activation function? | Introduces non-linearity |
| What is training? | Learning from data |
| What is testing? | Evaluating on unseen data |
