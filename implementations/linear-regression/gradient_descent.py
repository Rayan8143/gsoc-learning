import numpy as np

# Training data
X = np.array([1, 2, 3, 4], dtype=float)
y = np.array([20, 35, 45, 60], dtype=float)

# Initialize parameters
b0 = 0.0
b1 = 0.0

# Hyperparameters
learning_rate = 0.01
epochs = 20000

n = len(X)

# Gradient Descent
for epoch in range(epochs):

    # Generate predictions
    y_pred = b0 + b1 * X

    # Calculate errors
    errors = y_pred - y

    # Calculate gradients
    db0 = (2 / n) * np.sum(errors)
    db1 = (2 / n) * np.sum(errors * X)

    # Update parameters
    b0 = b0 - learning_rate * db0
    b1 = b1 - learning_rate * db1

# Final predictions
predictions = b0 + b1 * X

# Calculate final MSE
mse = np.mean((predictions - y) ** 2)

print("Final intercept:", b0)
print("Final slope:", b1)
print("Predictions:", predictions)
print("MSE:", mse)
