import numpy as np

# Dataset
X = np.array([1, 2, 3, 4], dtype=float)
y = np.array([20, 35, 45, 60], dtype=float)

# Calculate means
x_mean = np.mean(X)
y_mean = np.mean(y)

# Calculate slope
numerator = np.sum((X - x_mean) * (y - y_mean))
denominator = np.sum((X - x_mean) ** 2)

slope = numerator / denominator

# Calculate intercept
intercept = y_mean - slope * x_mean

# Generate predictions
predictions = intercept + slope * X

# Calculate residuals
residuals = y - predictions

# Calculate errors
SSE = np.sum(residuals ** 2)
MSE = SSE / len(y)

print("Slope:", slope)
print("Intercept:", intercept)
print("Predictions:", predictions)
print("Residuals:", residuals)
print("SSE:", SSE)
print("MSE:", MSE)
