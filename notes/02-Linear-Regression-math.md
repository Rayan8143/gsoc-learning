# 02 — Mathematics Behind Linear Regression

We have datasets and patterns that help a computer learn relationships. But how do we represent those relationships mathematically?

## 1. Representing a Relationship with a Straight Line

For a **simple linear regression model**, we assume that a straight line can represent the relationship between the input and the output.

The model is given by:

$$
\hat{y} = b_0 + b_1x
$$

Where:

- $\hat{y}$ is the predicted output.
- $x$ is the input.
- $b_0$ is the intercept.
- $b_1$ is the slope.

The slope and intercept are the model's **parameters**.

### Slope ($b_1$)

The slope tells us how much the predicted output changes when the input increases by one unit.

### Intercept ($b_0$)

The intercept tells us the predicted output when the input is zero.

## 2. Residuals

A **residual** is the difference between an actual observed value and the value predicted by the model.

$$
e_i = y_i - \hat{y}_i
$$

Where:

- $y_i$ is the actual output.
- $\hat{y}_i$ is the predicted output.
- $e_i$ is the residual.

Not all data can be represented perfectly by a straight line. Many factors can influence the relationship. Therefore, we try to find a line that fits the data as well as possible by minimising the prediction errors.

One way to do this is the **Least Squares Method**.

## 3. Least Squares Method

In this method, we calculate the sum of the squares of all residuals. The model parameters are chosen to make this value as small as possible.

### Sum of Squared Errors (SSE)

SSE is the sum of all squared residuals:

$$
SSE = \sum_{i=1}^{n} e_i^2
   = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

### Mean Squared Error (MSE)

MSE is the average of the squared residuals:

$$
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

## 4. Two Approaches to the Optimization Problem

There are two approaches to finding suitable slope and intercept values that minimise the error:

1. **Ordinary Least Squares (OLS):** Gives an analytical solution for the regression parameters.
2. **Gradient Descent:** Iteratively updates the parameters to reduce the error.

Both approaches can be used to find the slope and intercept that minimise the sum of squared errors for the linear regression model.

## 5. Finding the Regression Line Manually

Consider the following dataset:

| Input ($X$) | Output ($Y$) |
|---:|---:|
| 1 | 20 |
| 2 | 35 |
| 3 | 45 |
| 4 | 60 |

For simple linear regression, the slope and intercept can be calculated using these formulas:

### Slope

$$
b_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}
{\sum_{i=1}^{n}(x_i - \bar{x})^2}
$$

### Intercept

$$
b_0 = \bar{y} - b_1\bar{x}
$$

Here:

- $\bar{x}$ is the mean of the input values.
- $\bar{y}$ is the mean of the output values.

### Step A — Calculate the means

Mean of the input values:

$$
\bar{x} = \frac{1+2+3+4}{4} = 2.5
$$

Mean of the output values:

$$
\bar{y} = \frac{20+35+45+60}{4} = 40
$$

### Step B — Calculate the slope

| $X$ | $Y$ | $X-\bar{x}$ | $Y-\bar{y}$ | $(X-\bar{x})(Y-\bar{y})$ | $(X-\bar{x})^2$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 20 | -1.5 | -20 | 30 | 2.25 |
| 2 | 35 | -0.5 | -5 | 2.5 | 0.25 |
| 3 | 45 | 0.5 | 5 | 2.5 | 0.25 |
| 4 | 60 | 1.5 | 20 | 30 | 2.25 |
| **Sum** | | | | **65** | **5** |

Substitute the sums into the slope formula:

$$
b_1 = \frac{65}{5} = 13
$$

Therefore, the slope is **13**.

### Step C — Calculate the intercept

$$
\begin{aligned}
b_0 &= \bar{y} - b_1\bar{x} \\
    &= 40 - (13)(2.5) \\
    &= 7.5
\end{aligned}
$$

Therefore, the intercept is **7.5**.

### Step D — Write the regression equation and calculate predictions

Substituting the slope and intercept into the linear regression equation gives:

$$
\boxed{\hat{y} = 7.5 + 13x}
$$

Use this equation to calculate the predicted outputs:

| Input ($X$) | Actual output ($Y$) | Predicted output ($\hat{Y}$) | Residual ($Y-\hat{Y}$) |
|---:|---:|---:|---:|
| 1 | 20 | 20.5 | -0.5 |
| 2 | 35 | 33.5 | 1.5 |
| 3 | 45 | 46.5 | -1.5 |
| 4 | 60 | 59.5 | 0.5 |

### Step E — Calculate SSE

Square each residual and add the results:

$$
\begin{aligned}
SSE &= (-0.5)^2 + (1.5)^2 + (-1.5)^2 + (0.5)^2 \\
    &= 0.25 + 2.25 + 2.25 + 0.25 \\
    &= 5
\end{aligned}
$$

Therefore:

$$
\boxed{SSE = 5}
$$

This completes the manual calculation of the regression line and its sum of squared errors for the given dataset.

## 6. Key Takeaways

- Simple linear regression represents the relationship between one input and an output using a straight line.
- The slope tells us how much the predicted output changes for a one-unit increase in the input.
- The intercept is the predicted output when the input is zero.
- A residual is the difference between an actual value and its predicted value.
- SSE is the sum of squared residuals, while MSE is their average.
- Ordinary Least Squares gives an analytical solution; Gradient Descent updates parameters iteratively.

## 7. Questions to Explore

- Why do we square the residuals instead of simply adding them?
- How does Ordinary Least Squares obtain the slope and intercept?
- How does Gradient Descent decide which direction to update the parameters?
- What happens when the data does not follow a linear relationship?


## Practical Implementation

The mathematical concepts discussed in this lesson
were implemented using Python and NumPy.

[View Linear Regression Implementation](../implementations/linear-regression/linear_regression_numpy.py)
