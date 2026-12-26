# 03 — Gradient Descent

> These notes explain the concepts and worked calculations. The runnable Python implementation is kept separately in `implementations/linear-regression/gradient_descent.py`.

## 1. Why do we need Gradient Descent?

In the previous session, we learned how **Ordinary Least Squares (OLS)** can calculate the best slope and intercept directly for a simple linear regression model.

But what if we do not have a convenient formula for calculating a model's parameters? We can use **Gradient Descent**.

> Gradient Descent is an optimisation algorithm that repeatedly updates a model's parameters in the direction that reduces the loss function.

It starts with initial parameter values, measures how much error the model makes, and gradually adjusts the parameters to reduce that error.

The main process is:

1. Start with initial parameter values.
2. Generate predictions.
3. Measure prediction error using a loss function.
4. Calculate how the loss changes with each parameter.
5. Update the parameters.
6. Repeat until a stopping condition is reached.

## 2. Revisiting the linear regression model

For simple linear regression, we use:

```math
\hat{y} = b_0 + b_1x
```
Where:

- $x$ is the input feature.
- $\hat{y}$ is the predicted output.
- $b_0$ is the intercept.
- $b_1$ is the slope.

The slope and intercept are the model's **parameters**. During training, the model adjusts these values to improve its predictions.

For this lesson, we use Mean Squared Error (MSE) as our loss function:

```math
J(b_0,b_1) = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
```
Here, $n$ is the number of observations. Our objective is to find values of $b_0$ and $b_1$ that minimise this loss.

## 3. Why do we need derivatives?

A **derivative** tells us how quickly a function changes when its input changes.

In machine learning, we need derivatives to understand how changing a model's parameters affects its loss.

Our linear regression model has two parameters:

- Intercept ($b_0$)
- Slope ($b_1$)

Since the loss depends on both parameters, we use **partial derivatives**. A partial derivative measures how the loss changes with respect to one parameter while keeping the other parameter fixed.

The two partial derivatives are:

```math
\frac{\partial J}{\partial b_0}
\qquad\text{and}\qquad
\frac{\partial J}{\partial b_1}
```
Together, these partial derivatives form the **gradient** of the loss with respect to the model parameters.

For the MSE defined above, the derivatives are:

```math
\frac{\partial J}{\partial b_0}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
```
```math
\frac{\partial J}{\partial b_1}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)x_i
```
These expressions tell us how the loss changes when we adjust the intercept and slope.

**Note about the sign:** In this lesson, the gradient formulas use predicted minus actual ($\hat{y}-y$). A residual is often defined as actual minus predicted ($y-\hat{y}$). Both conventions are valid, but the signs in the derivative and update formulas must be consistent.

## 4. Understanding the Gradient Descent update rule

The general Gradient Descent update rule is:

```math
\theta_{\text{new}}
=
\theta_{\text{old}}
-
\alpha\frac{\partial J}{\partial\theta}
```
Where:

- $\theta$ represents a model parameter.
- $\alpha$ is the learning rate.
- $\frac{\partial J}{\partial\theta}$ is the derivative of the loss with respect to that parameter.
- The subtraction means that we move in the direction opposite to the gradient.

The gradient points in the direction of steepest increase in the loss. Moving in the opposite direction helps us reduce the loss.

For linear regression, we update the intercept and slope separately.

**Intercept update:**

```math
b_0
\leftarrow
b_0-\alpha\frac{\partial J}{\partial b_0}
```
**Slope update:**

```math
b_1
\leftarrow
b_1-\alpha\frac{\partial J}{\partial b_1}
```
We calculate both gradients using the current parameter values, then update both parameters.

## 5. Understanding the learning rate

The **learning rate** ($\alpha$) determines how large a step we take when updating the model parameters.

- **Learning rate too small:** Parameter updates are tiny, so training can take a long time.
- **Suitable learning rate:** Updates can move towards the minimum efficiently.
- **Learning rate too large:** Updates may overshoot the minimum, cause unstable behaviour, or make the loss diverge.

Some example learning rates are:

```math
0.1,\qquad 0.01,\qquad 0.001,\qquad 0.0001
```
These are examples, not universally correct values. The appropriate learning rate depends on the model, data and scale of the optimisation problem.

## 6. The idea behind Gradient Descent

Imagine standing on a hill and trying to reach the lowest point in a valley.

You cannot see the entire path, so you look at the slope where you are standing. You use that slope to decide which direction is downhill, take a step, and check again.

Gradient Descent follows a similar process:

- The loss function represents the surface we are trying to minimise.
- The current parameter values represent our current position.
- The gradient tells us the direction of steepest increase.
- The negative gradient indicates the direction of steepest decrease.
- The learning rate controls the size of each step.

We repeat these steps to move towards a minimum of the loss function.

## 7. Worked example: one Gradient Descent iteration

We will use the same dataset from the previous session:

| Input $x$ | Actual output $y$ |
|---:|---:|
| 1 | 20 |
| 2 | 35 |
| 3 | 45 |
| 4 | 60 |

Our model is:

```math
\hat{y}=b_0+b_1x
```
We start with:

```math
b_0=0,\qquad b_1=0
```
And choose the learning rate:

```math
\alpha=0.01
```
### Step 1 — Generate predictions

Since both initial parameters are zero:

```math
\hat{y}=0+0x=0
```
Therefore, the model predicts zero for every observation.

| $x$ | Actual $y$ | Predicted $\hat{y}$ | $\hat{y}-y$ |
|---:|---:|---:|---:|
| 1 | 20 | 0 | -20 |
| 2 | 35 | 0 | -35 |
| 3 | 45 | 0 | -45 |
| 4 | 60 | 0 | -60 |

### Step 2 — Calculate the gradient for the intercept

We use:

```math
\frac{\partial J}{\partial b_0}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
```
Substituting the values:

```math
\frac{\partial J}{\partial b_0}
=
\frac{2}{4}(-20-35-45-60)
```
```math
=
\frac{1}{2}(-160)
```
```math
\boxed{\frac{\partial J}{\partial b_0}=-80}
```
### Step 3 — Calculate the gradient for the slope

We use:

```math
\frac{\partial J}{\partial b_1}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)x_i
```
Substituting the values:

```math
\begin{aligned}
\frac{\partial J}{\partial b_1}
&=
\frac{2}{4}[(-20)(1)+(-35)(2)\\
&\qquad+(-45)(3)+(-60)(4)]\\
&=
\frac{1}{2}(-465)\\
&=
\boxed{-232.5}
\end{aligned}
```
### Step 4 — Update the intercept

The update rule is:

```math
b_0
\leftarrow
b_0-\alpha\frac{\partial J}{\partial b_0}
```
Substituting:

```math
b_0=0-(0.01)(-80)
```
```math
\boxed{b_0=0.8}
```
### Step 5 — Update the slope

The update rule is:

```math
b_1
\leftarrow
b_1-\alpha\frac{\partial J}{\partial b_1}
```
Substituting:

```math
b_1=0-(0.01)(-232.5)
```
```math
\boxed{b_1=2.325}
```
### Result after the first iteration

Our updated model is:

```math
\boxed{\hat{y}=0.8+2.325x}
```
This is only the first update. The model has not reached the final parameters yet.

### Step 6 — Repeat the process

We now use the updated parameters to generate new predictions.

Then we:

1. Calculate the new prediction errors.
2. Calculate the gradients again.
3. Update the intercept and slope.
4. Repeat the process.

With a suitable learning rate and enough iterations, the parameters approach:

```math
b_0\approx7.5,\qquad b_1\approx13
```
These are the same least-squares values obtained using Ordinary Least Squares for this dataset.

## 8. Iteration vs Epoch

These two terms are related, but they do not mean exactly the same thing.

- **Iteration:** One parameter-update step.
- **Epoch:** One complete pass through the training dataset.

In **batch Gradient Descent**, the entire training dataset is used to calculate the gradients before one update. Therefore, one epoch usually contains one iteration.

In **mini-batch Gradient Descent**, the dataset is divided into smaller batches. The model updates its parameters after each batch, so one epoch contains several iterations.

## 9. Ordinary Least Squares vs Gradient Descent

Both approaches can find parameters that minimise the squared error for linear regression, but they use different methods.

| Ordinary Least Squares | Gradient Descent |
|---|---|
| Uses an analytical mathematical solution. | Uses repeated parameter updates. |
| Does not require a learning rate. | Requires a learning rate. |
| Can calculate the least-squares solution directly when the required solution is well-defined. | Approaches a solution through iterations. |
| Useful for many ordinary linear-regression problems. | Also useful as an optimisation approach for much larger and more complex models. |

The important connection is that Gradient Descent is not limited to linear regression. Similar optimisation ideas are used when training neural networks and other machine-learning models.

## 10. Key takeaways

- Gradient Descent is an optimisation algorithm used to minimise a model's loss.
- Derivatives help us understand how the loss changes when parameters change.
- Partial derivatives measure the change with respect to individual parameters.
- The gradient points towards steepest increase, so Gradient Descent updates parameters in the opposite direction.
- The learning rate controls the size of each parameter update.
- Training repeats prediction, gradient calculation and parameter updates.
- Ordinary Least Squares and Gradient Descent can reach the same least-squares solution for this linear-regression example, but use different approaches.

## 11. Questions to explore

- Why does subtracting the gradient reduce the loss?
- What happens if the learning rate is too large or too small?
- How do we decide when Gradient Descent should stop?
- What is the difference between batch, stochastic and mini-batch Gradient Descent?
- How is Gradient Descent used to train a neural network?

## 12. Practical implementation

The runnable NumPy implementation for this lesson is maintained separately:

[`implementations/linear-regression/gradient_descent.py`](../implementations/linear-regression/gradient_descent.py)

The implementation follows the same steps shown in the worked example: initialise parameters, generate predictions, calculate gradients, update parameters and repeat. See the Python file for the actual code and experiments with different learning rates.
