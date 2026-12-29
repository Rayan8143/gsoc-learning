# Session 04 — Part 1: Model Evaluation

## 1. Introduction

There is a significant difference between a model that works well on training data and one that actually makes good predictions on new data.

Before understanding how to know whether our model is good, we need to understand why it should be good.

We built a model to predict exam scores based on study hours, and it learned the equation:

```math
\hat{y} = 7.5 + 13x
```

What if it works beautifully on the training data but fails to make predictions for unknown inputs?

That is why we need **Model Evaluation**.

**Model Evaluation** is the process of measuring how well a trained machine-learning model performs, particularly on data that was not used to train it.

We need a model that works well not only on training data, but also applies its learned relationships to new situations.

---

## 2. Training Data vs Testing Data

### Training Data

The **training dataset** is the portion of data used by the model to learn its parameters.

During training:

- The model receives input features.
- It makes predictions.
- Its predictions are compared with the actual values.
- Its parameters are adjusted to minimise the loss.

This is where the model learns.

### Testing Data

The **testing dataset** is the data used to check how well the model performs on unseen examples.

- The model does not learn from the test data.
- It evaluates the model's ability to generalise to new observations.
- It should be kept separate from training so that test information does not influence the learning process.

The division of a dataset depends on its size, the problem and the amount of data available.

Common examples include:

- 80:20 — 80% training, 20% testing.
- 75:25 — 75% training, 25% testing.
- 70:30 — 70% training, 30% testing.

These are common choices, not fixed rules.

**Important:** We must split the data before fitting the model or fitting data-dependent preprocessing steps. Otherwise, information from the test set could leak into training.

### Validation Data

There is also **validation data**, which is used during model development to compare different models and tune hyperparameters.

For example, we might compare models trained with different learning rates, regularisation strengths or other hyperparameter settings.

- Training data is used to learn model parameters.
- Validation data is used to make development decisions.
- Testing data is reserved for final evaluation.

If the dataset is sufficiently large, it can be divided into these separate portions.

If the dataset is small, a single validation split can be unreliable because the result may depend heavily on which examples happen to be selected.

### K-Fold Cross-Validation

K-Fold Cross-Validation is useful when we want a more reliable estimate of model performance, especially when the dataset is relatively small.

The process is:

1. Divide the dataset into K portions, called *folds*.
2. Train on K-1 folds and validate on the remaining fold.
3. Repeat until each fold has been used once as the validation fold.
4. Calculate the average validation performance across the K runs.

For example, in 5-fold cross-validation, the model is trained and validated five times. Each fold is used for validation once.

**Note:** If a separate final test set is being used, keep it aside. Cross-validation is normally performed on the training portion for model selection; the final test set is used only after those choices are complete.

---

## 3. Evaluation Metrics

Some important regression evaluation metrics are:

1. **MAE** — Mean Absolute Error
2. **MSE** — Mean Squared Error
3. **RMSE** — Root Mean Squared Error
4. **R²** — Coefficient of Determination

We will use our earlier example.

### Example: Our earlier regression model

The model is:

```math
\hat{y} = 7.5 + 13x
```

| Hours studied (X) | Actual score (Y) | Predicted score | Error (Y − Ŷ) |
|---:|---:|---:|---:|
| 1 | 20 | 20.5 | -0.5 |
| 2 | 35 | 33.5 | +1.5 |
| 3 | 45 | 46.5 | -1.5 |
| 4 | 60 | 59.5 | +0.5 |

### 3.1 MAE — Mean Absolute Error

MAE measures the **average absolute difference** between actual and predicted values.

In other words: How far are the predictions from the actual values on average?

The formula is:

```math
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
```

For our example:

```math
MAE = \frac{0.5+1.5+1.5+0.5}{4}
```

```math
\boxed{MAE = 1}
```

The model's predictions differ from the actual scores by an average of 1 mark.

We use absolute values so that positive and negative errors do not cancel each other out.

### 3.2 MSE — Mean Squared Error

MSE measures the **average of the squared differences** between actual and predicted values.

The formula is:

```math
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
```

For our example:

```math
MSE = \frac{(-0.5)^2+(1.5)^2+(-1.5)^2+(0.5)^2}{4}
```

```math
MSE = \frac{0.25+2.25+2.25+0.25}{4}
```

```math
\boxed{MSE = 1.25}
```

MSE is more sensitive to large errors than MAE because the errors are squared.

**Unit:** If the target is measured in marks, MSE is measured in marks squared.

### 3.3 RMSE — Root Mean Squared Error

RMSE is the square root of MSE.

We use RMSE because MSE gives an answer in squared units. Taking the square root brings the result back to the original unit.

The formula is:

```math
RMSE = \sqrt{MSE}
```

Or:

```math
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
```

For our example:

```math
RMSE = \sqrt{1.25}
```

```math
\boxed{RMSE \approx 1.118}
```

RMSE is expressed in the same unit as the target variable, which makes it easier to interpret than MSE.

### 3.4 R² Score — Coefficient of Determination

Unlike the previous metrics, R² does not directly measure the size of prediction errors.

It answers:

**How much of the variation in the target values is explained by our model, compared with simply predicting the mean?**

The formula is:

```math
R^2 = 1-\frac{SS_{res}}{SS_{tot}}
```

Where:

- `SS_res` is the residual sum of squares.
- `SS_tot` is the total sum of squares.

**Residual Sum of Squares (SS_res)**

This is the squared prediction error summed over all observations.

```math
SS_{res} = \sum_{i=1}^{n}(y_i-\hat{y}_i)^2
```

From our example:

```math
SS_{res} = 5
```

**Total Sum of Squares (SS_tot)**

This represents the total variation of the actual target values around their mean.

```math
SS_{tot} = \sum_{i=1}^{n}(y_i-\bar{y})^2
```

First, calculate the mean of the actual scores:

```math
\bar{y} = \frac{20+35+45+60}{4}=40
```

Then:

```math
SS_{tot} = (20-40)^2+(35-40)^2+(45-40)^2+(60-40)^2
```

```math
SS_{tot} = 400+25+25+400=850
```

Now calculate R²:

```math
R^2 = 1-\frac{5}{850}
```

```math
\boxed{R^2 \approx 0.9941}
```

This means our model explains approximately **99.41% of the variation** in these observed exam scores, relative to predicting the mean.

#### Understanding R² values

- **R² = 1:** Perfect predictions on the evaluated observations.
- **R² = 0:** The model performs no better than the mean-only baseline, under the standard R² definition.
- **0 < R² < 1:** The model explains some of the variation.
- **R² < 0:** The model performs worse than the mean-only baseline on the evaluated data.

R² is **not prediction accuracy**. An R² of 0.9 does not mean that 90% of individual predictions are correct.

---

## 4. Comparing the Evaluation Metrics

| Metric | Our result | What it tells us |
|---|---:|---|
| MAE | 1 | Average absolute error is 1 mark |
| MSE | 1.25 | Average squared error is 1.25 marks² |
| RMSE | 1.118 | Root mean squared error is about 1.118 marks |
| R² | 0.9941 | About 99.41% of observed variation is explained |

General interpretation:

- Lower MAE usually indicates smaller average absolute errors.
- Lower MSE usually indicates smaller average squared errors.
- Lower RMSE usually indicates smaller errors in the target's original units.
- Higher R² usually indicates a better fit relative to the mean baseline.

These metrics should be compared on the same evaluation data and interpreted in the context of the problem.

**Important note about our example:** These four observations were used in our earlier regression calculation. We used them here to learn how to calculate the metrics manually. This is not an independent test-set evaluation, because the model was fitted using these same observations.

---

## Key Takeaways

- Model evaluation helps us measure how well a trained model performs.
- Training data is used to learn parameters.
- Validation data is used to compare models and tune hyperparameters.
- Testing data is reserved for final evaluation on unseen examples.
- Cross-validation helps us obtain a more stable validation estimate.
- MAE, MSE and RMSE measure prediction errors in different ways.
- R² compares the model with a mean-only baseline.
- Good training performance alone does not guarantee good performance on new data.
