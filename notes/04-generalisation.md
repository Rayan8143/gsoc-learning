# Session 04 — Part 2: Generalisation

## 1. What is Generalisation?

Consider two students preparing for an examination.

- **Student A** memorises every question from a practice paper but fails to answer different questions in the actual examination.
- **Student B** understands the concepts and applies them to different problems.

Obviously, Student B has learned more effectively.

This is similar to what we want from a machine-learning model.

**Generalisation** is the ability of a trained model to perform well on previously unseen data.

A model should learn useful patterns rather than simply memorise its training examples.

That is why we evaluate a model using data that was not used to train it.

A model generalises well when the relationships it has learned remain useful for new observations from the same underlying problem or data distribution.

### Why is Generalisation important?

The purpose of machine learning is not just to reproduce answers for data the model has already seen.

We usually want to use the trained model to make predictions about future or unknown inputs.

For example, a model trained on past student records should be able to make useful predictions for students whose records were not included in the training data.

Good generalisation means that the model has learned patterns that are useful beyond its training examples.

### Generalisation Gap

The **generalisation gap** describes the difference between a model's performance on training data and its performance on unseen evaluation data.

For a regression problem, we can compare training error and test error:

- A small gap with low training and test error is generally a good sign.
- A large gap, with very low training error and much higher test error, can indicate overfitting.
- A small gap with high error on both datasets can indicate underfitting.

The gap is a useful clue, but it should be interpreted along with the actual error values.

### What helps a model generalise?

- Representative training data: The training examples should reflect the kinds of cases the model will encounter.
- Sufficient data: More useful and varied examples can help the model learn more reliable patterns.
- Relevant features: Features should contain useful information about the target.
- Suitable model complexity: The model should be complex enough to learn the relationship without fitting random noise.
- Proper validation: Validation helps us make model-development decisions without repeatedly using the final test set.
- Regularisation: Regularisation can discourage unnecessarily complex models.

**Good generalisation means better performance on new, unseen data from the problem we want to solve.**

A model is not guaranteed to perform well on data from a completely different distribution. For example, a model trained on records from one population may perform poorly on a very different population. This is called a distribution shift and is a separate challenge.

---

## 2. Underfitting and Overfitting

### 2.1 Underfitting

Underfitting occurs when a model is too simple to capture the underlying patterns in the training data.

For example, we may try to fit a straight line to data that follows a complicated curved relationship.

The model may not have enough capacity to represent the relationship properly.

**Characteristics:**

- High training error.
- High testing error.
- Fails to capture important patterns.
- Often associated with high bias.

**Possible solutions:**

- Choose a more suitable model.
- Add relevant features.
- Reduce excessive regularisation.
- Train the model appropriately.
- Check whether the features contain enough useful information.

### 2.2 Overfitting

Overfitting occurs when a model learns the training data too closely, including noise or accidental patterns.

Imagine memorising every answer from a practice paper instead of understanding the concepts.

The model performs very well on training data but poorly on unseen data.

**Characteristics:**

- Very low training error.
- Significantly higher testing error.
- Fails to generalise well.
- Often associated with high variance.

**Possible solutions:**

- Collect more representative training data.
- Use regularisation.
- Use cross-validation during model development.
- Reduce unnecessary model complexity.
- Use early stopping when appropriate.
- Remove irrelevant or misleading features.

### 2.3 Comparing Underfitting, Good Fit and Overfitting

| Model | Training error | Testing error |
|---|---|---|
| Underfitting | High | High |
| Good fit | Low | Low |
| Overfitting | Very low | High |

This means training error alone does not tell us whether a model is good or bad. We must also examine its performance on unseen data.

---

## 3. Bias-Variance Tradeoff

Bias and variance are two sources of model error that help us understand underfitting and overfitting.

### Bias

**Bias** is error caused by assumptions that are too restrictive or too simplistic.

A model with high bias may fail to capture important patterns.

- High bias is commonly associated with underfitting.
- The model may perform poorly on both training and test data.

### Variance

**Variance** describes how sensitive a model is to changes in its training data.

A model with high variance may learn small details or noise from its training examples.

- High variance is commonly associated with overfitting.
- The model may perform very well on training data but poorly on test data.

### The Tradeoff

We want a balance:

- Too much bias: The model is too simple and underfits.
- Too much variance: The model is too sensitive and overfits.
- A suitable balance: The model captures useful patterns and generalises better.

The **bias-variance tradeoff** is the idea of balancing model simplicity and flexibility so that the model performs well on unseen data.

---

## 4. Data Leakage

Data leakage happens when information that would not legitimately be available during model training influences the training or evaluation process.

This can make the model appear to perform better than it actually would on new data.

For example, suppose we calculate the mean and standard deviation of the entire dataset before splitting it into training and test sets. The preprocessing has now used information from the test set.

That is a form of data leakage.

Other examples include:

- Including information from the target variable in the input features.
- Using future information to predict past events.
- Choosing model settings repeatedly based on test-set results.
- Allowing test data to influence preprocessing.

### How do we prevent Data Leakage?

1. Split the dataset into training and testing portions first.
2. Fit preprocessing operations using training data only.
3. Use the fitted preprocessing to transform training and test data.
4. Use validation data for model selection and hyperparameter tuning.
5. Keep the final test set separate until final evaluation.

Scikit-learn pipelines can help keep preprocessing and model training together, reducing the chance of accidental leakage.

**Special case:** For time-series problems, data should generally be split in chronological order. Randomly mixing past and future observations can allow future information to influence predictions about the past.

---

## 5. Connecting Generalisation to Deep Learning

Generalisation is especially important in deep learning.

A neural network can contain thousands, millions or even more parameters. A large network may fit its training data extremely well, but that does not automatically mean it will perform well on unseen examples.

The same concepts apply:

- Training data is used to update network weights.
- Validation data helps tune hyperparameters and monitor training.
- Test data is used for final evaluation.
- Overfitting can occur when a network learns training examples too closely.
- Techniques such as regularisation, dropout and early stopping can help reduce overfitting.

We will study these techniques when we begin neural networks and deep learning.

---

## Key Takeaways

- Generalisation is the ability to perform well on unseen data.
- A model should learn useful patterns rather than memorise training examples.
- The generalisation gap compares training performance with unseen-data performance.
- Underfitting occurs when a model is too simple to capture the underlying patterns.
- Overfitting occurs when a model learns the training data too closely.
- High bias is commonly associated with underfitting.
- High variance is commonly associated with overfitting.
- The bias-variance tradeoff is about finding a suitable balance.
- Data leakage can make evaluation results misleading.
- Good evaluation and generalisation are essential for reliable machine-learning and deep-learning systems.

## Questions to Explore

- How can we identify overfitting by looking at training and validation loss?
- How does regularisation reduce overfitting?
- What is the difference between L1 and L2 regularisation?
- How does dropout work in neural networks?
- What happens when the distribution of new data differs from the training data?
