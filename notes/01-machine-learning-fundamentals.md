# 01 MACHINE LEARNING
  In this section we are going to start learning the fundamentals of Machine Learning.
  These are my early attempts to be consistent and regular in learning new things and kind of build my knowledge around how an AI works.


*To the ones seeing this- 
  I really hope these notes kind of help you in anything although the sole reason I created these was to record everything as I learn and kind of make myself familiar with github so yeah hahah*
---

 Machine Learning: It is a field of AI in which systems learn patterns from data to make predictions or decisions rather than relying entirely on explicitly programmed rules\
 \
   Types in Machine Learning:  
   1. Supervised Learning
   2. Unsupervised Learning
   3. Reinforcement Learning

 In supervised learning, we provide data and correct answers\
   it predicts by making a relationship between the dataset and answers.

 In unsupervised learning, we provide data without predefined answers\
   it discovers hidden patterns or structures within it.

 In reinforcement learning, it interacts with environment and receives rewards or penalties based on its actions and learns which actions lead to better outcomes.

## HOW DO MODELS LEARN?
  I'll be focusing on Supervised Learning for now.\
  It has two methods, Regression and Classification.

Regression predicts numerical values by making estimates based on given data values.\
Classification predicts categories and assigns each data value to a specific category.

---
Computer learns the relationship... but how??

each dataset has 4 keywords,
1. Features : input variables which are used to make predictions. They can be multiple.
2. Target : what we want our model to predict.
3. Model : the relationship we want it to learn. (in linear regression, we look for a straight line.)
4. Parameters : the adjustible variables in the model. (for linear regression we have slope, intercept, etc..,)
\
So.. How does it learn?

Training data is given --> Model generates predictions --> error calculation --> updates parameters (to minimise the error) --> Repeat until stopping condition is reached.

---
# LOSS FUNCTION

A loss function measures how incorrect a model's prediction is.
It converts prediction errors into numerical values and the training algorithm minimises it.

a commonly used method is MSE (Mean Square Error)

But how does it adjust its parameters?

Gradient Descent comes into the picture, it is an optimisation algorithm that uses *gradients* to determine how to adjust model paramters to reduce the loss.

  
