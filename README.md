# Basic Linear Regression Model
My first linear regression project, built from scratch in Python without using pre-built ML model libraries (like `scikit-learn` for training). The goal was to understand the math behind fitting a line and implement gradient descent manually.

## Dataset
- **Source:** Single-feature synthetic dataset (`data.csv`) generated using Gemini for practice.
- **Structure:** 100 data points with one input feature (`x`) and one target value (`y`).

## How It Works
1. **Train-Test Split:** Split the data 80/20 (`random_state=42`) so the model is tested on unseen points.
2. **Model & Optimization:** Fitted a straight line ($y = mx + b$) by manually coding gradient descent (`learning rate = 0.001`, `15,000 epochs`) to minimize Mean Squared Error.
3. **Evaluation:** Checked predictions on the test set using **MAE**, **RMSE**, and an error scatter plot across `x_test`.

## Results (Test Set)
- **Slope ($m$):** ~`1.81`
- **Intercept ($b$):** ~`14.37`
- **MAE:** ~`2.10`
- **RMSE:** ~`2.76`

## Tech Stack
- Python
- Pandas
- Matplotlib (visualizing the regression line and prediction errors)
- Scikit-learn (used only for `train_test_split`)

## What I Learned
- How partial derivatives update slope ($m$) and intercept ($b$) step by step during gradient descent.
- Why learning rate and epoch count matter for convergence.
- How to evaluate a model properly on a separate test split rather than just training data.
