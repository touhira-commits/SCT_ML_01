House Price Prediction using Linear Regression
Project Overview

This project implements a Linear Regression model to predict house prices based on:

Square Footage (GrLivArea)
Number of Bedrooms (BedroomAbvGr)
Number of Bathrooms (FullBath)

The dataset used is the House Prices: Advanced Regression Techniques dataset from Kaggle.

Dataset

The project uses the following files:

train.csv – Training dataset containing house features and sale prices.
test.csv – Test dataset containing house features without sale prices.
sample_submission.csv – Sample submission format.
Technologies Used
Python
Pandas
Scikit-learn
NumPy
Features Used
Feature	Description
GrLivArea	Above-ground living area (square feet)
BedroomAbvGr	Number of bedrooms above ground
FullBath	Number of full bathrooms
Target Variable
SalePrice – The sale price of the house.
Model

A Linear Regression model was trained using the selected features to predict house prices.

Regression Equation

SalePrice = 52261.75 + 104.03 × GrLivArea − 26655.17 × BedroomAbvGr + 30014.32 × FullBath

Model Performance
Metric	Value
R² Score	0.6341
Mean Squared Error (MSE)	2,806,426,667.25
Project Workflow
Load the training dataset.
Select relevant features.
Split the dataset into training and testing sets.
Train a Linear Regression model.
Evaluate model performance.
Predict house prices for unseen data.
Generate submission file for Kaggle.
Code
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

train = pd.read_csv("train.csv")

X = train[["GrLivArea", "BedroomAbvGr", "FullBath"]]
y = train["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
Generating Submission File
test = pd.read_csv("test.csv")

X_test_final = test[["GrLivArea", "BedroomAbvGr", "FullBath"]]

predictions = model.predict(X_test_final)

submission = pd.DataFrame({
    "Id": test["Id"],
    "SalePrice": predictions
})

submission.to_csv("submission.csv", index=False)
Results

The model successfully predicts house prices using square footage, bedrooms, and bathrooms. The generated submission.csv follows the Kaggle competition format and can be uploaded directly for evaluation.

Author

Touhira Shaik