# House Price Prediction Using Machine Learning

## 1. Project Overview

This project focuses on predicting house prices using machine learning techniques. It uses property-related information as input and estimates the expected selling price of a house. Two machine learning algorithms, Linear Regression and Random Forest Regressor, are used and compared.

## 2. Problem Statement

House prices depend on several factors, such as the quality of the property, living area, number of rooms, garage capacity and construction year. The objective of this project is to develop a machine learning model that uses these features to estimate house prices.

## 3. Dataset Description

The project uses a house price dataset containing 1,460 records and 81 columns.

- Target variable: SalePrice
- Dataset file: train.csv
- Number of records: 1,460
- Original columns: 81

## 4. Features Used

The following eight features are selected for prediction:

1. OverallQual
2. GrLivArea
3. GarageCars
4. TotalBsmtSF
5. 1stFlrSF
6. FullBath
7. YearBuilt
8. TotRmsAbvGrd

## 5. Machine Learning Algorithms

Two regression algorithms are implemented:

- Linear Regression
- Random Forest Regressor

The models are trained using an 80:20 train-test split with random_state=42.

## 6. Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 25123.51 | 39608.48 | 0.7955 |
| Random Forest | 19007.07 | 28799.79 | 0.8919 |

Random Forest achieved better evaluation results than Linear Regression on the selected test data.

## 7. Website and Application

A web application is developed using Streamlit. Users can enter property details and obtain an estimated house price.

The application also includes model analytics, feature importance and what-if comparisons.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Jupyter Notebook

## 9. How to Run the Project

Install the required libraries:

    pip install streamlit pandas numpy scikit-learn matplotlib

Run the application:

    streamlit run app.py

Make sure the model files and app.py are present in the project directory.

## 10. Team Members

- Student 1: AYUSHI
- Student 2: SANKALP
- Student 3: KABEER
