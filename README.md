# skillnexis-ml-week12

## Part A: House Price Prediction
**File:** `Housing__price_with_LinearRegression.ipynb`

**Objective:** Predict house prices using Linear Regression (Assignment 1 and Mini Project 2).

**Dataset:** `Housing-Dataset.csv` (545 records, 13 columns, no missing values)

**Steps:**
1. Loaded and explored the data
2. Converted yes/no columns to 1/0 and one-hot encoded furnishing status
3. Split the data into 80% training and 20% testing
4. Trained a Linear Regression model
5. Evaluated the model and plotted predicted vs actual prices
6. Examined the model coefficients

**Results:**

| Metric | Value |
|---|---|
| R² (train) | 0.686 |
| R² (test) | 0.653 |
| MAE | 970,043 |
| RMSE | 1,324,507 |

## Part B: Titanic Survival Prediction
**File:** `Titanic_survived_with_LogisticRegression.ipynb`

**Objective:** Predict passenger survival using Logistic Regression (Assignment 2).

**Dataset:** `Titanic-Dataset.csv` (891 records, 12 columns)

**Steps:**
1. Loaded the data and checked missing values
2. Selected 7 features and encoded Sex and Embarked
3. Split the data 80/20 with stratification
4. Filled missing Age and Embarked values using training data
5. Scaled the features and trained a Logistic Regression model
6. Evaluated it with accuracy, a classification report and a confusion matrix

**Results:**
- Accuracy: 80.4%
- Correct predictions: 144 out of 179
- Recall: 89% for deaths, 67% for survivors
- Sex, passenger class and age had the largest coefficients

## Tools Used
Python, Pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook
