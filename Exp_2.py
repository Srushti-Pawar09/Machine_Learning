# Importing required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Loading the dataset
df = pd.read_csv("C:\\Users\\Pawar\\Downloads\\salary_data.csv")
print("Dataset Loaded Successfully\n")
print(df.head())

# Check column names
print("\nColumns available:", df.columns.tolist())

# Visualizing dataset
plt.figure(figsize=(8,5))
sns.scatterplot(x='YearsExperience', y='Salary', data=df, color='blue')
plt.title("Scatter Plot – Salary vs Years of Experience")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.show()

# Splitting data into Train and Test sets
X = df[['YearsExperience']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# Creating and training the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predicting on test data
y_pred = model.predict(X_test)

# Displaying model parameters
print(f"\n Intercept (a): {model.intercept_:.2f}")
print(f"Coefficient (b): {model.coef_[0]:.2f}")

# Regression equation
print(f"\nEquation of Regression Line: Salary = {model.intercept_:.2f} + ({model.coef_[0]:.2f} × YearsExperience)")

# Model Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\nMean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# Visualizing Regression Line
plt.figure(figsize=(8,5))
sns.scatterplot(x='YearsExperience', y='Salary', data=df, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
plt.title("Linear Regression – Salary vs Experience")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.show()

# Predicting for new value (e.g., 6 years of experience)
new_exp = pd.DataFrame({'YearsExperience': [6]})
predicted_salary = model.predict(new_exp)[0]
print(f"\n💡 Predicted Salary for 6 years of experience = ₹{predicted_salary:.2f}")
