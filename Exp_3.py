import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("C:\\Users\\Pawar\\Downloads\\salary_data.csv")
print(" Dataset Loaded Successfully\n")
print(df.head())

# If dataset has only 2 columns, create some extra features for demo
if 'Age' not in df.columns:
    np.random.seed(0)
    df['Age'] = np.random.randint(22, 45, size=len(df))
if 'EducationLevel' not in df.columns:
    df['EducationLevel'] = np.random.randint(1, 5, size=len(df))

print("\n📋 Columns in dataset:", df.columns.tolist())

# Define independent (X) and dependent (y) variables
X = df[['YearsExperience', 'Age', 'EducationLevel']]
y = df['Salary']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Display model coefficients and intercept
print("\n Intercept (b0):", round(model.intercept_, 2))
print("Coefficients (b1, b2, b3):", model.coef_)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\nMean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# Visualization: Actual vs Predicted
plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=y_pred, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.title("Actual vs Predicted Salary (Multiple Linear Regression)")
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.show()

# Visualization: Residual Distribution
residuals = y_test - y_pred
plt.figure(figsize=(7,5))
sns.histplot(residuals, kde=True, color='green')
plt.title("Residual (Error) Distribution")
plt.xlabel("Residual Error")
plt.ylabel("Frequency")
plt.show()
