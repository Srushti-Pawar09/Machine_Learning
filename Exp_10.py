# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Step 1: Load Dataset
data = pd.read_csv("C:\\Users\\Pawar\\Downloads\\salary_data.csv")
print("Dataset Preview:")
print(data.head())

# Step 2: Separate features (X) and target (y)
X = data[['YearsExperience']].values
y = data['Salary'].values

# Step 3: Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 5: Build Neural Network Model
model = Sequential([
    Dense(16, activation='relu', input_shape=(1,)),
    Dense(8, activation='relu'),
    Dense(1)  # Output layer for regression (no activation)
])

# Step 6: Compile Model
model.compile(optimizer=Adam(learning_rate=0.01), loss='mse', metrics=['mae'])

# Step 7: Train Model
history = model.fit(X_train, y_train, epochs=100, validation_data=(X_test, y_test), verbose=0)

# Step 8: Evaluate Model
loss, mae = model.evaluate(X_test, y_test)
print(f"\nTest Mean Absolute Error: {mae:.2f}")

# Step 9: Plot Training & Validation Loss
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='red')
plt.title('Neural Network Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error')
plt.legend()
plt.grid(True)
plt.show()

# Step 10: Predictions and Visualization
y_pred = model.predict(X_test)
plt.figure(figsize=(7,5))
plt.scatter(X_test, y_test, color='blue', label='Actual Salary')
plt.scatter(X_test, y_pred, color='red', label='Predicted Salary')
plt.title("Actual vs Predicted Salary")
plt.xlabel("Years of Experience (Standardized)")
plt.ylabel("Salary")
plt.legend()
plt.grid(True)
plt.show()
