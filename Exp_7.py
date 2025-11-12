import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# --- 1) Load your dataset ---
data = pd.read_csv("C:\\Users\\Pawar\\Downloads\\Travel details dataset.csv")
print("Dataset preview:\n", data.head(), "\n")
print("Shape:", data.shape)

# --- 2) Handle categorical data ---
labelencoder = LabelEncoder()
for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = labelencoder.fit_transform(data[column])

# --- 3) Separate features and target ---
# Change the target column name according to your dataset
target_column = "Travel_Type"  # Example: replace with actual target name
if target_column not in data.columns:
    target_column = data.columns[-1]  # fallback: use last column

X = data.drop(columns=[target_column])
y = data[target_column]

# --- 4) Split the dataset ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# --- 5) Train Random Forest Model ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# --- 6) Predictions ---
y_pred = rf.predict(X_test)

# --- 7) Evaluation ---
print("\n✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# --- 8) Feature Importance Plot ---
importances = rf.feature_importances_
feature_names = X.columns

plt.figure(figsize=(8, 5))
plt.barh(feature_names, importances, color='teal')
plt.xlabel("Feature Importance Score")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
