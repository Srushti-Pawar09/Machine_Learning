# Titanic Logistic Regression Example

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    ConfusionMatrixDisplay, classification_report
)

# 1) Load Titanic dataset
df = pd.read_csv("C:\\Users\\Pawar\\Downloads\\titanic.csv")

# Check available columns
print("Columns in dataset:\n", df.columns)

# --- Basic cleaning ---
# Keep only useful columns (you can modify as needed)
useful_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Survived']
df = df[useful_cols]

# Drop rows with missing values
df = df.dropna()

# Encode 'Sex' column
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Split features and target
X = df.drop('Survived', axis=1)
y = df['Survived']

# 2) Quick EDA
print("\nDataset shape:", df.shape)
print("\nClass distribution:\n", y.value_counts())
print("\nFirst 5 rows:\n", df.head())

# 3) Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4) Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5) Logistic Regression with hyperparameter tuning
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l2'],
    'solver': ['lbfgs']
}

lr = LogisticRegression(max_iter=10000, random_state=42)
clf = GridSearchCV(lr, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
clf.fit(X_train_scaled, y_train)
best_model = clf.best_estimator_

print("\nBest parameters:", clf.best_params_)

# 6) Predictions and metrics
y_pred = best_model.predict(X_test_scaled)
y_prob = best_model.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("\nTest metrics:")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"AUC: {auc:.4f}")
print("\nClassification report:\n", classification_report(y_test, y_pred))

# 7) Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Survived', 'Survived'])
disp.plot()
plt.title("Confusion Matrix - Titanic")
plt.tight_layout()
plt.savefig("confusion_matrix_titanic.png")
plt.close()

# 8) ROC curve plot
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure()
plt.plot(fpr, tpr, label="ROC Curve")
plt.plot([0, 1], [0, 1], linestyle='--', label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve (AUC = {auc:.4f})")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve_titanic.png")
plt.close()

# 9) Coefficients (interpretation)
coeff_df = pd.DataFrame({
    'feature': X.columns,
    'coefficient': best_model.coef_.flatten()
}).sort_values(by='coefficient', key=lambda s: s.abs(), ascending=False)

print("\nTop coefficients (most influential features):\n", coeff_df)

# 10) Save model and scaler
os.makedirs('artifacts', exist_ok=True)
joblib.dump(best_model, 'artifacts/titanic_logistic_model.pkl')
joblib.dump(scaler, 'artifacts/titanic_scaler.pkl')
print("\nSaved model and scaler to artifacts/")
