import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)
from fpdf import FPDF
import os

# --- 0) Create output folder ---
OUT = "svm_outputs_titanic"
os.makedirs(OUT, exist_ok=True)

# --- 1) Load Titanic dataset ---
df = pd.read_csv("C:\\Users\\Pawar\\Downloads\\titanic.csv")

# Keep useful features (you can add/remove based on your file)
useful_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Survived']
df = df[useful_cols].dropna()

# Convert categorical to numeric
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

X = df.drop('Survived', axis=1)
y = df['Survived']

print("Dataset shape:", X.shape)
print("Classes:", np.unique(y))

# --- 2) Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# --- 3) Feature scaling ---
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# --- 4) Grid search for best SVM (linear & RBF kernels) ---
param_grid = [
    {"kernel": ["linear"], "C": [0.1, 1, 10]},
    {"kernel": ["rbf"], "C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1, 1]},
]

svc = svm.SVC(probability=True)
grid = GridSearchCV(svc, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train_s, y_train)
best = grid.best_estimator_

print("Best params:", grid.best_params_)
print("CV best score:", grid.best_score_)

# --- 5) Evaluate on test set ---
y_pred = best.predict(X_test_s)
y_proba = best.predict_proba(X_test_s)[:, 1]
report = classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived'])
cm = confusion_matrix(y_test, y_pred)

# Save classification report to file
with open(os.path.join(OUT, "classification_report.txt"), "w") as f:
    f.write("Best params: " + str(grid.best_params_) + "\n\n")
    f.write(report)

print("\nClassification report:\n", report)

# --- 6) Confusion matrix plot ---
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Survived', 'Survived'])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax)
plt.title("Confusion Matrix - SVM (Titanic)")
plt.savefig(os.path.join(OUT, "confusion_matrix.png"), bbox_inches="tight")
plt.close(fig)

# --- 7) ROC curve and AUC ---
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", lw=1, label="Random Guess")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve - SVM (Titanic)")
ax.legend(loc="lower right")
plt.savefig(os.path.join(OUT, "roc_curve.png"), bbox_inches="tight")
plt.close(fig)

# --- 8) Optional: Visualize first 2 features ---
fig, ax = plt.subplots(figsize=(6, 5))
X2 = X_test_s[:, :2]
colors = ["red" if label == 0 else "blue" for label in y_test]
ax.scatter(X2[:, 0], X2[:, 1], c=colors, alpha=0.6, label="Test points")

if hasattr(best, "support_vectors_"):
    sv = best.support_vectors_[:, :2]
    ax.scatter(sv[:, 0], sv[:, 1], s=80, facecolors="none", edgecolors="k", label="Support Vectors")

ax.set_xlabel("Feature 1 (scaled)")
ax.set_ylabel("Feature 2 (scaled)")
ax.set_title("2D Visualization (first 2 features) - Support Vectors (Titanic)")
ax.legend()
plt.savefig(os.path.join(OUT, "support_vectors_plot.png"), bbox_inches="tight")
plt.close(fig)

# --- 9) Save results summary ---
with open(os.path.join(OUT, "results_summary.txt"), "w") as f:
    f.write("Best params: " + str(grid.best_params_) + "\n")
    f.write("CV best score: " + str(grid.best_score_) + "\n")
    f.write("Test set AUC: " + str(roc_auc) + "\n")
    f.write("\nClassification report:\n")
    f.write(report)

print("Saved outputs to folder:", OUT)
print("Files saved:", os.listdir(OUT))

# --- 10) Combine plots into one PDF ---
try:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    image_files = ["confusion_matrix.png", "roc_curve.png", "support_vectors_plot.png"]

    for img in image_files:
        path = os.path.join(OUT, img)
        if os.path.exists(path):
            pdf.add_page()
            pdf.image(path, x=15, y=20, w=180)

    pdf_out = os.path.join(OUT, "svm_results_titanic.pdf")
    pdf.output(pdf_out)
    print("Combined PDF saved as:", pdf_out)

except Exception as e:
    print("Could not create PDF automatically:", e)
