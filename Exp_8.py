import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# --- Step 1: Load your dataset ---
# Change this filename as per your dataset
data = pd.read_csv("C:\\Users\\Pawar\\Downloads\\titanic.csv")
print("Dataset preview:\n", data.head(), "\n")

# --- Step 2: Encode non-numeric columns ---
labelencoder = LabelEncoder()
for col in data.columns:
    if data[col].dtype == "object":
        data[col] = labelencoder.fit_transform(data[col].astype(str))

# --- Step 3: Select target column ---
# Change this to your actual target column name
target_column = "Survived"  # Example: titanic dataset
if target_column not in data.columns:
    target_column = data.columns[-1]  # fallback to last column

X = data.drop(columns=[target_column])
y = data[target_column]

# --- Step 4: Data Preprocessing ---
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# --- Step 5: Define Models ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
}

# --- Step 6: Train & Evaluate ---
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, average='macro')
    results.append([name, acc, prec, rec])

# --- Step 7: Display Results ---
df_results = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall"])
print("\n📊 Model Comparison Results:\n")
print(df_results)

# --- Step 8: Visualization ---
plt.figure(figsize=(9, 5))
bar_width = 0.25
r1 = np.arange(len(df_results))
r2 = [x + bar_width for x in r1]
r3 = [x + bar_width for x in r2]

plt.bar(r1, df_results["Accuracy"], color='skyblue', width=bar_width, edgecolor='grey', label='Accuracy')
plt.bar(r2, df_results["Precision"], color='lightgreen', width=bar_width, edgecolor='grey', label='Precision')
plt.bar(r3, df_results["Recall"], color='salmon', width=bar_width, edgecolor='grey', label='Recall')

plt.xlabel('Models', fontweight='bold')
plt.ylabel('Score')
plt.title('Comparison of Classification Algorithms')
plt.xticks([r + bar_width for r in range(len(df_results))], df_results["Model"], rotation=30)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
