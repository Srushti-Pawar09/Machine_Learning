import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from fpdf import FPDF
import os

# --- 0) Create output folder ---
OUT = "naive_bayes_outputs"
os.makedirs(OUT, exist_ok=True)

# --- 1) Load datasets ---
train_data = pd.read_csv("train-data.csv")
test_data = pd.read_csv("test-data.csv")

print("Training Data:\n", train_data.head(), "\n")
print("Testing Data:\n", test_data.head(), "\n")

# --- 2) Encode categorical features ---
labelencoder = LabelEncoder()
# Use one encoder per column so encoding is consistent across train/test
for column in ["Outlook", "Temperature", "Humidity", "Wind", "Play"]:
    combined = pd.concat([train_data[column], test_data[column]])
    labelencoder.fit(combined)
    train_data[column] = labelencoder.transform(train_data[column])
    test_data[column] = labelencoder.transform(test_data[column])

# --- 3) Separate features and target ---
X_train = train_data.drop(columns=["Play"])
y_train = train_data["Play"]
X_test = test_data.drop(columns=["Play"])
y_test = test_data["Play"]

# --- 4) Train Naive Bayes model ---
model = GaussianNB()
model.fit(X_train, y_train)

# --- 5) Predictions ---
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# --- 6) Accuracy ---
train_acc = accuracy_score(y_train, y_pred_train)
test_acc = accuracy_score(y_test, y_pred_test)

print(f"Training Accuracy: {train_acc:.2f}")
print(f"Testing Accuracy: {test_acc:.2f}")

# --- 7) Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred_test)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No", "Yes"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Naive Bayes Classifier")
plt.savefig(os.path.join(OUT, "confusion_matrix.png"), bbox_inches="tight")
plt.close()

# --- 8) Save results to text file ---
with open(os.path.join(OUT, "results.txt"), "w") as f:
    f.write(f"Training Accuracy: {train_acc:.2f}\n")
    f.write(f"Testing Accuracy: {test_acc:.2f}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm))

# --- 9) Generate PDF Report ---
try:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Naive Bayes Classification Report", ln=True, align="C")

    pdf.set_font("Arial", "", 12)
    pdf.ln(10)
    pdf.cell(0, 10, f"Training Accuracy: {train_acc:.2f}", ln=True)
    pdf.cell(0, 10, f"Testing Accuracy: {test_acc:.2f}", ln=True)
    pdf.ln(10)
    pdf.cell(0, 10, "Confusion Matrix:", ln=True)
    pdf.image(os.path.join(OUT, "confusion_matrix.png"), x=30, y=70, w=150)

    pdf_out = os.path.join(OUT, "naive_bayes_report.pdf")
    pdf.output(pdf_out)
    print("PDF report saved as:", pdf_out)

except Exception as e:
    print("Could not create PDF:", e)

print("All outputs saved in folder:", OUT)
print("Files generated:", os.listdir(OUT))
