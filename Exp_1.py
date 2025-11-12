import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, Normalizer
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
df = pd.read_csv("C:\\Users\\Pawar\\Downloads\\Worldwide Travel Cities Dataset (Ratings and Climate).csv")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

print("Original Numeric Columns:")
print(numeric_cols, "\n")

df_numeric = df[numeric_cols]
print(" Original Data (first 5 rows):\n", df_numeric.head(), "\n")

# --------------------------------------------------
# Apply Normalization Techniques
# --------------------------------------------------
scaler_minmax = MinMaxScaler()
df_minmax = pd.DataFrame(scaler_minmax.fit_transform(df_numeric), columns=numeric_cols)

scaler_std = StandardScaler()
df_std = pd.DataFrame(scaler_std.fit_transform(df_numeric), columns=numeric_cols)

# Decimal Scaling
df_decimal = df_numeric / (10 ** np.ceil(np.log10(df_numeric.abs().max())))

# Log Transform (safe for negative values)
df_log = df_numeric.apply(lambda x: np.log1p(x - x.min() + 1) if (x <= 0).any() else np.log1p(x))

# Unit Vector Normalization
scaler_unit = Normalizer(norm='l2')
df_unit = pd.DataFrame(scaler_unit.fit_transform(df_numeric), columns=numeric_cols)

# --------------------------------------------------
# Save All Normalized CSVs
# --------------------------------------------------
save_path = "normalization_results"
os.makedirs(save_path, exist_ok=True)

df_numeric.to_csv(f"{save_path}/original_data.csv", index=False)
df_minmax.to_csv(f"{save_path}/minmax_normalized.csv", index=False)
df_std.to_csv(f"{save_path}/zscore_standardized.csv", index=False)
df_decimal.to_csv(f"{save_path}/decimal_scaled.csv", index=False)
df_log.to_csv(f"{save_path}/log_transformed.csv", index=False)
df_unit.to_csv(f"{save_path}/unit_vector_normalized.csv", index=False)
print(" CSV files saved in 'normalization_results' folder.\n")

# --------------------------------------------------
# Display Sample Outputs
# --------------------------------------------------
print("🔹 Min-Max Normalized:\n", df_minmax.head(), "\n")
print("🔹 Z-score Standardized:\n", df_std.head(), "\n")
print("🔹 Decimal Scaled:\n", df_decimal.head(), "\n")
print("🔹 Log Transformed:\n", df_log.head(), "\n")
print("🔹 Unit Vector Normalized:\n", df_unit.head(), "\n")

# --------------------------------------------------
# Visual Comparison (Example Feature)
# --------------------------------------------------
feature = numeric_cols[0]  # First numeric feature, e.g., latitude
plt.figure(figsize=(12,5))
sns.histplot(df_numeric[feature], kde=True, color="skyblue", label="Original")
sns.histplot(df_minmax[feature], kde=True, color="orange", label="Min-Max Normalized")
plt.title(f"Comparison: Original vs Min-Max Normalized ({feature})")
plt.legend()
plt.show()

# --------------------------------------------------
# Combined Visualization for All Methods (Example Feature)
# --------------------------------------------------
plt.figure(figsize=(10,6))
sns.kdeplot(df_numeric[feature], label='Original')
sns.kdeplot(df_std[feature], label='Z-score Standardized')
sns.kdeplot(df_log[feature], label='Log Transformed')
sns.kdeplot(df_decimal[feature], label='Decimal Scaled')
sns.kdeplot(df_unit[feature], label='Unit Vector Normalized')
sns.kdeplot(df_minmax[feature], label='Min-Max Normalized')
plt.title(f"{feature} Distribution Across Different Normalization Techniques")
plt.xlabel(f"{feature} Value")
plt.legend()
plt.show()
