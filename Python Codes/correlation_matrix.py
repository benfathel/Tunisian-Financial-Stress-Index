import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def clean_percentage(value):
    """Convert percentage string to float"""
    if isinstance(value, str) and '%' in value:
        return float(value.strip('%'))
    return value

# Load your dataset
df = pd.read_csv('Merged_Data.csv', parse_dates=['Date'])
df.set_index('Date', inplace=True)

# Clean percentage columns
for col in df.columns:
    if df[col].dtype == 'object':  # Check if column contains strings
        df[col] = df[col].apply(clean_percentage)

# Convert all columns to numeric, coercing errors to NaN
df = df.apply(pd.to_numeric, errors='coerce')

# Compute correlation matrix
corr_matrix = df.corr()

# Display correlation matrix as a heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Matrix (Raw Variables)")
plt.tight_layout()
plt.show()
