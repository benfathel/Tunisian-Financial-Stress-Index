import pandas as pd
import numpy as np

def clean_numeric(val):
    if pd.isna(val) or val == '':
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return val
    # Remove any non-numeric characters except decimal point and negative sign
    cleaned = ''.join(c for c in str(val).replace(',', '') if c.isdigit() or c in '.-')
    try:
        # Handle cases like '5.963.3' by taking the first decimal point
        if cleaned.count('.') > 1:
            parts = cleaned.split('.')
            cleaned = f"{parts[0]}.{''.join(parts[1:])}"
        return float(cleaned) if cleaned else np.nan
    except (ValueError, TypeError):
        return np.nan

# Load raw dataset
df = pd.read_csv("Merged_Data.csv")

# Clean all numeric columns
for col in df.columns:
    if col != 'Date':
        df[col] = df[col].apply(clean_numeric)

# Convert Date to datetime and set as index
df['Date'] = pd.to_datetime(df['Date'])
df.set_index("Date", inplace=True)

# === Define transformations ===
df_transformed = pd.DataFrame(index=df.index)

# 1. CPI → Compute Inflation (MoM % change)
df_transformed["Inflation (%)"] = 100 * df["CPI"].pct_change()

# 2. Exchange Rate → Already have % change; keep it
df_transformed["Exchange Rate Change %"] = df["Exchange Rate Change %"]

# 3. Money Market Interest Rate → First Difference
df_transformed["Δ Money Market Rate"] = df["Money Market Interest Rate"].diff()

# 4. Interbank Rate → First Difference
df_transformed["Δ Interbank Rate"] = df["Interbank Exchange Rate"].diff()

# 5. Tunindex → Use % Change (stationary)
df_transformed["Tunindex Change %"] = df["TunindexChange %"]

# 6. Unemployment Rate → Smoothed using centered moving average (window = 3)
df_transformed["Smoothed Unemployment"] = df["Unemployment Rate (%)"].rolling(window=3, center=True, min_periods=1).mean()

# 7. Log transformations for positive-valued series
for col in ["Exports (Mill-Dinars)", "Import (Mill-Dinars)", "Trade Balance (Mill-Dinars)", "Tunindex"]:
    if col in df.columns and (df[col] > 0).all():
        df_transformed[f"log_{col.replace(' ', '_').lower()}"] = np.log(df[col])

# Drop any rows with all NaN values
df_transformed = df_transformed.dropna(how='all')

# Save the transformed data
df_transformed.to_csv("Transformed_Financial_Data.csv")
print("Transformed data saved to: Transformed_Financial_Data.csv")

# Drop rows with any NaN (due to differencing)
df_transformed.dropna(inplace=True)

# Save transformed dataset
df_transformed.to_csv("Transformed_Stationary_Data.csv")
print("✅ Transformed dataset saved to 'Transformed_Stationary_Data.csv'")

# Quick preview
print("\nPreview of transformed data:\n")
print(df_transformed.head())
