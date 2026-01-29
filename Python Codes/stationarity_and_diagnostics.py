import os
import re
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from scipy.stats import skew, kurtosis, jarque_bera
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.api import OLS, add_constant
import matplotlib.pyplot as plt
import seaborn as sns

def split_concatenated_values(value):
    """Split concatenated numeric values."""
    if pd.isna(value) or not isinstance(value, str):
        return [value]
    
    # Handle percentage values
    if '%' in value:
        # Split on percentage signs and clean each part
        parts = []
        for part in value.split('%'):
            # Extract numbers with optional decimal and minus sign
            numbers = re.findall(r'-?\d+\.?\d*', part)
            parts.extend(numbers)
        return parts
    else:
        # For non-percentage numbers, split on patterns like '123.4567.89' -> ['123.45', '67.89']
        # This regex looks for decimal numbers with optional minus sign
        return re.findall(r'-?\d+\.?\d*', str(value))

def clean_csv_file(input_file, output_file):
    """Process the CSV file to split concatenated values."""
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    # Get header
    header = lines[0].strip().split(',')
    data = {col: [] for col in header}
    
    # Process each line
    for line in lines[1:]:
        values = line.strip().split(',')
        for i, (col, val) in enumerate(zip(header, values)):
            if i < len(values):
                data[col].append(val)
            else:
                data[col].append('')
    
    # Create a new DataFrame with split values
    new_data = {col: [] for col in header}
    
    # Process each column
    for col in header:
        for val in data[col]:
            split_vals = split_concatenated_values(val)
            if not split_vals:
                new_data[col].append(np.nan)
            else:
                # Take the first value if multiple values are concatenated
                try:
                    new_data[col].append(float(split_vals[0]))
                except (ValueError, IndexError):
                    new_data[col].append(np.nan)
    
    # Create and save the cleaned DataFrame
    df_cleaned = pd.DataFrame(new_data)
    df_cleaned.to_csv(output_file, index=False)
    return df_cleaned

# Clean the CSV file first
input_file = "Merged_Data.csv"
output_file = "Merged_Data_Cleaned.csv"

# First, check if we need to clean the file
if not os.path.exists(output_file):
    df = clean_csv_file(input_file, output_file)

# Now load the cleaned data with proper types
df = pd.read_csv(output_file)

# Convert all columns except 'Date' to numeric
date_col = None
if 'Date' in df.columns:
    date_col = pd.to_datetime(df['Date'], errors='coerce')
    df = df.drop(columns=['Date'])

# Convert all remaining columns to numeric, coercing errors to NaN
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Add Date back if it existed
if date_col is not None:
    df['Date'] = date_col
    df = df.dropna(subset=['Date'])  # Drop rows with invalid dates
    df = df.set_index('Date')

# Forward fill any remaining missing values
df = df.ffill().dropna(how='all')

results = []

for col in df.columns:
    if col == 'Date':  # Skip the Date column
        continue
        
    series = df[col].dropna()
    try:
        mean = series.mean()
        std = series.std()
        min_val = series.min()
        max_val = series.max()
        skew_val = skew(series)
        kurt_val = kurtosis(series)
        jb_p = jarque_bera(series)[1]
        normal = "✅" if jb_p > 0.05 else "❌"
        
        results.append([col, mean, std, min_val, max_val, skew_val, kurt_val, jb_p, normal])
    except Exception as e:
        print(f"Error processing column {col}: {str(e)}")

# Create a summary DataFrame
summary_df = pd.DataFrame(results, columns=[
    "Variable", "Mean", "Std. Dev.", "Min", "Max", "Skew", "Kurtosis", "JB p-value", "Normal?"
])

# Round for display and export if needed
summary_df_rounded = summary_df.round(3)
print(summary_df_rounded)

def clean_numeric(val):
    if pd.isna(val):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return val
    # Remove any non-numeric characters except decimal point and negative sign
    cleaned = ''.join(c for c in str(val) if c.isdigit() or c in '.-')
    try:
        # Handle cases like '5.963.3' by taking the first decimal point
        if cleaned.count('.') > 1:
            parts = cleaned.split('.')
            cleaned = f"{parts[0]}.{''.join(parts[1:])}"
        return float(cleaned)
    except (ValueError, TypeError):
        return None

def split_and_clean_series(series, is_percentage=False):
    """
    Split concatenated values and clean the series.
    Returns a new DataFrame with one row per value and the original index.
    """
    all_rows = []
    
    for idx, value in series.items():
        if pd.isna(value):
            continue
            
        # Convert to string and clean
        str_val = str(value).strip()
        
        # Handle different number formats
        if is_percentage:
            # Split on percentage signs
            parts = [p.strip() for p in str_val.split('%') if p.strip()]
            for part in parts:
                # Clean each part (remove non-numeric except decimal and minus)
                clean_part = ''.join(c for c in part if c.isdigit() or c in '.-')
                if clean_part:  # Only add if we have a valid number
                    all_rows.append({'index': idx, 'value': float(clean_part)})
        else:
            # For non-percentage numbers, try to split on common patterns
            # This handles cases like '1059.71090.9' -> [1059.7, 1090.9]
            parts = []
            current = ''
            for c in str_val:
                if c.isdigit() or c == '.':
                    current += c
                elif c == '-':
                    if current:  # If we have a number, save it before the minus
                        parts.append(current)
                    current = '-'
                else:
                    if current:  # Non-digit, non-decimal, non-minus character
                        parts.append(current)
                        current = ''
            if current:  # Add the last number
                parts.append(current)
            
            for part in parts:
                if part:  # Only add if not empty
                    try:
                        all_rows.append({'index': idx, 'value': float(part)})
                    except ValueError:
                        continue
    
    # Create a new DataFrame with the cleaned values
    if not all_rows:
        return pd.Series(dtype=float)
        
    result_df = pd.DataFrame(all_rows)
    return result_df.set_index('index')['value']

def clean_numeric_series(series):
    """Clean a numeric series, handling concatenated values."""
    is_percentage = any(series.astype(str).str.contains('%', na=False))
    
    # First try direct conversion
    numeric_series = pd.to_numeric(series, errors='coerce')
    
    # If we have any NaNs, try more aggressive cleaning
    if numeric_series.isna().any():
        # Try splitting concatenated values
        split_series = split_and_clean_series(series, is_percentage)
        if not split_series.empty:
            # If we got valid split values, use them
            return split_series
            
        # If splitting didn't work, try basic cleaning
        cleaned = series.astype(str).str.replace(',', '').str.replace(' ', '')
        if is_percentage:
            cleaned = cleaned.str.replace('%', '')
        numeric_series = pd.to_numeric(cleaned, errors='coerce')
    
    return numeric_series

# Clean all columns that should be numeric
cleaned_data = {}
for col in df.columns:
    if col != 'Date':  # Skip the Date column
        cleaned_series = clean_numeric_series(df[col])
        if not cleaned_series.empty:
            cleaned_data[col] = cleaned_series

# Create a new DataFrame with cleaned data
df_cleaned = pd.DataFrame(cleaned_data)

# Add Date column if it exists
if 'Date' in df.columns:
    # For rows that were split, we need to duplicate the dates appropriately
    date_series = df['Date'].copy()
    date_series = date_series[df.index[df.index.isin(date_series.index)]]
    df_cleaned['Date'] = date_series
    
    # Now parse dates and set index
    df_cleaned['Date'] = pd.to_datetime(df_cleaned['Date'])
    df_cleaned.set_index('Date', inplace=True)
    df = df_cleaned
else:
    df = df_cleaned

# Drop any rows where all values are NaN
df = df.dropna(how='all')

# Forward fill any remaining NaN values for time series continuity
df = df.ffill()

# --- Define variables to test ---
variables = df.columns.tolist()

# --- Initialize result containers ---
stationarity_results = []
normality_results = []
residual_diagnostics = []

print("\n===== ADF Test for Stationarity =====\n")
for var in variables:
    series = df[var].dropna()
    adf_test = adfuller(series, autolag='AIC')
    stat, pval, lags, obs, crit, icbest = adf_test
    stationarity_results.append({
        "Variable": var,
        "ADF Statistic": round(stat, 4),
        "p-value": round(pval, 4),
        "Stationary (5%)": "Yes" if pval < 0.05 else "No"
    })
    print(f"{var}: ADF={stat:.4f}, p-value={pval:.4f}, Stationary? {'✅' if pval < 0.05 else '❌'}")

print("\n===== Normality: Skew, Kurtosis, JB-Test =====\n")
for var in variables:
    series = df[var].dropna()
    s = skew(series)
    k = kurtosis(series, fisher=True) + 3  # convert to Pearson definition
    jb_stat, jb_pval = jarque_bera(series)[:2]
    normality_results.append({
        "Variable": var,
        "Skewness": round(s, 2),
        "Kurtosis": round(k, 2),
        "JB p-value": round(jb_pval, 3),
        "Normal?": "Yes" if jb_pval > 0.05 else "No"
    })
    print(f"{var}: Skew={s:.2f}, Kurtosis={k:.2f}, JB p-value={jb_pval:.3f}, Normal? {'✅' if jb_pval > 0.05 else '❌'}")

# --- Example residual diagnostics using OLS model ---
print("\n===== Residual Diagnostics (OLS Model with CPI ~ Exchange Rate) =====\n")

# Using CPI as dependent variable and Exchange Rate as independent variable
# These are common economic indicators that might have a relationship
X = add_constant(df["Exchange Rate"])  # Independent variable
y = df["CPI"]  # Dependent variable

ols_model = OLS(y, X, missing='drop').fit()
residuals = ols_model.resid.dropna()

# Ljung-Box test for autocorrelation
ljung_pval = acorr_ljungbox(residuals, lags=[12], return_df=True).iloc[0]['lb_pvalue']

# ARCH LM test for heteroskedasticity
arch_stat, arch_pval, _, _ = het_arch(residuals)

print(f"Ljung-Box p-value (lags=12): {ljung_pval:.4f} — Autocorrelation? {'✅ None' if ljung_pval > 0.05 else '❌ Present'}")
print(f"ARCH LM p-value: {arch_pval:.4f} — Heteroskedasticity? {'✅ None' if arch_pval > 0.05 else '❌ Present'}")

# --- Plot residual distribution ---
plt.figure(figsize=(8, 4))
sns.histplot(residuals, kde=True, bins=30)
plt.title("Histogram of OLS Residuals")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()



