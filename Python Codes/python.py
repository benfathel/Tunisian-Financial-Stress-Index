import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from arch import arch_model
from statsmodels.tsa.stattools import adfuller

# Load and clean data
df = pd.read_csv('Merged_Data.csv', parse_dates=['Date'])
df.set_index('Date', inplace=True)

# Convert percentage strings to floats if necessary
for col in df.columns:
    if df[col].dtype == object and df[col].str.contains('%').any():
        df[col] = df[col].str.replace('%', '').astype(float)

# Drop missing values
df.dropna(inplace=True)

# Calculate inflation and inflation volatility
df['Inflation'] = df['CPI'].pct_change() * 100
df['Inflation_Vol'] = df['Inflation'].rolling(window=12).std()

# Select relevant variables for FSI
fsi_vars = ['Exchange Rate Change %', 'TunindexChange %', 'Money Market Interest Rate', 'Interbank Exchange Rate', 'Unemployment Rate (%)']
df_fsi = df[fsi_vars].dropna()

# Standardize variables
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_fsi)

# PCA for Financial Stress Index
pca = PCA(n_components=1)
fsi = pca.fit_transform(X_scaled)
df['FSI'] = np.nan
df.loc[df_fsi.index, 'FSI'] = fsi[:, 0]

# Scree plot (for full PCA if needed)
pca_full = PCA()
pca_full.fit(X_scaled)
plt.figure(figsize=(8, 5))
plt.plot(np.cumsum(pca_full.explained_variance_ratio_), marker='o')
plt.title('Cumulative Explained Variance by PCA Components')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid(True)
plt.show()

# OLS regression: FSI impact on inflation volatility
df_ols = df[['Inflation_Vol', 'FSI']].dropna()
X = sm.add_constant(df_ols['FSI'])
y = df_ols['Inflation_Vol']
ols_model = sm.OLS(y, X).fit(cov_type='HC3')
print(ols_model.summary())

# ADF Test for stationarity
adf_result = adfuller(df['Inflation_Vol'].dropna())
print(f"ADF Statistic: {adf_result[0]}")
print(f"p-value: {adf_result[1]}")

# GARCH-X model (mean equation with FSI)
df_garch = df[['Inflation', 'FSI']].dropna()
garch_model = arch_model(df_garch['Inflation'], vol='GARCH', p=1, q=1,
                         mean='Constant', x=df_garch[['FSI']])
garch_results = garch_model.fit(disp='off')
print(garch_results.summary())

# Save results
df.to_csv('Processed_Stress_Data.csv')
print("✅ Processed data saved to: Processed_Stress_Data.csv")






