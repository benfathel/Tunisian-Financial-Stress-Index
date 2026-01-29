import pandas as pd
import numpy as np

# === STEP 1: Load and clean Exchange Rate data ===
exchange_rate_df = pd.read_csv("Exchange Rate-Table 1.csv", sep=';')
exchange_rate_df = exchange_rate_df[['Date', 'Price']]  # Keep only relevant columns
exchange_rate_df.columns = ['Date', 'Exchange Rate (TND/USD)']
exchange_rate_df['Date'] = pd.to_datetime(exchange_rate_df['Date'])
exchange_rate_df.set_index('Date', inplace=True)
exchange_rate_df.sort_index(inplace=True)

# === STEP 2: Load and clean GDP Growth data ===
gdp_growth_df = pd.read_csv("GDP Growth-Table 1.csv", sep=';')

# Keep only valid year columns (exclude metadata and unnamed columns)
valid_columns = [col for col in gdp_growth_df.columns[4:] if col.isdigit()]
gdp_series = gdp_growth_df[valid_columns].iloc[0]
gdp_series.index = pd.to_datetime(gdp_series.index + '-01-01')  # convert to datetime
gdp_series = pd.to_numeric(gdp_series, errors='coerce')

# Create GDP dataframe and interpolate to weekly
gdp_df = pd.DataFrame({'GDP Growth (%)': gdp_series})
gdp_df.sort_index(inplace=True)
gdp_weekly = gdp_df.resample('W').interpolate(method='linear')

# === STEP 3: Merge the datasets ===
combined_df = exchange_rate_df.merge(gdp_weekly, how='inner', left_index=True, right_index=True)

# === STEP 4: Compute log returns and rolling volatility ===
combined_df['log_return'] = np.log(combined_df['Exchange Rate (TND/USD)']).diff()
combined_df['Exchange Rate Volatility (4W)'] = combined_df['log_return'].rolling(window=4).std()

# Drop missing values if needed
combined_df.dropna(inplace=True)

# === OPTIONAL: Save to CSV ===
combined_df.to_csv("cleaned_weekly_data_with_volatility.csv")

# === Display first few rows ===
print(combined_df.head())
