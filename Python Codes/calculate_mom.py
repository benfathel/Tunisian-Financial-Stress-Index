import pandas as pd

# Read the merged data
df = pd.read_csv('Merged_Data.csv', parse_dates=['Date'], dayfirst=True)

# Set Date as index
df.set_index('Date', inplace=True)

# Function to calculate MoM percentage change
def calculate_mom_pct(df):
    # Create empty DataFrame with same index
    mom_df = pd.DataFrame(index=df.index)
    
    # Iterate through columns (excluding non-numeric columns)
    for col in df.select_dtypes(include='number').columns:
        try:
            # Calculate MoM percentage change
            mom_df[f'{col}_MoM%'] = df[col].pct_change() * 100
        except Exception as e:
            print(f"Couldn't calculate MoM% for {col}: {str(e)}")
    
    return mom_df

# Calculate MoM percentages
mom_pct_df = calculate_mom_pct(df)

# Save to new CSV file
mom_pct_df.to_csv('Merged_Data_MoM.csv', index=True)

print("MoM calculations saved to Merged_Data_MoM.csv")
print("Sample of the output data:")
print(mom_pct_df.head())