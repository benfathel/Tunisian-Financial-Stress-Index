#!/usr/bin/env python3
"""
Data Integration Script for Economic Datasets

This script integrates multiple economic datasets into a single weekly table,
calculates volatility for exchange rates, and handles interpolation for
different data frequencies.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import re
from scipy.interpolate import interp1d

# Helper function to parse different date formats
def parse_date(date_str):
    """Parse various date formats to datetime objects."""
    # MM/DD/YYYY format (used in Exchange Rate and Stock Index)
    if isinstance(date_str, str) and re.match(r'\d{2}/\d{2}/\d{4}', date_str):
        return pd.to_datetime(date_str, format='%m/%d/%Y')
    
    # Quarter format (e.g., "II quarter 2011")
    if isinstance(date_str, str) and 'quarter' in date_str.lower():
        # Extract quarter and year
        match = re.search(r'([IVX]+) quarter (\d{4})', date_str)
        if match:
            quarter = {'I': 1, 'II': 2, 'III': 3, 'IV': 4}.get(match.group(1), 1)
            year = int(match.group(2))
            # Create a date for the start of the quarter
            return pd.to_datetime(f'{year}-{(quarter-1)*3+1}-01')
    
    # Month Year format (e.g., "Jan 2000")
    if isinstance(date_str, str) and re.match(r'[A-Za-z]{3} \d{4}', date_str):
        return pd.to_datetime(date_str, format='%b %Y')
    
    # Year only (for annual data)
    if isinstance(date_str, (int, str)) and re.match(r'\d{4}', str(date_str)):
        return pd.to_datetime(f'{str(date_str)}-01-01')
    
    # Default fallback - try pandas default parsing
    try:
        return pd.to_datetime(date_str)
    except:
        return None

# Function to calculate volatility using rolling window
def calculate_volatility(price_series, window=4):
    """
    Calculate volatility using rolling standard deviation of returns.
    
    Args:
        price_series: Pandas Series of prices
        window: Rolling window size in weeks
        
    Returns:
        Pandas Series of volatility values
    """
    # Calculate returns
    returns = price_series.pct_change().dropna()
    
    # Calculate rolling standard deviation (annualized)
    volatility = returns.rolling(window=window).std() * np.sqrt(52)
    
    return volatility

# Function to convert data to weekly frequency
def convert_to_weekly(df, date_col, value_cols, method='linear'):
    """
    Convert data to weekly frequency using interpolation or aggregation.
    
    Args:
        df: DataFrame containing the data
        date_col: Name of the date column
        value_cols: List of columns to convert
        method: Interpolation method ('linear', 'cubic', etc.)
        
    Returns:
        DataFrame with weekly frequency
    """
    # Ensure date column is datetime and set as index
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    
    # Determine the frequency of input data
    if len(df) >= 2:
        date_diff = (df.index[1] - df.index[0]).days
        
        # For daily or higher frequency data, resample to weekly
        if date_diff <= 7:
            return df[value_cols].resample('W-SUN').last().dropna()
        
        # For data with lower frequency than weekly (monthly, quarterly, yearly)
        else:
            # Create a weekly date range spanning the data
            weekly_dates = pd.date_range(
                start=df.index.min(),
                end=df.index.max(),
                freq='W-SUN'
            )
            
            # Initialize result DataFrame
            result_df = pd.DataFrame(index=weekly_dates)
            
            # Interpolate each value column
            for col in value_cols:
                # Skip columns with all NaN values
                if df[col].isna().all():
                    result_df[col] = np.nan
                    continue
                
                # Get non-NaN values for interpolation
                valid_data = df[col].dropna()
                
                if len(valid_data) <= 1:
                    # Can't interpolate with just one point
                    result_df[col] = valid_data.iloc[0] if len(valid_data) == 1 else np.nan
                    continue
                
                # Create interpolation function
                interp_func = interp1d(
                    x=valid_data.index.astype(np.int64), 
                    y=valid_data.values,
                    kind=method,
                    bounds_error=False,
                    fill_value=(valid_data.iloc[0], valid_data.iloc[-1])
                )
                
                # Apply interpolation to weekly dates
                mask = (weekly_dates >= valid_data.index.min()) & (weekly_dates <= valid_data.index.max())
                weekly_dates_filtered = weekly_dates[mask]
                
                if len(weekly_dates_filtered) > 0:
                    result_df.loc[weekly_dates_filtered, col] = interp_func(
                        weekly_dates_filtered.astype(np.int64)
                    )
            
            return result_df.dropna(how='all')
    
    return pd.DataFrame()

# Function to load and preprocess Exchange Rate data
def process_exchange_rate(filepath):
    """Load and process Exchange Rate data, calculate volatility if needed."""
    # Read the CSV file with semicolon delimiter
    df = pd.read_csv(filepath, sep=';')
    
    # Clean column names and handle empty columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    # Parse dates
    df['Date'] = df['Date'].apply(parse_date)
    
    # Calculate volatility if not present or invalid
    if 'Volatilty' not in df.columns or df['Volatilty'].isna().all():
        df['Volatility'] = calculate_volatility(df['Price'])
    else:
        df = df.rename(columns={'Volatilty': 'Volatility'})
    
    # Convert to weekly frequency
    weekly_df = convert_to_weekly(df, 'Date', ['Price', 'Volatility'])
    weekly_df = weekly_df.rename(columns={'Price': 'Exchange_Rate'})
    
    return weekly_df

# Function to load and preprocess Interbank Exchange Rate data
def process_interbank_rate(filepath):
    """Load and process Interbank Exchange Rate data, calculate volatility."""
    # Read the CSV file with semicolon delimiter
    df = pd.read_csv(filepath, sep=';', skiprows=1)
    
    # The interbank data is in a wide format, need to convert to long format
    # Extract the description from the first column
    description = df.iloc[0, 0]
    
    # Melt the dataframe to convert from wide to long format
    id_vars = df.columns[:2]  # First two columns (description and unit)
    value_vars = df.columns[2:]  # Date columns
    
    melted_df = pd.melt(
        df, 
        id_vars=id_vars, 
        value_vars=value_vars,
        var_name='Date',
        value_name='Interbank_Rate'
    )
    
    # Parse dates
    melted_df['Date'] = melted_df['Date'].apply(parse_date)
    
    # Convert string values with commas to float
    melted_df['Interbank_Rate'] = melted_df['Interbank_Rate'].astype(str).str.replace(',', '.').astype(float)
    
    # Convert to weekly and calculate volatility
    weekly_df = convert_to_weekly(melted_df, 'Date', ['Interbank_Rate'])
    weekly_df['Interbank_Rate_Volatility'] = calculate_volatility(weekly_df['Interbank_Rate'])
    
    return weekly_df

# Function to load and preprocess GDP Growth data
def process_gdp_growth(filepath):
    """Load and process GDP Growth data."""
    # Read the CSV file with semicolon delimiter
    df = pd.read_csv(filepath, sep=';')
    
    # Filter for Tunisia GDP growth data
    tunisia_data = df[df['Country Name'] == 'Tunisia']
    
    # Convert from wide to long format
    years = [col for col in tunisia_data.columns if col.isdigit()]
    
    # Create a new dataframe with year and growth rate
    gdp_data = []
    
    for year in years:
        value = tunisia_data[year].iloc[0]
        if pd.notna(value):
            gdp_data.append({
                'Date': parse_date(year),
                'GDP_Growth': value
            })
    
    gdp_df = pd.DataFrame(gdp_data)
    
    # Convert to weekly frequency
    weekly_df = convert_to_weekly(gdp_df, 'Date', ['GDP_Growth'])
    
    return weekly_df

# Function to load and preprocess Money Market Interest Rate data
def process_money_market_rate(filepath):
    """Load and process Money Market Interest Rate data."""
    # Read the CSV file with semicolon delimiter
    df = pd.read_csv(filepath, sep=';', skiprows=1)
    
    # Clean and extract data
    money_market_data = []
    
    for _, row in df.iterrows():
        year = row.iloc[2]  # Year column
        rate = row.iloc[3]  # Rate column
        
        if pd.notna(year) and pd.notna(rate):
            # Convert rate from string to float (replacing comma with dot)
            rate_float = float(str(rate).replace(',', '.'))
            
            money_market_data.append({
                'Date': parse_date(year),
                'Money_Market_Rate': rate_float
            })
    
    money_market_df = pd.DataFrame(money_market_data)
    
    # Convert to weekly frequency
    weekly_df = convert_to_weekly(money_market_df, 'Date', ['Money_Market_Rate'])
    
    return weekly_df

# Function to load and preprocess Stock Index Volatility data
def process_stock_index(filepath):
    """Load and process Stock Index Volatility data."""
    # Read the CSV file with semicolon delimiter
    df = pd.read_csv(filepath, sep=';')
    
    # Clean column names and handle empty columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    # Parse dates
    df['Date'] = df['Date'].apply(parse_date)
    
    # Process volume column (convert to numeric)
    df['Volume'] = df['Vol.'].str.extract(r'(\d+\.\d+)').astype(float)
    
    # Convert to weekly frequency
    weekly_df = convert_to_weekly(df, 'Date', ['Price', 'Volume'])
    weekly_df = weekly_df.rename(columns={'Price': 'Stock_Index'})
    
    return weekly_df

# Function to load and preprocess Unemployment data
def process_unemployment(filepath):
    """Load and process Unemployment data."""
    # Read the CSV file with semicolon delimiter
    df = pd.read_csv(filepath, sep=';', skiprows=1)
    
    # The unemployment data is in a wide format, need to convert to long format
    # Extract the description from the first column
    description = df.iloc[0, 0]
    
    # Melt the dataframe to convert from wide to long format
    id_vars = df.columns[:2]  # First two columns (description and unit)
    value_vars = df.columns[2:]  # Date columns
    
    melted_df = pd.melt(
        df, 
        id_vars=id_vars, 
        value_vars=value_vars,
        var_name='Date',
        value_name='Unemployment_Rate'
    )
    
    # Parse dates
    melted_df['Date'] = melted_df['Date'].apply(parse_date)
    
    # Convert string values with commas to float
    melted_df['Unemployment_Rate'] = melted_df['Unemployment_Rate'].astype(str).str.replace(',', '.').astype(float)
    
    # Convert to weekly frequency
    weekly_df = convert_to_weekly(melted_df, 'Date', ['Unemployment_Rate'])
    
    return weekly_df

# Main function to integrate all datasets
def main():
    # Define input file paths
    exchange_rate_file = 'Exchange Rate-Table 1.csv'
    interbank_rate_file = 'Interbank Exchange Rate-Table 1.csv'
    gdp_growth_file = 'GDP Growth-Table 1.csv'
    money_market_file = 'Money Market Interest Rate-Table 1.csv'
    stock_index_file = 'Stock Index Volatility-Table 1.csv'
    unemployment_file = 'Unemployment-Table 1.csv'
    
    # Process each dataset
    print("Processing Exchange Rate data...")
    exchange_df = process_exchange_rate(exchange_rate_file)
    
    print("Processing Interbank Exchange Rate data...")
    interbank_df = process_interbank_rate(interbank_rate_file)
    
    print("Processing GDP Growth data...")
    gdp_df = process_gdp_growth(gdp_growth_file)
    
    print("Processing Money Market Interest Rate data...")
    money_market_df = process_money_market_rate(money_market_file)
    
    print("Processing Stock Index data...")
    stock_index_df = process_stock_index(stock_index_file)
    
    print("Processing Unemployment data...")
    unemployment_df = process_unemployment(unemployment_file)
    
    # Merge all dataframes based on date index
    print("Merging all datasets...")
    dfs = [exchange_df, interbank_df, gdp_df, money_market_df, stock_index_df, unemployment_df]
    
    # Find the common date range
    all_dates = pd.concat([df.index for df in dfs if len(df) > 0])
    min_date = all_dates.min()
    max_date = all_dates.max()
    
    # Create a complete weekly date range
    full_date_range = pd.date_range(start=min_date, end=max_date, freq='W-SUN')
    integrated_df = pd.DataFrame(index=full_date_range)
    
    # Merge all dataframes
    for df in dfs:
        

