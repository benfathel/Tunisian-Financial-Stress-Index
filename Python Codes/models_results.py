# === Required Libraries ===
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.ardl import ARDL
from statsmodels.graphics.tsaplots import plot_pacf, plot_acf
import matplotlib.pyplot as plt
from arch import arch_model  # Ensure 'arch' is installed: pip install arch

# === Load and Prepare Data ===
data = pd.read_csv("Transformed_Stationary_Data.csv", index_col=0, parse_dates=True)
data = data.dropna()

# === Define Dependent and Independent Variables ===
y = data["Inflation (%)"]
X = data.drop(columns=["Inflation (%)"])

# === OLS REGRESSION ===
X_ols = sm.add_constant(X)
ols_model = sm.OLS(y, X_ols).fit()
print("\n=== OLS Regression Results ===")
print(ols_model.summary())

# === ARDL MODEL ===
# Convert index to datetime if it's not already
data.index = pd.to_datetime(data.index)

# Ensure the data is sorted by date
data = data.sort_index()

# Re-define y and X after sorting
y = data["Inflation (%)"]
X = data.drop(columns=["Inflation (%)"])

# Create and fit the ARDL model with 1 lag for dependent variable and 1 lag for all regressors
# The order parameter should be a dictionary with variable names and their respective lags
order = {col: 1 for col in X.columns}

# Fit the ARDL model
ardl_model = ARDL(
    endog=y,
    exog=X,
    lags=1,  # lags for the dependent variable
    order=order,  # lags for each exogenous variable
    trend='c'  # include a constant
).fit()

print("\n=== ARDL(1,1) Estimation Results ===")
print(ardl_model.summary())

# === GARCH-X MODEL ===
# Use one financial stress proxy (you may replace this with your FSI variable)
exog_for_garch = data["Tunindex Change %"]  # Change this to your FSI column if available
garch_model = arch_model(y, mean='Constant', vol='GARCH', p=1, q=1, x=exog_for_garch)
garch_result = garch_model.fit(disp='off')
print("\n=== GARCH-X Estimation Results ===")
print(garch_result.summary())
garch_result.params


# === PLOT RESIDUALS FROM OLS ===
residuals = ols_model.resid
plt.figure(figsize=(10, 4))
plt.plot(residuals, label="OLS Residuals")
plt.axhline(0, color='red', linestyle='--')
plt.title("OLS Residuals Over Time")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(garch_result.conditional_volatility, label='Conditional Volatility (σₜ)')
plt.title('Conditional Volatility Over Time (GARCH-X)')
plt.xlabel('Time')
plt.ylabel('Volatility')
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(garch_result.std_resid, label='Standardized Residuals')
plt.title('Standardized Residuals from GARCH-X Model')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Time')
plt.legend()
plt.tight_layout()
plt.show()

import scipy.stats as stats
import matplotlib.pyplot as plt

stats.probplot(garch_result.std_resid.dropna(), dist="norm", plot=plt)
plt.title("QQ Plot of Standardized Residuals (GARCH-X)")
plt.tight_layout()
plt.show()

plt.hist(garch_result.std_resid.dropna(), bins=30, edgecolor='black')
plt.title('Histogram of Standardized Residuals-GARCH-X')
plt.xlabel('Residual Value')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# Plot ARDL model results
plt.figure(figsize=(10, 4))
plt.plot(y, label="Actual Inflation")
plt.plot(ardl_model.fittedvalues, label="Fitted Values (ARDL)", linestyle='--')
plt.title("ARDL Model: Actual vs. Fitted Values")
plt.legend()
plt.tight_layout()
plt.show()

# Plot ARDL residuals
plt.figure(figsize=(10, 4))
plt.plot(ardl_model.resid)
plt.axhline(0, color='red', linestyle='--')
plt.title("ARDL Model Residuals")
plt.tight_layout()
plt.show()

# Plot PACF of ARDL residuals
plot_pacf(ardl_model.resid.dropna(), lags=20)
plt.title("PACF of ARDL Residuals")
plt.tight_layout()
plt.show()