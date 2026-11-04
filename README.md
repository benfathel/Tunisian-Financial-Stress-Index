# Tunisian Financial Stress Index

### Developing a Tunisian Financial Stress Index: A Tool for Analyzing CPI Dynamics

An end-of-study Business Analytics project exploring how financial stress relates to inflation dynamics in Tunisia—connecting macro-financial data preparation, econometric modelling and interpretation of economic risk.

**Omar Ben Fadhel · Tunis Business School · Academic year 2024–2025**  
Academic supervisor: **Dr. Amira Dridi**

[Read the final report](Omar%20Ben%20Fadhel_s%20Final%20Report.pdf) · [Explore the analysis](Python%20Codes/) · [View the results](Results/)

<a href="Omar%20Ben%20Fadhel_s%20Final%20Report.pdf">
  <img src="assets/report-title-page.png" alt="Original title page of Omar Ben Fadhel's graduation report, Developing a Tunisian Financial Stress Index: A Tool for Analyzing CPI Dynamics" width="560">
</a>

*The cover above is rendered directly from the first page of the final report.*

## The research question

How do financial conditions and external shocks relate to consumer-price dynamics in Tunisia, and which econometric approaches help explain their behaviour over time?

The project investigates this question through complementary static, dynamic and volatility models. The report discusses periods of economic turbulence, including the 2011 revolution and the COVID-19 crisis, to put the estimated relationships into context.

This is an academic research project, not a live financial-risk service or an investment recommendation.

## What this work demonstrates

- **Data preparation:** bringing heterogeneous economic and financial datasets into an analysis-ready structure through cleaning, integration and transformation.
- **Time-series analysis:** examining stationarity, correlations and lagged relationships before interpreting model output.
- **Econometric modelling:** comparing linear regression, distributed-lag models and conditional-volatility modelling rather than relying on a single method.
- **Model diagnostics:** inspecting residuals, fitted values and volatility plots to understand where models succeed and where they fall short.
- **Research communication:** connecting quantitative results to an economic question in a full graduation report, with methodology, visual evidence and limitations.

## Analytical approach

| Stage | Purpose | Repository evidence |
| --- | --- | --- |
| Collect and integrate | Bring economic and financial series together | `Unclean Datasets/`, `integrate_data.py` |
| Clean and transform | Prepare consistent inputs for analysis | `Data_cleaner.py`, `data_transformation.py`, `calculate_mom.py`, `Clean Datasets/` |
| Explore and diagnose | Inspect correlations and stationarity | `correlation_matrix.py`, `stationarity_and_diagnostics.py` |
| Estimate and compare | Examine static, lagged and volatility relationships | `models_results.py`, final report |
| Interpret and communicate | Explain findings and model limitations | `Results/`, final report |

The source-data folder includes CPI, TUNINDEX, EUR/TND and USD/TND exchange rates, interbank exchange rates, money-market interest rates and unemployment data. The report also discusses trade-related variables; consult its methodology for the sample and specification used in each analysis.

### Models discussed in the report

- **OLS:** a baseline for linear associations between the selected variables and the inflation measure.
- **ARDL:** a dynamic specification incorporating lagged dependent and explanatory variables.
- **GARCH-X:** the report's framework for studying conditional volatility and financial-stress effects. See the implementation caveat below before interpreting the archived code as a complete reproduction.

## Findings reported in the dissertation

The following summarizes the submitted report, not an independently rerun or out-of-sample validation:

- The OLS analysis identifies an association between equity-market levels and inflation volatility, while noting limited explanatory power and residual heteroskedasticity.
- The ARDL analysis discusses opposite associations for exports and imports. The reported trade-variable p-values are approximately 0.067 and 0.066: suggestive at a 10% threshold, not significant at 5%.
- The volatility analysis emphasizes persistent shocks and volatility clustering, with discussion of the 2011 and COVID-era episodes.
- The report also acknowledges that the linear lag-based model struggles with sharp changes during high-volatility periods.

These are model-dependent associations, not proof of causation or evidence of a production-ready forecasting system.

## Selected visual evidence

### Actual versus fitted values — ARDL

![Archived ARDL actual versus fitted values](Results/Actual%20vs%20fitted%20values%20ARDL.png)

### Conditional volatility

![Archived conditional volatility plot](Results/Conditional%20volatility%20GARCH.png)

*These are the original figures committed with the research, not newly generated results.*

## Repository guide

```text
.
├── Omar Ben Fadhel_s Final Report.pdf   # Full graduation report
├── Python Codes/                       # Research and analysis scripts
├── Unclean Datasets/                   # Source datasets
├── Clean Datasets/                     # Intermediate and transformed datasets
├── Results/                            # Saved plots and model output
└── assets/
    └── report-title-page.png           # First page of the report as an image
```

## Reviewing and reproducing the work

Start with the report to understand the research design, then inspect the scripts alongside their input datasets and saved outputs.

This repository preserves the academic working files; it is **not yet packaged as a one-command reproducible pipeline**. Some scripts expect CSV files in the working directory rather than resolving paths relative to the repository. Review those paths and the required input columns before running them. The repository does not currently provide a pinned dependency environment or automated model-validation tests.

For example, `Python Codes/models_results.py` imports pandas, statsmodels, matplotlib and arch, and expects `Transformed_Stationary_Data.csv` in its working directory. Inspect the other scripts for their own requirements. No claim is made here that all scripts have been rerun successfully.

### Important modelling caveat

The archived `models_results.py` labels a section GARCH-X and passes an `x` argument to `arch_model` while using `mean='Constant'`. That call does **not** by itself implement an exogenous regressor in the conditional-variance equation; the `x` argument is associated with supported exogenous mean specifications. The script also models the column named `Inflation (%)`, which should be reconciled with the report's discussion of inflation volatility.

Before using the code for further research, reconcile the report and code specifications, verify the construction of the financial-stress measure, implement the intended variance specification explicitly, and rerun the diagnostics. The original research files have been preserved rather than silently rewritten for this presentation.

## About the author

I work at the intersection of **business analytics, data and AI automation**. This project showcases the analytical side of that work: turning raw data into structured evidence, choosing methods for a specific question, and explaining both the results and their limitations.

[GitHub](https://github.com/benfathel) · [LinkedIn](https://linkedin.com/in/benfathel/)
