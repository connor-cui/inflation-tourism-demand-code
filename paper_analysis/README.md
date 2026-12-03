# Paper analysis: The Effects of Inflation and Other Macroeconomic Factors on International Tourism Demand

These scripts reproduce every statistic, table and figure in the paper by Connor Cui. The notebooks in the repository root are the original exploratory analyses.

## Data

The CSV files are in the companion repository
[inflation-tourism-demand-data](https://github.com/connor-cui/inflation-tourism-demand-data).
Clone it and pass the folder that contains the CSV files to each script.

## Scripts

| Script | Reproduces | Usage |
|---|---|---|
| `run_analysis.py` | Tables 3, 4, 6 and 7, Figures 1–6, and the statistics quoted in the text (`results.json`) | `python3 run_analysis.py <csv_dir> <out_dir>` |
| `descriptives.py` | Table 2 (descriptive statistics for the estimation samples) | `python3 descriptives.py <csv_dir>` |
| `robustness.py` | Section 4.8: alternative sample window, wild cluster bootstrap, leave-one-country-out | `python3 robustness.py <csv_dir>` |
| `exchange_rate.py` | Table 5 (arrival growth on inflation and the BIS real effective exchange rate) | `python3 exchange_rate.py <csv_dir>` |
| `stationarity.py` | Section 4.8: augmented Dickey–Fuller tests and the change-in-inflation check | `python3 stationarity.py <csv_dir>` |
| `panel_extensions.py` | Table 8 Panel A: pooled panels with trips per resident and in first differences (standalone; needs `World_Bank_Population.csv`) | `python3 panel_extensions.py <csv_dir>` |
| `full_sample_and_cycle.py` | Table 8 Panel B (all 71/30 countries with data) and Table 9 (monthly models with the OECD leading indicator for source markets). Also prints an Argentina-with-G7-cycle variant, not reported in the paper because Brazil is Argentina's main source market. Needs `World_Bank_Population_Full.csv` and `OECD_Composite_Leading_Indicators.csv` | `python3 full_sample_and_cycle.py <csv_dir>` |

`descriptives.py`, `exchange_rate.py`, `robustness.py` and `stationarity.py` reuse the data preparation in `run_analysis.py`, so keep the five files in the same folder.

## Methods

- **Monthly regressions:** year-over-year arrival growth on year-over-year CPI inflation, same month and with a 12-month lag. Standard errors are Newey–West (Bartlett kernel, 12 lags), with lagged cross-products formed only between months exactly the lag length apart, so months on either side of the excluded window are not treated as adjacent. March 2020 to December 2023 is excluded.
- **Annual panels:** six countries for unemployment and seven for real disposable income. The models use country fixed effects, or country and year fixed effects, with standard errors clustered by country and *t*(*G* − 1) p values. 2020 and 2021 are excluded.
- **India correction:** the December 2023 India arrivals value (101,914) is corrected to 1,101,914, the value the Ministry of Tourism reports for that month (Monthly Tourism Statistics, December 2024), inside every script that uses it.
- **Bootstrap:** the wild cluster bootstrap uses Webb six-point weights with a fixed random seed (42).
- **Significance stars:** \* *p* < .05, \*\* *p* < .01, \*\*\* *p* < .001.

## Requirements

Tested with Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18 and Matplotlib 3.11. No other packages are needed.

## joint_unemployment_income.py
Section 4.8: unemployment and real disposable income entered jointly for the 29 countries with both series
(country FE, two-way FE, first differences; CR1 clustered SEs, t(G-1) p values), and 95% confidence intervals
with tests of elasticity = 1 for the Table 8 income estimates. Run: `python joint_unemployment_income.py <data_dir>`.

## ../verification/independent_check.py
Independent re-implementation of Table 8 Panel B and Table 9 (explicit-dummy LSDV, hand-written CR1,
Newey-West on a zero-filled calendar, separate country matching), used to audit the published numbers.
