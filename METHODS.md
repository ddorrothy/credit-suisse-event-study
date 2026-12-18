# Study design and data

## Event windows

The dates follow the STOXX Europe 600 trading calendar. Each window contains the trading day before the event, the event day and the following trading day.

| Event | Day zero | Trading dates in March 2023 | Context |
| --- | --- | --- | --- |
| Confidence shock | 15 March | 14, 15, 16 | [FINMA and the Swiss National Bank on market uncertainty](https://www.finma.ch/en/news/2023/03/20230315-mm-statement/) |
| UBS takeover announcement | 20 March | 17, 20, 21 | [FINMA announced approval on Sunday 19 March](https://www.finma.ch/en/news/2023/03/20230319-mm-cs-ubs/). Monday was the next trading day. |

## Sample construction

The bank workbook contains 84 distinct international securities identification numbers (ISINs). Of 78 stock return series, 77 matched the fundamentals by ISIN. Seven bank records had no matching return series and one return series had no matching fundamentals. Each of the 77 matched banks had observations on all six event dates.

The estimation period runs from 22 March 2022 to 28 February 2023. The analysis excludes banks with more than 25% zero returns or fewer than 30 valid return pairs during estimation. All 77 matched banks passed. The workbook's ECB supervision indicator equals one for 48 of them.

## Return model and inference

For each bank, ordinary least squares estimates an intercept and a slope against daily STOXX Europe 600 returns. Subtracting the predicted return from the observed return gives the abnormal return (AR). Adding the three daily ARs gives each bank's cumulative abnormal return (CAR). The equal-weighted mean across banks is the cumulative average abnormal return (CAAR).

The cross-sectional test divides CAAR by the standard error calculated across bank CARs. A second test uses the **crude dependence adjustment (CDA)** to allow for contemporaneous co-movement. It estimates the standard deviation of daily average abnormal returns during the estimation period, retaining days with at least 80% bank coverage. There are 245 qualifying days.

For a three-day window, the CDA standard error equals that daily standard deviation times the square root of three. The two-sided tests and 95% intervals use a Student t distribution with 244 degrees of freedom. This calculation assumes stable variability and no serial correlation in daily average abnormal returns. It cannot rule out higher volatility during the crisis.

## Cross-sectional regressions

The dependent variable is the bank's three-day CAR in decimal units. Four specifications start with CET1 capital, then add log total assets, then the ECB indicator, then log non-performing loans ratio, liquidity coverage ratio, return on average assets and institutional ownership. Each regression uses its own complete cases. All eight fits have 77 observations.

The model reports HC3 heteroskedasticity-robust standard errors and two-sided normal-reference coefficient tests. HC3 does not address correlation across banks. The full-model size comparison in the overview multiplies the log-assets coefficient by the natural logarithm of two and by 100 to obtain percentage points.

The diagnostics report skewness before and after transformation and variance inflation factors (VIFs). Efficiency appears only in the skewness checks, so its VIF is blank. The supervision indicator comes from the workbook and has not been independently validated against a supervisory register.

## Full analysis

Keep the source workbooks in a folder outside the repository. The study uses the supplied daily returns in decimal units and the original bank ratios in percentage points. The source scripts identify the return exports as WRDS/Compustat data. The raw observations and individual bank results remain private.

| File | Sheet | Fields used |
| --- | --- | --- |
| `BANKS_EUROPE_WITH_ECB_SUPERVISED_DUMMY.xlsx` | `Sheet1` | ISIN, capital, assets, loan quality, liquidity, profitability, ownership, efficiency and ECB indicator |
| `daily_stock_returns_v3.xlsx` | `Results` | ISIN, trading date and daily bank return |
| `stoxx_600_daily_returns_v2.xlsx` | `Results` | Trading date and daily market return |

The [input definitions](analysis/event_study.py) list the required column names. With the workbooks in a sibling folder named `thesis-data`, run the following command from the repository root after installing the [dependencies](requirements.txt).

```bash
python3 analysis/run.py --data-dir ../thesis-data
```

The [runner](analysis/run.py) writes aggregate CSVs and the chart to `../local-results/`. The `private/` subfolder holds bank-level estimates, a size scatterplot and separate dated folders for 15 and 20 March. Keep this output outside the public project.

## Implementation notes

This portfolio edition consolidates the thesis scripts and uses NumPy and SciPy for the market model, HC3 covariance estimates and VIFs in place of the original statsmodels calls. It uses the supplied ECB indicator, checks for duplicate keys and requires complete three-day event windows. It applies the same dependence adjustment to both dates for comparability. All headline figures come from this run. The original workbooks and earlier script versions are excluded.
