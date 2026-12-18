# How did European bank stocks respond to the Credit Suisse crisis?

**Darya Klincheva** · Bachelor’s thesis · Python event study

Over the three trading days around 15 March 2023, **65 of 77 European bank stocks** earned less than their historical relationship with the market predicted. The average shortfall was **3.21 percentage points**. How strong was the evidence for a rebound around the UBS takeover announcement?

![Mean three-day abnormal returns were −3.21% around 15 March and +1.48% around 20 March. Only the first 95% confidence interval excludes zero.](results/event_windows.png)

The average abnormal return around the takeover announcement was **+1.48%**. A test treating each bank as independent gave a p-value below 0.001. Once I accounted for how bank stocks tend to move together, the p-value rose to **0.251**. Only the earlier decline remained statistically significant at the 5% level.

## Did better-capitalised banks fare better?

I compared banks using their Common Equity Tier 1 (CET1) capital ratios. For the first window, I estimated how much the three-day abnormal return differed for each additional percentage point (pp) of CET1 capital relative to risk-weighted assets.

| Controls in the regression | Estimated difference | Two-sided p-value |
| --- | ---: | ---: |
| None | +0.27 pp | 0.035 |
| Bank size | +0.18 pp | 0.118 |
| Bank size and ECB supervision | +0.20 pp | 0.091 |
| All six controls | +0.25 pp | 0.103 |

The estimated association stayed positive. Adding bank size alone raised the p-value above 0.05. In the full model, a doubling of total assets was associated with a **0.46 percentage point decrease** in abnormal return, holding other characteristics constant (p = 0.025).

The two windows coincided with wider banking stress. These estimates describe associations and cannot isolate the effect of Credit Suisse news from other events.

## How I analysed the data

I matched stock returns to bank fundamentals by security identifier, estimated a market model for each bank using the STOXX Europe 600, and summed the differences between observed and expected returns over each window. I then compared two tests of average performance and fitted four regressions with HC3 robust standard errors.

[Study design and data](METHODS.md) · [Event study](analysis/event_study.py) · [Regression code](analysis/regressions.py) · [Charts](analysis/figures.py)

[Event results](results/events.csv) · [Daily results](results/daily.csv) · [Regression estimates](results/regressions.csv) · [Model diagnostics](results/diagnostics.csv)

## Recreate the chart

With Python 3.12, run these commands from the repository root in a virtual environment.

```bash
python3 -m pip install -r requirements.txt
python3 analysis/run.py
```

This checks the aggregate tables and rebuilds the chart in a neighbouring folder called `local-results`. The [full analysis](METHODS.md#full-analysis) requires the three original Excel workbooks, which are excluded from this repository.

**Original thesis code by Darya Klincheva.** This portfolio edition organises the two event dates into one reproducible workflow.
