"""Market models, three-day abnormal returns and dependence-adjusted tests."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BANKS_FILE = "BANKS_EUROPE_WITH_ECB_SUPERVISED_DUMMY.xlsx"
STOCK_FILE = "daily_stock_returns_v3.xlsx"
INDEX_FILE = "stoxx_600_daily_returns_v2.xlsx"
ESTIMATION_START = "2022-03-22"
ESTIMATION_END = "2023-02-28"
EVENT_DATES = ("2023-03-15", "2023-03-20")
EVENT_WINDOW = (-1, 1)
ZERO_RETURN_THRESHOLD = 0.25
MIN_OBSERVATIONS = 30
MIN_DAILY_COVERAGE = 0.80

BANK_COLUMNS = [
    "ISIN Number", "CET1 Ratio", "Total Assets", "NPL", "Liquidity Cover Ratio",
    "Return on Avg Total Assets", "Investor Ownership", "ECB_supervised", "Efficiency Ratio",
]
STOCK_COLUMNS = {
    "(isin) International Security Identification Number": "ISIN",
    "(datadate) Data Date - Daily Prices": "date",
    "daily returns": "bank_return",
}
INDEX_COLUMNS = {
    "(datadate) Data Date - Index Daily": "date",
    "daily return": "market_return",
}


def read_input(path: Path, sheet: str, columns: dict) -> pd.DataFrame:
    """Read only the fields used by the analysis. Some export headers end in spaces."""
    table = pd.read_excel(path, sheet_name=sheet)
    table.columns = table.columns.str.strip()
    missing = set(columns) - set(table)
    if missing:
        raise ValueError(f"{path.name} is missing {sorted(missing)}")
    table = table[list(columns)].rename(columns=columns)
    if "ISIN" in table:
        table["ISIN"] = table["ISIN"].astype("string").str.strip().str.upper()
    if "date" in table:
        table["date"] = pd.to_datetime(table["date"], errors="raise").dt.normalize()
    keys = [key for key in ("ISIN", "date") if key in table]
    if table[keys].isna().any().any() or table.duplicated(keys).any():
        raise ValueError(f"{path.name} has a missing or duplicate key in {keys}")
    for col in table.columns.difference(keys):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    return table.replace([np.inf, -np.inf], np.nan)


def load_data(folder: Path):
    missing = [f for f in (BANKS_FILE, STOCK_FILE, INDEX_FILE) if not (folder / f).is_file()]
    if missing:
        raise FileNotFoundError("Missing private data files: " + ", ".join(missing))
    bank_fields = dict(zip(BANK_COLUMNS, ["ISIN", *BANK_COLUMNS[1:]]))
    banks = read_input(folder / BANKS_FILE, "Sheet1", bank_fields)
    stock = read_input(folder / STOCK_FILE, "Results", STOCK_COLUMNS)
    market = read_input(folder / INDEX_FILE, "Results", INDEX_COLUMNS).sort_values("date")
    # The workbook supplies the supervision indicator for each matched bank.
    if not banks["ECB_supervised"].dropna().isin([0, 1]).all():
        raise ValueError("ECB_supervised must be a binary indicator.")
    panel = stock.merge(banks[["ISIN"]], on="ISIN", how="inner", validate="m:1")
    panel = panel.merge(market, on="date", how="left", validate="m:1")
    print(f"Matched {panel.ISIN.nunique()} of {stock.ISIN.nunique()} return series "
          f"to {len(banks)} bank records.")
    return banks, panel, pd.DatetimeIndex(market["date"])


def estimate_models(panel: pd.DataFrame):
    """Fit a separate pre-event market model for each eligible bank."""
    estimation = panel.loc[panel["date"].between(ESTIMATION_START, ESTIMATION_END)]
    rows = []
    for isin, group in estimation.groupby("ISIN"):
        observed = group["bank_return"].dropna()
        if observed.eq(0).mean() > ZERO_RETURN_THRESHOLD:
            continue
        sample = group.dropna(subset=["bank_return", "market_return"])
        if len(sample) < MIN_OBSERVATIONS:
            continue
        fit = stats.linregress(sample["market_return"], sample["bank_return"])
        residuals = sample["bank_return"] - (fit.intercept + fit.slope * sample["market_return"])
        rows.append({
            "ISIN": isin, "alpha": fit.intercept, "beta": fit.slope,
            "r_squared": fit.rvalue ** 2, "beta_p_value": fit.pvalue,
            "n_estimation_obs": len(sample), "residual_sigma": residuals.std(ddof=1),
        })
    if len(rows) < 2:
        raise ValueError("Insufficient matched bank returns for market models.")
    models = pd.DataFrame(rows)
    fitted = panel.merge(models[["ISIN", "alpha", "beta"]], on="ISIN", validate="m:1")
    fitted["expected_return"] = fitted["alpha"] + fitted["beta"] * fitted["market_return"]
    fitted["abnormal_return"] = fitted["bank_return"] - fitted["expected_return"]
    return models, fitted


def get_trading_window(dates: pd.DatetimeIndex, event_date: str) -> pd.DatetimeIndex:
    """Use the nearest trading day on or after the event as day zero."""
    pos = dates.searchsorted(pd.Timestamp(event_date))
    start, end = pos + EVENT_WINDOW[0], pos + EVENT_WINDOW[1]
    if start < 0 or end >= len(dates):
        raise ValueError(f"Market calendar does not cover the window for {event_date}.")
    return dates[start:end + 1]


def event_study(fitted: pd.DataFrame, dates: pd.DatetimeIndex, event: str):
    """Compare the cross-sectional test with the crude dependence adjustment (CDA)."""
    window = get_trading_window(dates, event)
    # A bank must have all three observations to contribute a three-day CAR.
    sample = fitted.loc[fitted["date"].isin(window)]
    matrix = sample.pivot(index="date", columns="ISIN", values="abnormal_return")
    matrix = matrix.reindex(window).dropna(axis="columns")
    car = matrix.sum(axis=0).rename("CAR")
    if len(car) < 2 or car.std(ddof=1) <= 0:
        raise ValueError(f"Insufficient variation across complete observations for {event}.")
    daily = matrix.mean(axis=1).rename("aar")
    caar = car.mean()
    if not np.isclose(caar, daily.sum(), atol=1e-12, rtol=0):
        raise ArithmeticError("Mean CAR and the sum of daily average returns disagree.")

    # Estimate the volatility of the equally weighted bank portfolio before the event.
    est = fitted.loc[fitted["date"].between(ESTIMATION_START, ESTIMATION_END)
                     & fitted["ISIN"].isin(car.index)]
    aar = est.groupby("date")["abnormal_return"].agg(["mean", "count"])
    aar = aar.loc[aar["count"] >= np.ceil(MIN_DAILY_COVERAGE * len(car))]
    sigma = aar["mean"].std(ddof=1)
    df = len(aar) - 1
    if len(aar) < MIN_OBSERVATIONS or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Insufficient pre-event observations or variance for the CDA test.")
    se = sigma * np.sqrt(len(window))
    margin = stats.t.ppf(0.975, df=df) * se
    t_cda = caar / se
    cs = stats.ttest_1samp(car, 0)
    summary = {
        "event": event, "n_banks": len(car), "n_negative": int((car < 0).sum()),
        "caar": caar, "median_car": car.median(), "sd_car": car.std(ddof=1),
        "cross_sectional_t": cs.statistic, "cross_sectional_p": cs.pvalue,
        "cross_sectional_p_negative": stats.t.cdf(cs.statistic, len(car) - 1),
        "cda_days": len(aar), "cda_sigma_aar": sigma, "cda_t": t_cda,
        "cda_p": 2 * stats.t.sf(abs(t_cda), df=df), "cda_p_negative": stats.t.cdf(t_cda, df),
        "cda_ci_low": caar - margin, "cda_ci_high": caar + margin,
    }
    daily_cs = stats.ttest_1samp(matrix, 0, axis=1)
    daily_table = pd.DataFrame({
        "event": event, "date": window.strftime("%Y-%m-%d"),
        "trading_day": np.arange(EVENT_WINDOW[0], EVENT_WINDOW[1] + 1),
        "n_banks": len(car), "aar": daily.to_numpy(),
        "cross_sectional_t": daily_cs.statistic, "cross_sectional_p": daily_cs.pvalue,
        "cda_t": daily.to_numpy() / sigma,
        "cda_p": 2 * stats.t.sf(abs(daily.to_numpy() / sigma), df=df),
    })
    return summary, daily_table, car, matrix, aar
