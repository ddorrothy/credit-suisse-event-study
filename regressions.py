"""Bank characteristics, nested OLS models with HC3 errors, and diagnostics."""

import numpy as np
import pandas as pd
from scipy import stats


FIELDS = {
    "CET1 Ratio": "cet1", "Total Assets": "assets", "NPL": "npl",
    "Liquidity Cover Ratio": "lcr", "Return on Avg Total Assets": "roa",
    "Investor Ownership": "inst_ownership", "ECB_supervised": "ecb_supervised",
    "Efficiency Ratio": "efficiency",
}
MODELS = {
    1: ["cet1"],
    2: ["cet1", "log_assets"],
    3: ["cet1", "log_assets", "ecb_supervised"],
    4: ["cet1", "log_assets", "log_npl", "lcr", "roa", "inst_ownership", "ecb_supervised"],
}


def regression_data(banks: pd.DataFrame, car: pd.Series) -> pd.DataFrame:
    data = banks.set_index("ISIN")[list(FIELDS)].rename(columns=FIELDS)
    data = data.join(car, how="inner", validate="1:1")
    for column in ("assets", "npl"):
        if (data[column] <= 0).any():
            raise ValueError(f"Nonpositive value in {column} cannot be logged.")
        data["log_" + column] = np.log(data[column])
    return data


def run_hc3_ols(data: pd.DataFrame, number: int, event: str) -> pd.DataFrame:
    """Use the complete cases for each specification, as in the thesis regressions."""
    predictors = MODELS[number]
    sample = data[["CAR", *predictors]].dropna()
    y = sample["CAR"].to_numpy()
    x = np.column_stack([np.ones(len(sample)), sample[predictors].to_numpy()])
    n, k = x.shape
    if n <= k or np.linalg.matrix_rank(x) < k or np.ptp(y) == 0:
        raise ValueError(f"Model {number} requires more observations and full column rank.")

    # X = QR. The diagonal of the OLS hat matrix equals the squared row norms of Q.
    q, r = np.linalg.qr(x, mode="reduced")
    coefficient = np.linalg.solve(r, q.T @ y)
    residual = y - x @ coefficient
    leverage = (q ** 2).sum(axis=1)
    if (leverage >= 1 - 1e-12).any():
        raise ValueError("HC3 is undefined for an observation with unit leverage.")
    # HC3 weights each residual by the inverse of one minus its leverage.
    influence = np.linalg.solve(r, q.T) * (residual / (1 - leverage))
    covariance = influence @ influence.T
    se = np.sqrt(np.diag(covariance))
    z = coefficient / se
    r_squared = 1 - residual @ residual / ((y - y.mean()) @ (y - y.mean()))
    slopes = coefficient[1:]
    f_stat = slopes @ np.linalg.solve(covariance[1:, 1:], slopes) / (k - 1)
    return pd.DataFrame({
        "event": event, "model": number, "term": ["intercept", *predictors],
        "coefficient": coefficient, "hc3_se": se, "z": z, "p": 2 * stats.norm.sf(abs(z)),
        "n": n, "r_squared": r_squared,
        "adjusted_r_squared": 1 - (1 - r_squared) * (n - 1) / (n - k),
        "robust_f": f_stat, "robust_f_p": stats.f.sf(f_stat, k - 1, n - k),
    })


def diagnostics(data: pd.DataFrame, event: str) -> pd.DataFrame:
    """Report VIFs and changes in skewness on the full-model sample."""
    features = MODELS[4]
    full = data.dropna(subset=["CAR", *features])
    # With an intercept the VIFs are the diagonal of the inverse correlation matrix.
    vif = dict(zip(features, np.diag(np.linalg.inv(full[features].corr().to_numpy()))))
    rows = []
    for term in [*features, "efficiency"]:
        raw = term.removeprefix("log_")
        rows.append({
            "event": event, "term": term, "n": full[term].count(),
            "skewness_raw": full[raw].skew(), "skewness_used": full[term].skew(),
            "vif": vif.get(term, np.nan),
        })
    return pd.DataFrame(rows)
