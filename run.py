"""Run with no arguments to verify the published summaries and rebuild the main chart."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from event_study import EVENT_DATES, estimate_models, event_study, load_data
from figures import plot_events, plot_size
from regressions import MODELS, diagnostics, regression_data, run_hc3_ols


ROOT = Path(__file__).resolve().parents[1]


def full_analysis(folder: Path, output: Path):
    banks, panel, dates = load_data(folder)
    models, fitted = estimate_models(panel)
    private = output / "private"
    private.mkdir(parents=True, exist_ok=True)
    models.to_csv(private / "market_models.csv", index=False)

    summaries, days, regressions, checks, samples = [], [], [], [], {}
    for event in EVENT_DATES:
        summary, daily, car, ar, estimation_aar = event_study(fitted, dates, event)
        summaries.append(summary)
        days.append(daily)
        sample = regression_data(banks, car)
        samples[event] = sample
        regressions.extend(run_hc3_ols(sample, i, event) for i in MODELS)
        checks.append(diagnostics(sample, event))

        # Separate dated outputs prevent the second event from overwriting the first.
        directory = private / event
        directory.mkdir(exist_ok=True)
        sample.to_csv(directory / "bank_cars.csv")
        ar.to_csv(directory / "abnormal_returns.csv")
        estimation_aar.to_csv(directory / "estimation_aar.csv")
    plot_size(samples, private / "size_vs_car.png")
    return {
        "events": pd.DataFrame(summaries),
        "daily": pd.concat(days, ignore_index=True),
        "regressions": pd.concat(regressions, ignore_index=True),
        "diagnostics": pd.concat(checks, ignore_index=True),
    }


def verify(tables):
    """Reconstruct the headline results using only the aggregate tables."""
    events = tables["events"].set_index("event")
    if sorted(events.index) != list(EVENT_DATES):
        raise ValueError("Expected one summary for each event date.")
    for date, row in events.iterrows():
        days = tables["daily"].query("event == @date").sort_values("trading_day")
        if days.trading_day.tolist() != [-1, 0, 1] or not days.n_banks.eq(row.n_banks).all():
            raise ValueError(f"Inconsistent event window for {date}.")
        if days.date.iloc[1] != date:
            raise ValueError(f"Incorrect central trading day for {date}.")
        caar = days.aar.sum()
        se = row.cda_sigma_aar * np.sqrt(len(days))
        df = row.cda_days - 1
        margin = stats.t.ppf(.975, df) * se
        p = 2 * stats.t.sf(abs(caar / se), df)
        np.testing.assert_allclose(
            [row.caar, row.cda_t, row.cda_p, row.cda_ci_low, row.cda_ci_high],
            [caar, caar / se, p, caar - margin, caar + margin], rtol=1e-8, atol=1e-12,
        )
        reg = tables["regressions"].query("event == @date")
        for number, terms in MODELS.items():
            spec = reg.loc[reg.model == number]
            if spec.term.tolist() != ["intercept", *terms] or (spec.n > row.n_banks).any():
                raise ValueError(f"Inconsistent model {number} for {date}.")
        np.testing.assert_allclose(reg.coefficient / reg.hc3_se, reg.z, rtol=1e-8)
        np.testing.assert_allclose(2 * stats.norm.sf(abs(reg.z)), reg.p, rtol=1e-8, atol=1e-12)
        diag = tables["diagnostics"].query("event == @date").set_index("term")
        if not diag.loc[MODELS[4], "vif"].ge(1 - 1e-10).all():
            raise ValueError(f"Invalid variance inflation factor for {date}.")
        print(f"{date}   {int(row.n_banks)} banks   CAAR {caar:+.2%}   CDA p = {p:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory containing the three private workbooks")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "local-results")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("Choose an output directory outside the repository to keep bank data private.")
    if args.data_dir:
        inputs = args.data_dir.resolve()
        if ROOT in inputs.parents or ROOT == inputs:
            parser.error("Keep the three private workbooks outside the repository.")
        tables = full_analysis(inputs, output)
        print("Re-estimated from the local workbooks.")
    else:
        print("Checking aggregate results only. Bank-level estimation requires --data-dir.")
        tables = {name: pd.read_csv(ROOT / "results" / f"{name}.csv")
                  for name in ("events", "daily", "regressions", "diagnostics")}
    verify(tables)
    output.mkdir(parents=True, exist_ok=True)
    if args.data_dir:
        for name, table in tables.items():
            table.to_csv(output / f"{name}.csv", index=False, float_format="%.13g")
    plot_events(tables["events"], output / "event_windows.png")
    print(f"Checks passed. Chart saved in {output}")


if __name__ == "__main__":
    main()
