"""An aggregate chart for readers and a bank-level size plot for local use."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
from scipy import stats


INK = "#172E46"
MUTED = "#485F73"
RULE = "#DCE4EA"
EVENTS = {
    "2023-03-15": ("Confidence shock", "14–16 March", "#A9412A"),
    "2023-03-20": ("UBS takeover news", "17–21 March", "#00776D"),
}


def percent(value):
    return f"{value:+.2%}".replace("-", "−")


def plot_events(summary, path):
    """Show the estimate and CDA interval on one common scale."""
    rows = summary.set_index("event").loc[list(EVENTS)]
    fig = plt.figure(figsize=(11, 4.5), facecolor="white")
    fig.text(.035, .882, "European bank returns around the Credit Suisse crisis",
             size=18, color=INK, weight="bold")
    fig.text(.035, .785, "Mean three-day cumulative abnormal return with 95% confidence intervals",
             fontsize=12, color=MUTED)

    ax = fig.add_axes([.285, .25, .49, .44])
    ax.set_ylim(-.5, 1.5)
    low = min(-.06, rows.cda_ci_low.min())
    high = max(.04, rows.cda_ci_high.max())
    ax.set_xlim(low - .006, high + .006)
    ax.xaxis.set_major_locator(mtick.MultipleLocator(.02))
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(axis="x", colors=MUTED, labelsize=11, length=0, pad=8)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=RULE, linewidth=.9)
    ax.axvline(0, color=INK, linewidth=1.15, linestyle=(0, (3, 3)))
    for y, (date, row) in zip([1, 0], rows.iterrows()):
        label, dates, color = EVENTS[date]
        fig_y = .25 + .44 * (y + .5) / 2
        fig.text(.035, fig_y + .018, label, size=13, weight="bold", color=INK)
        fig.text(.035, fig_y - .047, dates + " 2023", size=11, color=MUTED)
        ax.errorbar(row.caar, y, xerr=[[row.caar - row.cda_ci_low], [row.cda_ci_high - row.caar]],
                    fmt="o", ms=11, color=color, lw=2.6, capsize=7, capthick=2, zorder=4)
        fig.text(.965, fig_y + .01, percent(row.caar), ha="right", size=18, weight="bold", color=color)
        fig.text(.965, fig_y - .05, f"p = {row.cda_p:.3f}", ha="right", size=11, color=MUTED)
    n = rows.n_banks.astype(int).to_list()
    sample = f"{n[0]} banks per window" if n[0] == n[1] else f"{n[0]} and {n[1]} banks"
    fig.text(.035, .045, f"{sample}  ·  STOXX Europe 600 market model  ·  Two-sided tests adjusted for bank co-movement",
             size=10, color=MUTED)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_size(samples, path):
    """Keep matched bank observations and the fitted lines in the private output."""
    paired = samples["2023-03-15"][["log_assets", "CAR"]].rename(columns={"CAR": "2023-03-15"})
    paired = paired.join(samples["2023-03-20"]["CAR"].rename("2023-03-20"), how="inner").dropna()
    x = paired["log_assets"].to_numpy()
    x_line = np.linspace(x.min(), x.max(), 100)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, (date, (label, dates, color)) in zip(axes, EVENTS.items()):
        y = paired[date].to_numpy()
        fit = stats.linregress(x, y)
        ax.axhline(0, lw=1, color=MUTED, linestyle="--")
        ax.scatter(x, y, color=color, alpha=.62, s=32, edgecolors="none")
        ax.plot(x_line, fit.intercept + fit.slope * x_line, color=color, lw=2.1)
        ax.set_title(f"{label}  ·  {dates} 2023", color=INK, loc="left", size=12, pad=12)
        ax.set_xlabel("Natural logarithm of total assets")
        ax.yaxis.set_major_locator(mtick.MultipleLocator(.02))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(.03, .045, f"Slope = {fit.slope * 100:+.2f} pp   |   R² = {fit.rvalue**2:.3f}",
                transform=ax.transAxes, fontsize=10, color=INK,
                bbox={"boxstyle": "round,pad=.3", "facecolor": "white", "edgecolor": "none"})
    axes[0].set_ylabel("Three-day cumulative abnormal return")
    fig.suptitle(f"Bank size and abnormal returns across {len(paired)} banks", color=INK,
                 fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)
