"""Two slide figures from analyze.py's output.

    python freelancer/figures.py   # writes data/freelancer/fig_*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

data = Path("data/freelancer")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = {"F 1-2": "#2a78d6", "F 3": "#eb6834", "F 4-5": "#1baf7a"}
LABEL = {"F 1-2": "Hard for an agent (1-2)", "F 3": "Maybe (3)", "F 4-5": "Agent-doable (4-5)"}

plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# 1. Volume index by feasibility group
v = pd.read_csv(data / "vol_by_feasibility.csv", index_col=0)
fig, ax = plt.subplots(figsize=(7, 4.2))
years = [int(c) for c in v.columns]
for g, row in v.iterrows():
    ax.plot(years, row.values, color=SERIES[g], lw=2, marker="o", ms=7,
            markeredgecolor=SURF, markeredgewidth=2, label=LABEL[g])
    ax.annotate(LABEL[g], (years[-1], row.values[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=10)
ax.axhline(100, color=INK2, lw=0.8, ls=":")
ax.set_xticks(years, [f"June {y}" for y in years])
ax.set_xlim(years[0] - 0.2, years[-1] + 1.2)
ax.set_ylabel("Software posts created (June 2023 = 100)")
ax.set_title("Software posts by how easily an agent could do them", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="lower left", fontsize=9)
style(ax)
fig.tight_layout()
fig.savefig(data / "fig_volume_by_feasibility.png", dpi=200)

# 2. Event study: post-level feasibility x year, and its interaction with
# completeness (PPML on cells; 95% CIs from the post bootstrap)
b = pd.read_csv(data / "boot.csv", index_col=0)
panels = [("vol F x", "Feasibility (1-5) x year", SERIES["F 1-2"]),
          ("vol FxC x", "Feasibility x completeness x year", SERIES["F 3"])]
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, (key, title, col) in zip(axes, panels):
    r = b[b.index.str.startswith(key + " ")].copy()
    r.index = [int(i[-4:]) for i in r.index]
    r.loc[2023] = [0, 0, 0, 0]
    r = r.sort_index()
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvspan(2024.5, 2026.5, color=GRID, alpha=0.5, lw=0)
    ax.vlines(r.index, r.ci_lo, r.ci_hi, color=col, lw=2)
    ax.plot(r.index, r.coef, "o", color=col, ms=8, markeredgecolor=SURF, markeredgewidth=2)
    ax.text(2024.6, 0.97, "coding agents arrive", transform=ax.get_xaxis_transform(),
            va="top", color=INK2, fontsize=9)
    ax.set_xticks(r.index, [f"Jun {str(y)[2:]}" for y in r.index])
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    style(ax)
axes[0].set_ylabel("Coefficient on log posts\n(PPML, 95% bootstrap CI)")
fig.suptitle("Agent-doable posts fall from 2025, and more when the spec is complete",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(data / "fig_event_study.png", dpi=200)
print("wrote", *sorted(p.name for p in data.glob("fig_*.png")))
