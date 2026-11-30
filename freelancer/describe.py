"""Summarise the exposure scores: reliability, face validity, and the cells.

    python freelancer/describe.py
"""

import json
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

data = Path("data/freelancer")
posts = pd.read_json(data / "projects.jsonl", lines=True).set_index("id")
s = pd.read_json(data / "scores.jsonl", lines=True).set_index("id")
s = s.join(posts[["title", "description", "type", "budget_max_usd", "bid_count", "skills"]])
s["len"] = s.description.str.len()
s["n_decisions"] = s.decisions.str.len()
sw = s[s.task_type != "non_software"]

print(f"scored {len(s)}; software tasks {len(sw)} (rest are SEO, marketing etc. tagged as IT)\n")

print("== Test-retest (same post, different batch) ==")
rt = data / "scores_retest.jsonl"
if rt.exists():
    r = pd.read_json(rt, lines=True).set_index("id")
    j = s.join(r, rsuffix="_2", how="inner")
    for c in ["feasibility", "completeness", "completeness_share", "ai_drafted"]:
        print(f"  {c:20s} r = {j[c].corr(j[c + '_2']):.2f}   exact = {(j[c] == j[c + '_2']).mean():.0%}"
              f"   within 1 = {((j[c] - j[c + '_2']).abs() <= 1).mean():.0%}" if c != "completeness_share" else
              f"  {c:20s} r = {j[c].corr(j[c + '_2']):.2f}   mean |diff| = {(j[c] - j[c + '_2']).abs().mean():.2f}")
    print(f"  task_type            agree = {(j.task_type == j.task_type_2).mean():.0%}   (n = {len(j)})\n")

print("== Distributions, software tasks ==")
for c in ["feasibility", "completeness"]:
    print(f"  {c}:", sw[c].value_counts().sort_index().to_dict())
print("  task_type:", sw.task_type.value_counts().to_dict())
print("  client_assets:", sw.client_assets.value_counts().to_dict(), "\n")

print("== Correlations (software tasks) ==")
print(sw[["feasibility", "completeness", "completeness_share", "ai_drafted", "len", "budget_max_usd", "bid_count"]]
      .corr(method="spearman").round(2), "\n")

print("== By month (software tasks) ==")
print(sw.groupby("month").agg(n=("type", "size"), feasibility=("feasibility", "mean"),
                              completeness=("completeness", "mean"),
                              share_settled=("completeness_share", "mean"),
                              ai_drafted=("ai_drafted", "mean"),
                              hourly=("type", lambda x: (x == "hourly").mean())).round(2), "\n")
print("  completeness by month, human-drafted posts only (ai_drafted == 1):")
print(sw[sw.ai_drafted == 1].groupby("month").completeness.agg(["size", "mean"]).round(2), "\n")

sw = sw.assign(feas_hi=sw.feasibility >= 4, comp_hi=sw.completeness >= 3)
print("== Exposure cells: feasibility >= 4 x completeness >= 3 ==")
print(pd.crosstab([sw.feas_hi, sw.comp_hi], sw.month, margins=True))
print("\n  hourly share by cell:")
print(sw.groupby(["feas_hi", "comp_hi"]).type.apply(lambda x: (x == "hourly").mean()).round(2))
print("\n  median budget (USD) by cell:")
print(sw.groupby(["feas_hi", "comp_hi"]).budget_max_usd.median(), "\n")

print("== Feasibility by task type ==")
print(sw.groupby("task_type").feasibility.agg(["size", "mean"]).sort_values("mean").round(2), "\n")


def show(df, label):
    print(f"--- {label} ---")
    for i, row in df.iterrows():
        print(f"[{i}, {row.month}] F={row.feasibility} C={row.completeness} share={row.completeness_share}"
              f" {row.task_type} | {row.title}")
        print("   ", " ".join((row.description or "").split())[:260])
    print()


show(sw[(sw.feasibility >= 5) & (sw.completeness >= 4)].head(4), "high feasibility, complete spec")
show(sw[(sw.feasibility >= 4) & (sw.completeness <= 2)].head(4), "high feasibility, vague spec")
show(sw[sw.feasibility <= 1].head(3), "low feasibility")
