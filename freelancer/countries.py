"""Who loses the agent-doable work? Clients and freelancers by country.

Run after analyze.py (reads analysis_posts.jsonl) and fetch_bids.py.

    python freelancer/countries.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
data = Path("data/freelancer")

SOUTH_ASIA = {"India", "Pakistan", "Bangladesh", "Sri Lanka", "Nepal"}
HIGH_INCOME = {"United States", "United Kingdom", "Canada", "Australia", "New Zealand", "Ireland",
               "Germany", "France", "Netherlands", "Belgium", "Switzerland", "Austria", "Italy", "Spain",
               "Portugal", "Sweden", "Norway", "Denmark", "Finland", "Israel", "Singapore", "Japan",
               "South Korea", "Hong Kong", "United Arab Emirates", "Saudi Arabia", "Qatar", "Kuwait",
               "Luxembourg", "Iceland", "Bahrain"}


def region(c):
    if not c:
        return "unknown"
    if c in SOUTH_ASIA:
        return "South Asia"
    return "High income" if c in HIGH_INCOME else "Other"


sw = pd.read_json(data / "analysis_posts.jsonl", lines=True)
posts = pd.read_json(data / "projects.jsonl", lines=True)[["id", "owner_country"]]
sw = sw.drop(columns=[c for c in ["owner_country"] if c in sw]).merge(posts, on="id", how="left")
sw["client"] = sw.owner_country.map(region)
sw["Fg"] = np.where(sw.F_hi, "F 4-5", np.where(sw.feasibility == 3, "F 3", "F 1-2"))

print("== Clients: software posts by client region (share of posts) ==")
print(pd.crosstab(sw.year, sw.client, normalize="index").round(2), "\n")
print("  estimated posts, June 2023 = 100, by client region x feasibility")
v = sw[sw.client != "unknown"].pivot_table(index=["client", "Fg"], columns="year", values="w", aggfunc="sum")
print((v.div(v[2023], axis=0) * 100).round(0), "\n")
c = sw[sw.client.isin(["South Asia", "High income"])].groupby(["client", "feasibility", "year"]).w.sum() \
    .unstack(fill_value=0).stack().rename("N").reset_index()
c["hi"] = (c.client == "High income").astype(int)
for t in (2024, 2025, 2026):
    c[f"F_x_{t}"] = c.feasibility * (c.year == t)
    c[f"FH_x_{t}"] = c.feasibility * c.hi * (c.year == t)
m = smf.glm("N ~ C(client):C(feasibility) + C(client):C(year) + F_x_2024 + F_x_2025 + F_x_2026"
            " + FH_x_2024 + FH_x_2025 + FH_x_2026", c, family=sm.families.Poisson()).fit(cov_type="HC1")
print("  PPML: feasibility x year, and its difference for high-income clients (FH)")
print(m.summary2().tables[1].filter(like="_x_", axis=0).iloc[:, [0, 1, 3]].round(3), "\n")

bf = data / "bids.jsonl"
if not bf.exists():
    raise SystemExit("no bids.jsonl yet")
b = pd.read_json(bf, lines=True).drop_duplicates("bid_id")  # an interrupted fetch can repeat a project
b = b[~b.retracted.fillna(False).astype(bool)]
b["region"] = b.country.map(region)
b = b.merge(sw[["id", "year", "month", "w", "feasibility", "F_hi", "Fg", "task_type", "C_hi", "client",
                "budget_max_usd", "bid_count", "type"]], left_on="project_id", right_on="id")
b["sa"] = (b.region == "South Asia").astype(int)
b["new"] = (b.reviews.fillna(0) == 0).astype(int)
b["rel_amount"] = np.log(b.amount.clip(lower=1) / b.budget_max_usd.clip(lower=1))
got = b.groupby("project_id").size()
print(f"== Freelancers: {len(b):,} bids on {b.project_id.nunique():,} projects "
      f"({got.sum() / sw.set_index('id').loc[got.index].bid_count.sum():.0%} of listed bids) ==\n")

print("  bidder region shares by year")
print(pd.crosstab(b.year, b.region, normalize="index").round(3), "\n")
print("  South Asian share of bids, by feasibility group and year")
print(b.pivot_table(index="Fg", columns="year", values="sa", aggfunc="mean").round(3), "\n")
print("  share of bids from freelancers with no reviews, by feasibility group and year")
print(b.pivot_table(index="Fg", columns="year", values="new", aggfunc="mean").round(3), "\n")

for t in (2024, 2025, 2026):
    b[f"F_x_{t}"] = b.feasibility * (b.year == t)
rhs = "C(task_type) + C(year) + feasibility + F_x_2024 + F_x_2025 + F_x_2026"
for y, label in [("sa", "South Asian bidder"), ("new", "bidder has no reviews"),
                 ("rel_amount", "log(bid / client's max budget)")]:
    d = b.dropna(subset=[y])
    m = smf.ols(f"{y} ~ {rhs}", d).fit(cov_type="cluster", cov_kwds={"groups": d.project_id})
    print(f"  bid level: {label}  (n = {int(m.nobs):,}, SE clustered by project)")
    print(m.summary2().tables[1].loc[["feasibility", "F_x_2024", "F_x_2025", "F_x_2026"]]
          .iloc[:, [0, 1, 3]].round(3).to_string(), "\n")

print("  bids per post by bidder region (PPML on posts, feasibility x year)")
per = b.groupby(["project_id", "region"]).size().unstack(fill_value=0)
pp = sw.set_index("id").loc[per.index][["year", "feasibility", "task_type"]].join(per)
for t in (2024, 2025, 2026):
    pp[f"F_x_{t}"] = pp.feasibility * (pp.year == t)
for r in ["South Asia", "High income", "Other"]:
    if r in pp:
        pp["y"] = pp[r]
        try:
            m = smf.glm(f"y ~ {rhs}", pp, family=sm.families.Poisson()).fit(cov_type="HC1")
            print(f"   {r:12s}", m.summary2().tables[1].loc[["F_x_2024", "F_x_2025", "F_x_2026"]]
                  .iloc[:, [0, 3]].round(3).to_dict("index"))
        except Exception as e:
            print(f"   {r:12s} not estimable yet ({e})")

print("\n  awarded bids:", int((b.award_status == "awarded").sum()), "| by region:",
      b[b.award_status == "awarded"].region.value_counts().to_dict())
