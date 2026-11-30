"""Facts from the Freelancer.com data for the incomplete-contracting proposal (student software firms).

Posts up to June 2025 only, before AI-written posts and the new posting flow change the text.

1. Hire rate of software posts by how much the post leaves open (bid subsample: did any bid win?).
2. Contracts that outgrow their price or fail: client-panel hires, paid vs. agreed bid and incomplete jobs, by
   how much the post left open.
3. New sellers: win rate per bid by the bidder's past reviews, India vs. elsewhere, raw and within post.
4. What posts leave open, by task type: decisions the post neither settles nor lets a builder infer, grouped.

    python freelancer/proposal_facts.py      # tables to stdout, CSVs to data/freelancer/proposal/
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_contract import monthly
from analyze_revealed import client_hires, fe_ols

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
D = "data/freelancer/"
OUT = Path(D + "proposal")
CUT = "2025-07"
GROUPS = [  # first match wins
    ("integrations & payments", r"integrat|\bapi\b|payment|gateway|third.party|sync|login|auth|sign.?in"),
    ("look & design", r"design|visual|look|style|colou?r|theme|layout|brand|\bui\b|\bux\b|logo|font"),
    ("platform & tech", r"platform|cms|stack|framework|language|version|technolog|hosting|server|domain|android|\bios\b|"
                        r"device|wordpress|shopify|database|browser"),
    ("content & data", r"content|copy|text|image|photo|data|field|product|catalog|record|input|source"),
    ("delivery & acceptance", r"accept|done|test|deliver|handover|document|support|maintenance|training|format|"
                              r"timeline|milestone"),
    ("scope & features", r""),
]


def group(d):
    for g, pat in GROUPS:
        if re.search(pat, d, re.I):
            return g


def main():
    OUT.mkdir(exist_ok=True)
    x = monthly()
    sw = x[(x.set == "software") & (x.month < CUT)].copy()
    sw["tt"] = sw.task_type_old if "task_type_old" in sw else sw.task_type
    sw["open_t"] = pd.qcut(sw.open_space.rank(method="first"), 3, labels=["few open", "some open", "many open"])

    # 1. hire rate
    b = pd.read_json(D + "monthly/bids.jsonl", lines=True)
    aw = b.groupby("project_id").award_status.agg(lambda s: (s == "awarded").any()).astype(int).rename("hired")
    rev = b.groupby("project_id").award_status.agg(lambda s: (s == "revoked").any()).astype(int).rename("revoked")
    h = sw.merge(pd.concat([aw, rev], axis=1).rename_axis("id").reset_index(), on="id")
    f1 = h.groupby("contr").agg(posts=("hired", "size"), hired=("hired", "mean")).reset_index()
    print(f"== 1. Software posts ending in a hire, 2022 to June 2025 ({len(h):,} posts with bids) ==")
    print(f1.round(3).to_string(index=False))
    m = fe_ols("hired ~ contr + C(effort_n) + C(feasibility)", h.assign(g=h.tt), g="g")
    print(f"per contractibility point, task-type FE, effort and feasibility fixed: {m.params['contr']:+.3f} "
          f"({m.bse['contr']:.3f})")
    m2 = fe_ols("hired ~ open_space + C(effort_n) + C(feasibility)", h.assign(g=h.tt), g="g")
    print(f"per open-space point (cost-weighted open decisions, mean {h.open_space.mean():.1f}): "
          f"{m2.params['open_space']:+.4f} ({m2.bse['open_space']:.4f})")
    m3 = fe_ols("hired ~ C(open_t) + C(effort_n) + C(half)", h.assign(g=h.tt), g="g")
    k = "C(open_t)[T.many open]"
    print(f"most vs. least open third, task-type FE, effort and half-year fixed: {m3.params[k]:+.3f} ({m3.bse[k]:.3f})")
    print(f"awards revoked: {h.revoked.sum()} of {h.hired.sum() + h.revoked.sum()} posts with an award or revocation\n")
    f1.to_csv(OUT / "hire_by_contractibility.csv", index=False)

    # 2. contracts that outgrow their price or fail
    c = client_hires()
    c = c[c.month < CUT].copy()
    r = pd.read_json(D + "reviews/clients.jsonl", lines=True)
    r = r[r.role == "freelancer"].drop_duplicates("project_id")
    r["incomplete"] = (r.review_project_status != "complete").astype(float)
    c = c.merge(r[["project_id", "incomplete"]].rename(columns={"project_id": "id"}), on="id", how="left")
    ok = c.growth.notna()
    c["short"] = np.where(ok, (c.paid_amount < 0.95 * c.bid_amount).astype(float), np.nan)
    c["open_t"] = pd.qcut(c.open_space.rank(method="first"), 3, labels=["few open", "some open", "many open"])
    f2 = c.groupby("open_t")[["growth", "short", "incomplete"]].mean().reset_index()
    f2["n_fixed"] = c[ok].groupby("open_t").size().values
    print(f"== 2. Client-panel software hires, 2019 to June 2025 ({len(c):,} hires, {ok.sum():,} fixed-price "
          "with bid and paid) ==")
    print(f"all: paid > 1.05 x bid {c.growth.mean():.3f}, paid < 0.95 x bid {c.short.mean():.3f}, "
          f"incomplete {c.incomplete.mean():.3f}")
    print(f2.round(3).to_string(index=False))
    for y in ["growth", "short", "incomplete"]:
        d = c.dropna(subset=[y])
        m = fe_ols(f"{y} ~ open_space + C(effort_n) + C(feasibility) + C(year)", d)
        print(f"  {y} per open-space point, client FE: {m.params['open_space']:+.4f} ({m.bse['open_space']:.4f})")
        m = fe_ols(f"{y} ~ C(open_t) + C(task_type) + C(effort_n) + C(year)", d)
        k = "C(open_t)[T.many open]"
        print(f"  {y}, most vs. least open third, client FE, task type, effort, year fixed: "
              f"{m.params[k]:+.3f} ({m.bse[k]:.3f})")
    print()
    f2.to_csv(OUT / "outcomes_by_open.csv", index=False)
    # one file for the figure: the three outcomes by third of open space
    fig = pd.concat([h.groupby("open_t").hired.mean().rename("hired"), f2.set_index("open_t")[["short", "incomplete"]]],
                    axis=1)
    fig.rename_axis("open_t").reset_index().to_csv(OUT / "fig_outcomes_by_open.csv", index=False)

    # 3. new sellers
    b = b[b.retracted != True].copy()
    b["won"] = (b.award_status.isin(["awarded", "revoked"])).astype(float)
    b["exp"] = pd.cut(b.reviews.fillna(0), [-1, 0, 5, 20, 100, 1e9], labels=["0", "1-5", "6-20", "21-100", "100+"])
    b["india"] = np.where(b.country_code == "in", "India", "elsewhere")
    f3 = b.groupby(["exp", "india"]).agg(bids=("won", "size"), win_per_1000=("won", "mean")).reset_index()
    f3["win_per_1000"] *= 1000
    print(f"== 3. Win rate per 1,000 bids by the bidder's past reviews ({len(b):,} bids on {b.project_id.nunique():,} posts) ==")
    print(f3.round(2).to_string(index=False))
    for e in ["1-5", "6-20", "21-100", "100+"]:
        b[f"e_{e}"] = (b.exp == e).astype(float)
    m = fe_ols("won ~ " + " + ".join(f"Q('e_{e}')" for e in ["1-5", "6-20", "21-100", "100+"]) + " + np.log(amount.clip(1))",
               b.assign(g=b.project_id), g="g")
    print("within post, vs. no reviews (per 1,000 bids):",
          {k: f"{1000 * m.params[k]:+.1f} ({1000 * m.bse[k]:.1f})" for k in m.params.index if k.startswith("Q(")},
          f"base {1000 * b[b.exp == '0'].won.mean():.1f}\n")
    f3.to_csv(OUT / "win_by_reviews.csv", index=False)

    # 4. what posts leave open
    rows = []
    for _, p in sw.iterrows():
        for d in p.decisions:
            rows.append({"id": p.id, "tt": p.tt, "group": group(d["decision"]),
                         "open": d["settled"] != "yes" and d["inferable"] == "no",
                         "high": d["cost_if_wrong"] == "high"})
    dd = pd.DataFrame(rows)
    per_post = dd.groupby(["id", "tt", "group"]).open.any().unstack(fill_value=False)
    keep = ["new_website", "new_web_app", "new_mobile_app", "modify_existing", "integration_api",
            "scraping_automation"]
    f4 = per_post.groupby("tt").mean().loc[keep].round(3)
    f4.insert(0, "posts", per_post.groupby("tt").size().loc[keep])
    print("== 4. Share of software posts leaving a decision of each kind open (not settled, not inferable) ==")
    print(f4.to_string(), "\n")
    print("decisions by group:", dd.group.value_counts(normalize=True).round(3).to_dict())
    print("open decisions per post:", round(dd.groupby("id").open.sum().mean(), 2),
          "; high-cost open per post:", round((dd.open & dd.high).groupby(dd.id).sum().mean(), 2))
    f4.to_csv(OUT / "open_by_tasktype.csv")


if __name__ == "__main__":
    main()
