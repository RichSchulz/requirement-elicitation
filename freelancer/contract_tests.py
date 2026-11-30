"""Second try at contractibility: the tests pre-specified in README.md (7 Nov 2026).

1. Interaction: feasibility gradient in high- vs. low-contractibility software posts.
2. Contractibility fixed before the text changed: 2022-23 means by task cell (task type x effort), from the LLM
   score and from bid dispersion. PPML per SD, holding feasibility and effort fixed.
3. Bid dispersion per post: validation against the text score, then the event study.
4. Contracting outcomes of the hires that remain: client panel, within client; award rate on the monthly sample.

Signs: every contractibility measure is oriented so that higher = more contractible. The contracts story
predicts negative coefficients from 2025b in tests 1-3 (contractible work falls more).

    python freelancer/contract_tests.py
"""

import warnings

import numpy as np
import pandas as pd

from analyze_communication import UNDERSTAND
from analyze_contract import es, monthly, table
from analyze_revealed import client_hires, fe_ols, years

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
D = "data/freelancer/"
PRE = ["2022a", "2022b", "2023a", "2023b"]
LATE = ["2025b", "2026a", "2026b"]


def cell_mean(d, col, min_n=10):
    """2022-23 weighted mean of col by task type x effort; task-type mean where a cell has fewer than min_n posts."""
    p = d[d.half.isin(PRE)].dropna(subset=[col])
    wm = lambda g: np.average(g[col], weights=g.w)
    cell = p.groupby(["tt", "effort_n"]).apply(wm).rename("cell")
    n = p.groupby(["tt", "effort_n"]).size().rename("n")
    tt = p.groupby("tt").apply(wm).rename("ttm")
    out = d[["tt", "effort_n"]].merge(cell, on=["tt", "effort_n"], how="left").merge(n, on=["tt", "effort_n"],
                                                                                       how="left").merge(tt, on="tt",
                                                                                                         how="left")
    v = np.where(out.n.fillna(0) >= min_n, out.cell, out.ttm)
    v = (v - np.nanmean(v[d.half.isin(PRE).values])) / np.nanstd(v[d.half.isin(PRE).values])
    return pd.Series(np.round(v, 2), index=d.index)


def bid_dispersion():
    """SD of log bid amounts per fixed-price post with 5+ live bids, and the monthly bid subsample's weights."""
    b = pd.read_json(D + "monthly/bids.jsonl", lines=True)
    b = b[(b.retracted != True) & (b.amount > 0)]
    g = b.groupby("project_id")
    disp = pd.DataFrame({"bid_sd": g.amount.apply(lambda a: np.log(a).std()), "n_bids": g.size(),
                         "awarded": g.award_status.apply(lambda s: (s == "awarded").any()).astype(int)})
    return disp.rename_axis("id").reset_index()


def diff(a, b):
    return pd.DataFrame({"coef": a.coef - b.coef, "se": np.sqrt(a.se ** 2 + b.se ** 2)})


def main():
    x = monthly()
    sw = x[x.set == "software"].copy()
    sw["tt"] = sw.task_type_old if "task_type_old" in sw else sw.task_type
    sw = sw.reset_index(drop=True)

    # bid dispersion, posts in the bid subsample (150 random posts a month, all categories)
    bd = bid_dispersion()
    p = pd.read_json(D + "monthly/projects.jsonl", lines=True)[["id", "type", "month"]]
    n_bid_month = p.merge(bd, on="id").groupby("month").size()
    n_month = p.groupby("month").size()
    sw = sw.merge(bd, on="id", how="left")
    sw["bid_sd"] = np.where((sw.type == "fixed") & (sw.n_bids >= 5), sw.bid_sd, np.nan)
    sw["neg_bid_sd"] = -sw.bid_sd  # higher = bidders agree on cost = more contractible

    sw["cC"] = cell_mean(sw, "contr")
    sw["cB"] = cell_mean(sw, "neg_bid_sd", min_n=8)
    print(f"{len(sw):,} software posts; {sw.bid_sd.notna().sum():,} fixed-price with 5+ bids "
          f"({sw[sw.half.isin(PRE)].bid_sd.notna().sum():,} in 2022-23)")
    print("cell measures, correlation across posts:", round(sw[["cC", "cB"]].corr().iloc[0, 1], 2), "\n")

    print("== 1. Interaction: feasibility | effort, by contractibility (high minus low < 0 supports) ==")
    rows = {}
    for lab, hi, d in [("cell LLM score (2022-23)", sw.cC > sw[sw.half.isin(PRE)].cC.median(), sw),
                       ("cell bid dispersion (2022-23)", sw.cB > sw[sw.half.isin(PRE)].cB.median(), sw),
                       ("post score, to June 2025", sw.contr >= 4, sw[sw.month < "2025-07"])]:
        hi = hi.loc[d.index]
        a, b = es(d[hi], "feasibility", ["effort_n"]), es(d[~hi], "feasibility", ["effort_n"])
        rows[f"{lab}: high C"] = a
        rows[f"{lab}: low C"] = b
        rows[f"{lab}: high - low"] = diff(a, b)
    t1 = table(rows)

    print("== 2. Cell contractibility fixed in 2022-23, per SD, | feasibility, effort (< 0 supports) ==")
    t2 = table({
        "cell LLM score": es(sw, "cC", ["feasibility", "effort_n"]),
        "cell LLM score | feasibility": es(sw, "cC", ["feasibility"]),
        "cell bid agreement": es(sw, "cB", ["feasibility", "effort_n"]),
        "cell bid agreement | feasibility": es(sw, "cB", ["feasibility"]),
    })

    print("== 3. Bid dispersion per post ==")
    v = sw[sw.half.isin(PRE)].dropna(subset=["bid_sd"])
    m = fe_ols("bid_sd ~ contr + feasibility + effort_n + np.log(n_bids)", v.assign(g=v.tt), g="g")
    print("validation 2022-23, task-type FE, bid SD on:",
          {k: f"{m.params[k]:+.3f} ({m.bse[k]:.3f})" for k in ["contr", "feasibility", "effort_n"]},
          f"N={int(m.nobs)}; mean bid SD {v.bid_sd.mean():.2f}")
    bs = sw.dropna(subset=["bid_sd"]).copy()
    bs["w"] = bs.w * bs.month.map(n_month / n_bid_month)  # bid subsample stands for the month's posts
    bs["agree_q"] = pd.qcut(bs.neg_bid_sd, 5, labels=False) + 1  # 5 = bidders agree most
    print(f"weighted mean bid SD by year: {bs.groupby('year').apply(lambda g: np.average(g.bid_sd, weights=g.w)).round(3).to_dict()}")
    t3 = table({
        "bid agreement quintile | feasibility, effort": es(bs, "agree_q", ["feasibility", "effort_n"]),
        "bid agreement quintile": es(bs, "agree_q"),
    })

    print("== 4. Contracting outcomes, same clients' software hires, year effects ref 2023 (client FE) ==")
    c = client_hires()
    r = pd.read_json(D + "reviews/clients.jsonl", lines=True)
    r = r[r.role == "freelancer"].drop_duplicates("id").sort_values("time_submitted")
    nxt = r.groupby(["from_user_id", "to_user_id"]).time_submitted.shift(-1)
    r["rehire"] = np.where(r.time_submitted <= r.time_submitted.max() - 365 * 86400,
                           (nxt - r.time_submitted <= 365 * 86400).astype(float), np.nan)
    r["incomplete"] = (r.review_project_status != "complete").astype(float)
    r["comm_und"] = r.description.fillna("").str.contains(UNDERSTAND).astype(float)
    r["comm_lo"] = r.rating_details.apply(
        lambda d: ((d or {}).get("category_ratings") or {}).get("communication")).lt(5).astype(float)
    r = r.drop_duplicates("project_id")[["project_id", "rehire", "incomplete", "comm_und", "comm_lo"]]
    c = c.merge(r.rename(columns={"project_id": "id"}), on="id", how="left")
    both = c.groupby("owner_id").year.agg(lambda y: (y <= 2023).any() and (y >= 2024).any())
    w = c[c.owner_id.isin(both[both].index)]
    print(f"{len(w):,} hires of {w.owner_id.nunique():,} clients; reviewed {w.incomplete.notna().mean():.0%}; "
          "rehire only to a year before the pull")
    print("means by year:")
    print(w.groupby("year")[["growth", "incomplete", "comm_und", "comm_lo", "rehire", "hourly"]].mean().round(3)
          .T.to_string(), "\n")
    rows = {}
    for y in ["growth", "incomplete", "comm_und", "comm_lo", "rehire"]:
        d = w.dropna(subset=[y])
        rows[y] = years(fe_ols(f"{y} ~ C(year, Treatment(2023))", d))
        rows[y + " | feasibility, effort"] = years(
            fe_ols(f"{y} ~ C(year, Treatment(2023)) + C(feasibility) + C(effort_n)", d))
    t4 = table(rows)

    print("== 4b. Monthly bid subsample: software posts that end in a hire (posts to June 2026) ==")
    a = sw[sw.n_bids.notna() & (sw.month < "2026-07")].copy()
    a["hiC"] = (a.cC > sw[sw.half.isin(PRE)].cC.median()).astype(int)
    print(a.groupby(["year", "hiC"]).awarded.mean().unstack().round(3).rename(columns={0: "low C", 1: "high C"})
          .T.to_string())
    a["post"] = (a.month >= "2025-07").astype(int)
    m = fe_ols("awarded ~ hiC * post + feasibility + effort_n", a.assign(g=a.month), g="g")
    print(f"high C x from 2025b: {m.params['hiC:post']:+.3f} ({m.bse['hiC:post']:.3f}), N={int(m.nobs)}\n")

    pd.concat({"1": t1, "2": t2, "3": t3, "4": t4}, names=["test"]).to_csv(D + "monthly/contract_tests.csv")


if __name__ == "__main__":
    main()
