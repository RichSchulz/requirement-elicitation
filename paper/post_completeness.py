"""Pilot: does a more complete post go with less dispersed bids, more hires and fewer price changes? Not yet in the paper.

Same random sample as figure.py (software categories), direct-hire posts left out. Posts up to June 2025 by
default: from mid-2025 AI-written posts and the platform's new posting flow change how posts read (see
freelancer/README.md on the freelancer-exposure branch), so the text measure is not comparable after that.

Completeness comes from the existing LLM coding of each post (freelancer/score_contract.py, Claude Haiku, title
and description only): the 3-8 decisions about what to deliver that matter most for the job, each marked as
settled by the post (yes / partly / no), inferable by a competent freelancer, and costly to get wrong.
  settled_share  share of those decisions the post settles (partly = 1/2)              higher = more complete
  n_settled      number of decisions the post fully settles (a requirement count)      higher = more complete
  open_space     cost-weighted decisions left open that a builder cannot infer        higher = less complete
A separate score, spec_ex_ante (1-5), rates how fully the task could be specified by a client writing the best
post they could. Holding it fixed separates how the buyer wrote the post from how hard the job is to specify.

Outcomes:
  bid dispersion  SD of log bid on fixed-price posts with 5+ bids (all bidders); bid subsample
  hired           any bid awarded; bid subsample
  paid more / paid less / incomplete   reviewed fixed-price jobs: paid > 1.05 x bid, < 0.95 x bid, review not
                  marked complete

Each row is one OLS of the outcome on the completeness measure (in SD units), with task type, effort,
budget decile and year fixed (bid dispersion also holds the log number of bids fixed). SEs robust (posts) or
clustered by post (jobs).

    python paper/post_completeness.py                 # posts to June 2025
    python paper/post_completeness.py --last 2026-06  # whole period of figure.py
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
D = HERE.parent / "data/freelancer/monthly"
if not D.exists():  # run from the writing-sample worktree: data sit in the main checkout
    D = HERE.parent.parent / "PunjabJobs/data/freelancer/monthly"
SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}
MEASURES = ["settled_share", "n_settled", "open_space"]
FE = "C(task_type) + C(effort) + C(bud) + C(year)"


def load(first, last):
    posts = pd.read_json(D / "projects.jsonl", lines=True)
    posts = posts[posts.categories.apply(lambda c: bool(SOFTWARE & set(c or [])))
                  & posts.month.between(first, last)].drop_duplicates("id")
    up = pd.read_json(D / "upgrades.jsonl", lines=True).drop_duplicates("id")
    posts = posts.merge(up[["id", "hireme"]], on="id", how="left")
    direct = posts.hireme.fillna(False).astype(bool) | posts.title.str.match(r"(?i)^project for ") \
        | posts.title.str.contains(r" -- \d+$")
    posts = posts[~direct]
    c = pd.read_json(D / "contract.jsonl", lines=True).drop_duplicates("id")
    c["n_settled"] = c.decisions.apply(lambda ds: sum(d["settled"] == "yes" for d in ds))
    keep = ["id", "task_type", "effort", "spec_ex_ante", "n_decisions", *MEASURES]
    x = posts.merge(c[keep], on="id")
    x = x[~x.task_type.isin(["non_software", "other"])].dropna(subset=MEASURES)
    x["year"] = x.month.str[:4]
    x["bud"] = pd.qcut(np.log1p(x.budget_max_usd.fillna(0)).rank(method="first"), 10, labels=False)
    x["log_len"] = np.log1p(x.description.fillna("").str.len())
    for m in MEASURES:
        x[m + "_z"] = (x[m] - x[m].mean()) / x[m].std()
    print(f"software posts {first} to {last}, direct hire left out: {len(posts):,}; with the LLM coding: {len(x):,}")
    print("measures (raw):", {m: f"mean {x[m].mean():.2f}, sd {x[m].std():.2f}" for m in MEASURES})
    print("correlations:", x[MEASURES + ["spec_ex_ante", "log_len"]].corr().round(2).to_dict("index"), "\n")
    return x


def outcomes(x):
    bids = pd.read_json(D / "bids.jsonl", lines=True)
    with_bids = {int(l) for l in open(D / "bids_done.txt") if l.strip()}
    bids = bids[bids.project_id.isin(x.id) & (bids.retracted != True)]
    g = bids.groupby("project_id").award_status
    hired = g.agg(lambda s: (s == "awarded").any()).astype(float).rename("hired")
    p = x[x.id.isin(with_bids)].merge(hired, left_on="id", right_index=True, how="left").fillna({"hired": 0.0})
    pos = bids[bids.amount > 0]
    sd = pos.groupby("project_id").amount.agg(lambda a: np.log(a).std()).rename("bid_sd")
    nb = pos.groupby("project_id").size().rename("n_bids")
    p = p.merge(sd, left_on="id", right_index=True, how="left").merge(nb, left_on="id", right_index=True, how="left")
    p.loc[(p.type != "fixed") | (p.n_bids < 5), "bid_sd"] = np.nan

    rev = pd.read_json(D / "reviews.jsonl", lines=True).drop_duplicates("id")
    j = rev.merge(x.rename(columns={"id": "project_id"}), on="project_id")
    j = j[(j.type == "fixed") & (j.bid_amount > 0) & j.paid_amount.notna()].copy()
    r = j.paid_amount / j.bid_amount
    j["paid_more"] = (r > 1.05).astype(float)
    j["paid_less"] = (r < 0.95).astype(float)
    j["incomplete"] = (j.review_project_status != "complete").astype(float)
    print(f"bid subsample: {len(p):,} posts; {p.bid_sd.notna().sum():,} fixed-price with 5+ bids. "
          f"Reviewed fixed-price jobs: {len(j):,} on {j.project_id.nunique():,} posts\n")
    return p, j


def fit(y, rhs, d, cluster=None):
    d = d.dropna(subset=[y])
    if cluster:
        return smf.ols(f"{y} ~ {rhs}", d).fit(cov_type="cluster", cov_kwds={"groups": d[cluster]}), len(d)
    return smf.ols(f"{y} ~ {rhs}", d).fit(cov_type="HC1"), len(d)


def table(p, j):
    specs = [("bid dispersion (SD log bid)", "bid_sd", p, None, " + np.log(n_bids)"),
             ("hired", "hired", p, None, " + C(type)"),
             ("paid more than bid", "paid_more", j, "project_id", ""),
             ("paid less than bid", "paid_less", j, "project_id", ""),
             ("marked incomplete", "incomplete", j, "project_id", "")]
    rows = []
    for name, y, d, cl, extra in specs:
        row = {"outcome": name, "mean": d[y].mean()}
        for m in MEASURES:
            res, n = fit(y, f"{m}_z + {FE}{extra}", d, cl)
            row[m] = f"{res.params[m + '_z']:+.3f} ({res.bse[m + '_z']:.3f})"
        # how the buyer wrote it vs. how hard the task is to specify; then is it just post length?
        res, n = fit(y, f"settled_share_z + C(spec_ex_ante) + {FE}{extra}", d, cl)
        row["settled | spec_ex_ante"] = f"{res.params['settled_share_z']:+.3f} ({res.bse['settled_share_z']:.3f})"
        res, n = fit(y, f"settled_share_z + C(spec_ex_ante) + log_len + {FE}{extra}", d, cl)
        row["+ length"] = f"{res.params['settled_share_z']:+.3f} ({res.bse['settled_share_z']:.3f})"
        row["N"] = n
        rows.append(row)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("Coefficient per SD of the measure (SE); task type, effort, budget decile, year fixed")
    print(t.round(3).to_string(index=False), "\n")

    # raw gradient: thirds of settled_share
    p["third"] = pd.qcut(p.settled_share.rank(method="first"), 3, labels=["least", "middle", "most"])
    j["third"] = pd.qcut(j.settled_share.rank(method="first"), 3, labels=["least", "middle", "most"])
    raw = pd.concat([p.groupby("third")[["bid_sd", "hired"]].mean(),
                     j.groupby("third")[["paid_more", "paid_less", "incomplete"]].mean()], axis=1)
    print("Raw means by third of settled_share (least to most complete posts)")
    print(raw.round(3).to_string(), "\n")
    return t, raw


def dispersion_checks(x):
    """Bid dispersion two other ways, and how far bids just follow the client's budget range."""
    b = pd.read_json(D / "bids.jsonl", lines=True)
    b = b[b.project_id.isin(x[x.type == "fixed"].id) & (b.retracted != True) & (b.amount > 0)].copy()
    b["lb"], b["cc"], b["lr"] = np.log(b.amount), b.country_code.fillna("na"), np.log1p(b.reviews.fillna(0))
    b["res"] = smf.ols("lb ~ C(project_id) + C(cc) + lr", b).fit().resid
    for name, d, col in [("bidders from India only", b[b.cc == "in"], "lb"),
                         ("all bidders, net of country and reviews", b, "res")]:
        s = d.groupby("project_id")[col].agg(["std", "size"]).query("size >= 5")
        p = x.merge(s, left_on="id", right_index=True)
        out = []
        for extra in ["", " + C(spec_ex_ante)"]:
            m = smf.ols(f"std ~ settled_share_z{extra} + np.log(size) + {FE}", p).fit(cov_type="HC1")
            out.append(f"{m.params['settled_share_z']:+.3f} ({m.bse['settled_share_z']:.3f})")
        print(f"bid dispersion, {name}: {len(p):,} posts, mean SD {p['std'].mean():.3f}; per SD of settled_share "
              f"{out[0]}, with spec_ex_ante fixed {out[1]}")
    bb = b.merge(x[["id", "budget_min_usd", "budget_max_usd"]], left_on="project_id", right_on="id")
    inside = bb.amount.between(0.98 * bb.budget_min_usd, 1.02 * bb.budget_max_usd).mean()
    print(f"share of bids inside the client's budget range: {inside:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2022-01")
    ap.add_argument("--last", default="2025-06")
    a = ap.parse_args()
    x = load(a.first, a.last)
    p, j = outcomes(x)
    table(p, j)
    dispersion_checks(x)


if __name__ == "__main__":
    main()
