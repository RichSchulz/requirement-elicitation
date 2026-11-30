"""Two candidate facts for Section 2, from Freelancer.com public records only. Not yet in the paper.

(A) Recruiter. A client can pay for the Recruiter upgrade: a staff member asks the client about the project
    before bids come in, then invites and shortlists vetted ("Preferred") freelancers and helps set up milestones.
    So Recruiter bundles elicitation with screening. Three ways to separate the two:
      - hold fixed the reputation of the freelancer who was hired (reviews and rating held at the job), or
        compare the same freelancer on Recruiter and other jobs;
      - within Recruiter, compare posts restricted to Preferred Freelancers ("pf_only") with posts open to all;
      - compare posts by the same client. Posts carry no client id, so a pseudo-client is the client's country
        and registration day (one client per pseudo-client for 97% of reviewed jobs, where the id is known).
(B) Ratings. Each review rates communication, quality, expertise, professionalism and hire-again. Ratings are
    inflated, so the measure is communication minus quality within a review: a generous client's high
    scores cancel out. Question: do jobs paid less than agreed, or left incomplete, have low communication
    relative to quality?

Same sample as figure.py: software posts January 2022 to June 2026, direct-hire posts left out.

    python paper/recruiter_ratings.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).parent
D = HERE.parent / "data/freelancer/monthly"
if not D.exists():  # run from the writing-sample worktree: data sit in the main checkout
    D = HERE.parent.parent / "PunjabJobs/data/freelancer/monthly"
SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}
FIRST, LAST = "2022-01", "2026-06"


def est(formula, d, var, fe=None, cl="project_id"):
    """OLS, SEs clustered by post (or by fe). With fe: keep groups where var varies, add group dummies."""
    if fe:
        d = d[d[fe].notna() & (d.groupby(fe)[var].transform("nunique") > 1)]
        formula, cl = formula + f" + C({fe})", fe
    model = smf.ols(formula, d)
    rows = model.data.row_labels
    m = model.fit(cov_type="cluster", cov_kwds={"groups": d.loc[rows, cl].factorize()[0]})
    return m.params[var], m.bse[var], int(m.nobs), (d.loc[rows, fe].nunique() if fe else None)


def show(label, f):
    try:
        b, se, n, g = f()
    except (ZeroDivisionError, ValueError, np.linalg.LinAlgError):
        print(f"    {label:<48} too few observations")
        return
    print(f"    {label:<48} {b:+.3f} ({se:.3f})  n={n:,}" + (f", {g:,} groups" if g else ""))


# ---------------------------------------------------------------- posts, upgrades, reviewed jobs
posts = pd.read_json(D / "projects.jsonl", lines=True)
posts = posts[posts.categories.apply(lambda c: bool(SOFTWARE & set(c or [])))
              & posts.month.between(FIRST, LAST)].drop_duplicates("id")
up = pd.read_json(D / "upgrades.jsonl", lines=True).drop_duplicates("id")
up["rec"] = up.upgrades.apply(lambda l: "recruiter" in l).astype(float)
up["pf"] = up.upgrades.apply(lambda l: "pf_only" in l).astype(float)
pf = posts.merge(up[["id", "rec", "pf", "hireme"]], on="id")
pf = pf[~pf.hireme].copy()
pf["year"] = pf.month.str[:4]
pf["bud"] = pd.qcut(np.log1p(pf.budget_max_usd.fillna(0)).rank(method="first"), 10, labels=False)
pf["client"] = pf.owner_country.astype(str) + "_" + pf.owner_registered.astype(str)

rev = pd.read_json(D / "reviews.jsonl", lines=True).drop_duplicates("id")
pf["reviewed"] = pf.id.isin(rev.project_id).astype(float)
j = rev.merge(pf[["id", "rec", "pf", "bud", "year", "type", "client", "title"]]
              .rename(columns={"id": "project_id"}), on="project_id")
j = j[(j.type == "fixed") & (j.bid_amount > 0) & j.paid_amount.notna()].copy()
ratio = j.paid_amount / j.bid_amount
j["agreed"] = ratio.between(0.95, 1.05).astype(float)
j["less"] = (ratio < 0.95).astype(float)
j["incomplete"] = (j.review_project_status != "complete").astype(float)
j["outcome"] = np.select([ratio < 0.001, ratio < 0.95, ratio <= 1.05], ["nothing", "less", "agreed"], "more")

# reputation the hired freelancer held at the job (reviews before this review was left)
hist = pd.read_json(D / "bidders/reviews.jsonl", lines=True).drop_duplicates("id")
hist = hist.sort_values("time_submitted")
cnt = pd.read_json(D / "bidders/counts.jsonl", lines=True).sort_values("time")
pulled = {int(l) for l in open(D / "bidders/done.txt") if l.strip()}
HST = {u: (g.time_submitted.values, g.rating.values) for u, g in hist.groupby("to_user_id")}
CNT = {u: (g.time.values, g["count"].values) for u, g in cnt.groupby("user_id")}


def held(u, t):
    """(reviews held before t, their mean rating); 101 = more than 100."""
    if u in CNT:  # more than 100 reviews when some bid was fetched
        ct, cc = CNT[u]
        before = cc[ct <= t]
        if len(before) and np.nanmax(before) >= 100:
            return 101, np.nan
    if u in HST:
        ts, rs = HST[u]
        k = np.searchsorted(ts, t)
        if len(ts) < 100:
            return k, (rs[:k].mean() if k else np.nan)
    return np.nan, np.nan


hr = [held(u, t) for u, t in zip(j.to_user_id, j.time_submitted)]
j["held"] = [h for h, _ in hr]
j["past_rating"] = [r for _, r in hr]
j["exp"] = pd.cut(j.held, [-1, 0, 5, 20, 100, np.inf], labels=["0", "1-5", "6-20", "21-100", "100+"]).astype(str)
j.loc[j.held.isna(), "exp"] = np.nan
j["low_rating"] = (j.past_rating < 4.8).astype(float)  # under 4.8 or no reviews yet -> 0 / nan below
j.loc[j.past_rating.isna(), "low_rating"] = 0.0
cat = j.rating_details.apply(lambda d: (d or {}).get("category_ratings") or {})
for k in ["communication", "quality", "expertise", "professionalism", "hire_again"]:
    j[k] = cat.apply(lambda c: c.get(k)).astype(float)
j["comm_gap"] = j.communication - j.quality

# ---------------------------------------------------------------- (A) Recruiter
print("=" * 100)
print("(A) RECRUITER")
print(f"open software posts {len(pf):,}; Recruiter {pf.rec.mean():.3f}; of those restricted to Preferred "
      f"Freelancers {pf[pf.rec == 1].pf.mean():.3f}")
print(f"reviewed fixed-price jobs {len(j):,}; Recruiter {int(j.rec.sum())}; reputation known for "
      f"{j.held.notna().mean():.2f}")

print("\n  who gets hired: reviews held by the hired freelancer at the job")
print(pd.crosstab(j.rec, j.exp, normalize="index").round(2).to_string())
print("  past mean rating:", j.groupby("rec").past_rating.mean().round(3).to_dict())

print("\n  a post ends in a reviewed hire (all open posts; budget decile, year, contract type)")
print(f"    base rate, non-Recruiter: {pf[pf.rec == 0].reviewed.mean():.3f}")
show("Recruiter", lambda: est("reviewed ~ rec + C(bud) + C(year) + C(type)", pf, "rec", cl="id"))
show("Recruiter, same pseudo-client", lambda: est("reviewed ~ rec + C(bud) + C(year) + C(type)", pf, "rec",
                                           fe="client", cl="id"))

base = "C(bud) + C(year)"
rep = base + " + C(exp) + low_rating"
for y in ["agreed", "less", "incomplete"]:
    print(f"\n  {y} (reviewed fixed-price jobs); non-Recruiter mean {j[j.rec == 0][y].mean():.3f}, "
          f"Recruiter {j[j.rec == 1][y].mean():.3f}")
    show("Recruiter, budget and year", lambda: est(f"{y} ~ rec + {base}", j, "rec"))
    show("  same sample, reputation known", lambda: est(f"{y} ~ rec + {base}", j[j.held.notna()], "rec"))
    show("  + hired freelancer's reputation", lambda: est(f"{y} ~ rec + {rep}", j, "rec"))
    show("  same freelancer (freelancer FE)", lambda: est(f"{y} ~ rec + {base}", j, "rec", fe="to_user_id"))
    show("  same pseudo-client", lambda: est(f"{y} ~ rec + {base}", j, "rec", fe="client"))
    r = j[j.rec == 1]
    print(f"    within Recruiter: Preferred-only {r[r.pf == 1][y].mean():.3f} (n={int(r.pf.sum())}) vs open to all "
          f"{r[r.pf == 0][y].mean():.3f} (n={int((1 - r.pf).sum())})")
    show("    Preferred-only vs open, within Recruiter", lambda: est(f"{y} ~ pf + {base}", r, "pf"))

# ---------------------------------------------------------------- (B) ratings by payment outcome
print("\n" + "=" * 100)
print("(B) CATEGORY RATINGS BY PAYMENT OUTCOME (reviewed fixed-price jobs with category ratings)")
k = j.dropna(subset=["communication", "quality"]).copy()
k["status"] = np.where(k.incomplete == 1, "incomplete", "complete")
order = ["nothing", "less", "agreed", "more"]
tab = k.groupby("outcome")[["communication", "quality", "expertise", "professionalism", "hire_again",
                            "comm_gap"]].mean().reindex(order)
tab["n"] = k.outcome.value_counts().reindex(order)
tab["comm<quality"] = k.assign(x=k.comm_gap < 0).groupby("outcome").x.mean().reindex(order)
tab["comm>quality"] = k.assign(x=k.comm_gap > 0).groupby("outcome").x.mean().reindex(order)
tab["all five"] = k.assign(x=k[["communication", "quality", "expertise", "professionalism", "hire_again"]]
                           .eq(5).all(axis=1)).groupby("outcome").x.mean().reindex(order)
print(tab.round(3).to_string())
t2 = k.groupby("status")[["communication", "quality", "comm_gap"]].mean()
t2["comm<quality"] = k.assign(x=k.comm_gap < 0).groupby("status").x.mean()
t2["n"] = k.status.value_counts()
print("\n" + t2.round(3).to_string())

print("\n  communication minus quality (budget decile, year; SE clustered by post)")
k["paid_less"] = (k.outcome.isin(["nothing", "less"])).astype(float)
show("paid less or nothing (vs as agreed or more)", lambda: est(f"comm_gap ~ paid_less + {base}", k, "paid_less"))
show("marked incomplete", lambda: est(f"comm_gap ~ incomplete + {base}", k, "incomplete"))
show("paid less, same freelancer", lambda: est(f"comm_gap ~ paid_less + {base}", k, "paid_less", fe="to_user_id"))
k["below5"] = (k[["communication", "quality"]].min(axis=1) < 5).astype(float)
kk = k[k.below5 == 1]
print(f"  reviews with communication or quality below 5: {len(kk):,}")
show("  paid less, among these", lambda: est(f"comm_gap ~ paid_less + {base}", kk, "paid_less"))
show("  incomplete, among these", lambda: est(f"comm_gap ~ incomplete + {base}", kk, "incomplete"))

# what the text of low-rated reviews is about
TOPICS = {
    "communication": r"communicat|respon|repl(y|ied)|contact|reach|disappear|ignor|ghost",
    "understanding": r"understand|requirement|instruction|brief|scope|what i (want|need|asked)|specific",
    "quality/skill": r"quality|bug|error|broken|not work|doesn.t work|skill|knowledge|incompet",
    "deadline": r"deadline|late|delay|on time|time ?frame|took (too )?long",
}
txt = k.description.fillna("").str.lower()
print("\n  share of review texts mentioning ... (by outcome)")
print(pd.DataFrame({t: txt.str.contains(p).groupby(k.outcome).mean() for t, p in TOPICS.items()})
      .reindex(order).assign(n=k.outcome.value_counts().reindex(order)).round(3).to_string())
