"""Returns to communication: does a client come back to a freelancer who communicates well, and more so lately?

Data: reviews the client panel left for freelancers (reviews/clients.jsonl,
fetch_reviews.py --panel clients). A review marks a finished job; the client
rehires if the same client reviews the same freelancer again, on another
project, within 12 months. Reviews from the last 12 months of the data are
dropped, since their window is not over.

Communication, two ways:
- ratings: communication below 5, holding the other four ratings fixed. Ratings
  are 5 almost always and move together (r > 0.9), so this is weak.
- review text: the client's review mentions communication. Two word lists:
  responsiveness (communicates, responds, replies, updates, available) and
  understanding (understood, listened, explained, clarified, asked questions,
  requirements), which is the elicitation part.

Regressions: linear probability of a rehire, client fixed effects, SEs
clustered by client, job controls (all ratings, on time, on budget, log price,
year). Interactions with 2024 or later ask whether the return grows. With
clients/contract.jsonl scored, also by the job's contractibility.

    python freelancer/analyze_communication.py
"""

import re
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
D = "data/freelancer/"
YEAR = 365 * 86400
RESP = re.compile(r"communicat|respons|respond|repl(y|ie)|\bupdate|availab|in touch|on time to messages", re.I)
UNDERSTAND = re.compile(r"underst(an|oo)d|listen|explain|clarif|question|requirement|what (i|we) (want|need)|"
                        r"patien(t|ce)|suggest", re.I)


def load():
    r = pd.read_json(D + "reviews/clients.jsonl", lines=True)
    r = r[r.role == "freelancer"].drop_duplicates("id")
    cr = pd.json_normalize(r.rating_details.apply(lambda d: (d or {}).get("category_ratings") or {}).tolist())
    cr.index = r.index
    r = r.join(cr)
    r["t"] = r.time_submitted
    r["year"] = pd.to_datetime(r.t, unit="s").dt.year
    r = r.sort_values("t")
    pair = r.groupby(["from_user_id", "to_user_id"])
    r["n_before"] = pair.cumcount()  # earlier reviewed jobs of this client with this freelancer
    nxt = pair.t.shift(-1)
    r["rehire"] = (nxt - r.t <= YEAR).astype(int)  # next job of the pair, within a year
    end = r.t.max()
    r = r[r.t <= end - YEAR].copy()
    txt = r.description.fillna("")
    r["comm_resp"] = txt.str.contains(RESP).astype(int)
    r["comm_und"] = txt.str.contains(UNDERSTAND).astype(int)
    r["comm_any"] = r[["comm_resp", "comm_und"]].max(axis=1)
    r["comm_lo"] = (r.communication < 5).astype(int)
    for c in ["quality", "expertise", "professionalism"]:
        r[c + "_lo"] = (r[c] < 5).astype(int)
    r["on_time"] = (r.rating_details.apply(lambda d: (d or {}).get("on_time_display")) == "YES").astype(int)
    r["on_budget"] = (r.rating_details.apply(lambda d: (d or {}).get("on_budget_display")) == "YES").astype(int)
    r["lprice"] = np.log(r.price_usd.clip(lower=5).fillna(5))
    r["complete"] = (r.review_project_status == "complete").astype(int)
    r["words"] = txt.str.split().str.len()
    r["lwords"] = np.log1p(r.words)
    r["post"] = (r.year >= 2024).astype(int)
    return r


CTRL = "quality_lo + expertise_lo + professionalism_lo + on_time + on_budget + lprice + complete + lwords + C(year)"


def fit(f, d):
    """OLS with client fixed effects absorbed (within transformation), SEs clustered by client."""
    y, X = patsy.dmatrices(f, d, return_type="dataframe")
    g = d.loc[y.index, "from_user_id"]
    X = X.drop(columns="Intercept")
    y, X = y - y.groupby(g).transform("mean"), X - X.groupby(g).transform("mean")
    X = X.loc[:, X.abs().sum() > 1e-9]
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})


def show(m, keys):
    return {k: f"{m.params[k]:+.3f} ({m.bse[k]:.3f})" for k in keys if k in m.params}


def main():
    r = load()
    rated = r.dropna(subset=["communication"])
    first = rated[rated.n_before == 0]
    print(f"{len(r):,} reviews by {r.from_user_id.nunique():,} clients up to {pd.to_datetime(r.t.max(), unit='s'):%b %Y}; "
          f"{len(rated):,} with ratings, {len(first):,} first jobs of a pair\n")

    print("== By year: rehire within 12 months, and what reviews mention (first jobs of a pair) ==")
    print(first[first.year >= 2016].groupby("year")[["rehire", "comm_lo", "comm_resp", "comm_und", "comm_any"]]
          .mean().round(3).T.to_string(), "\n")

    print("== Rehire on communication, client fixed effects (first jobs of a pair, 2016 on) ==")
    d = first[first.year >= 2016].copy()
    res = {}
    for lab, f in [
        ("ratings", "rehire ~ comm_lo + " + CTRL),
        ("text", "rehire ~ comm_resp + comm_und + " + CTRL),
        ("ratings x 2024+", "rehire ~ comm_lo + comm_lo:post + " + CTRL),
        ("text x 2024+", "rehire ~ comm_resp + comm_und + comm_resp:post + comm_und:post + " + CTRL),
    ]:
        m = fit(f, d)
        res[lab] = show(m, ["comm_lo", "comm_lo:post", "comm_resp", "comm_und", "comm_resp:post", "comm_und:post"]) \
            | {"N": f"{int(m.nobs):,}", "mean": f"{d.rehire.mean():.3f}"}
    print(pd.DataFrame(res).fillna("").to_string(), "\n")

    # by the job's contractibility (client panel hires scored by score_contract.py)
    try:
        c = pd.read_json(D + "clients/contract.jsonl", lines=True).drop_duplicates("id")
    except (FileNotFoundError, ValueError):
        return
    d = d.merge(c[["id", "contractibility", "open_space", "effort"]].rename(columns={"id": "project_id"}),
                on="project_id")
    if len(d) < 2000:
        print(f"only {len(d):,} reviewed jobs scored for contractibility so far")
        return
    d["low_c"] = (d.contractibility <= 2).astype(int)
    print(f"== By contractibility of the job ({len(d):,} first jobs scored; low = contractibility 1-2) ==")
    print(d.groupby(["low_c", "post"])[["rehire", "comm_resp", "comm_und"]].mean().round(3).to_string(), "\n")
    res = {}
    for lab, f in [
        ("text x low C", "rehire ~ (comm_resp + comm_und) * low_c + C(effort) + " + CTRL),
        ("text x low C x 2024+", "rehire ~ (comm_resp + comm_und) * low_c * post + C(effort) + " + CTRL),
    ]:
        m = fit(f, d)
        res[lab] = show(m, [k for k in m.params.index if "comm" in k])
    print(pd.DataFrame(res).fillna("").to_string(), "\n")


if __name__ == "__main__":
    main()
