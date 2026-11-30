"""Newcomers on software posts, with each bidder's reviews counted on the day of the bid (fetch_bidder_reviews.py).

1. Wins per 1,000 bids by reviews held at the bid, India vs. elsewhere; next to the count at fetch time used so
   far, which cannot be zero for anyone reviewed for a job they won.
2. How newcomers price: bid relative to the median bid of bidders with 21+ reviews on the same fixed-price post.
3. What happens to them: for bidders with no reviews at a sampled bid placed by June 2025, the share with a first
   review within 12 months and by the time of the pull, and the months it took.

Same one sample as paper/figure.py: software posts, January 2022 to June 2026.

    python freelancer/newcomer_facts.py
"""

import numpy as np
import pandas as pd

D = "data/freelancer/monthly/"
SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}
BINS, LABELS = [-1, 0, 5, 20, 100, np.inf], ["0", "1-5", "6-20", "21-100", "100+"]
YEAR = 365.25 * 86400


def at_bid(b):
    """Reviews held when the bid was placed; NaN where the history is missing."""
    now = b.groupby("bidder_id").reviews.transform("max").fillna(0)
    done = {int(l) for l in open(D + "bidders/done.txt") if l.strip()}
    r = pd.read_json(D + "bidders/reviews.jsonl", lines=True).drop_duplicates("id")
    times = r.groupby("to_user_id").time_submitted.apply(np.sort)
    c = pd.read_json(D + "bidders/counts.jsonl", lines=True) if (pd.io.common.file_exists(D + "bidders/counts.jsonl")) \
        else pd.DataFrame(columns=["user_id", "time", "count"])
    first = c.sort_values("time").groupby("user_id").first()
    exact = c.set_index(["user_id", "time"])["count"]
    out = []
    for u, t, n in zip(b.bidder_id, b.submitted, now):
        if n == 0:
            out.append(0)
        elif u not in done:
            out.append(np.nan)
        elif n <= 100:
            ts = times.get(u)
            out.append(0 if ts is None else int(np.searchsorted(ts, t)))
        elif u in first.index and first.loc[u, "count"] >= 100:
            out.append(100 + 1)  # counts only rise: 100+ at every later bid too
        else:
            out.append(exact.get((u, t), np.nan))
    return pd.Series(out, index=b.index, dtype=float), r


def main():
    p = pd.read_json(D + "projects.jsonl", lines=True)
    p = p[p.categories.apply(lambda c: bool(SOFTWARE & set(c or []))) & p.month.between("2022-01", "2026-06")]
    p = p.drop_duplicates("id")
    done = {int(l) for l in open(D + "bids_done.txt") if l.strip()}
    b = pd.read_json(D + "bids.jsonl", lines=True)
    b = b[b.project_id.isin(p[p.id.isin(done)].id) & (b.retracted != True)].copy()
    b["held"], r = at_bid(b)
    b["won"] = b.award_status.isin(["awarded", "revoked"]).astype(float)
    b["india"] = np.where(b.country_code == "in", "India", "elsewhere")
    print(f"{len(b):,} bids on {b.project_id.nunique():,} posts; reviews at bid missing for {b.held.isna().mean():.3%}")
    print("bids whose count at fetch time overstates the count at the bid:",
          f"{(b.reviews.fillna(0) > b.held).mean():.1%}; zero at bid but not at fetch: "
          f"{((b.held == 0) & (b.reviews.fillna(0) > 0)).mean():.1%}")

    # 1. wins per 1,000 bids
    w = b.dropna(subset=["held"])
    w["at_bid"] = pd.cut(w.held, BINS, labels=LABELS)
    w["at_fetch"] = pd.cut(w.reviews.fillna(0), BINS, labels=LABELS)
    t = pd.concat({k: w.groupby([k, "india"]).won.mean().unstack() * 1000 for k in ["at_bid", "at_fetch"]}, axis=1)
    t["bids, India"] = w.groupby(["at_bid", "india"]).size().unstack()["India"]
    print("\n== 1. Wins per 1,000 bids by reviews held ==")
    print(t.round(1).to_string())

    # 2. newcomer pricing, fixed-price posts with 2+ bids from bidders with 21+ reviews
    f = w[w.project_id.isin(p[p.type == "fixed"].id) & (w.amount > 0)]
    ref = f[f.held > 20].groupby("project_id").amount.agg(["median", "size"])
    ref = ref[ref["size"] >= 2]["median"].rename("ref")
    f = f.merge(ref, left_on="project_id", right_index=True)
    f["rel"] = f.amount / f.ref
    print("\n== 2. Bid as a share of the median bid by bidders with 21+ reviews on the same post ==")
    print("(many bids sit exactly at the post's budget, so medians are 1; shares below and above instead)")
    f["below"], f["same"] = (f.rel < 0.95).astype(float), f.rel.between(0.95, 1.05).astype(float)
    print(f.groupby(["india", "at_bid"]).agg(bids=("rel", "size"), below=("below", "mean"), same=("same", "mean"),
                                             geo_mean=("rel", lambda s: np.exp(np.log(s).mean()))).round(2).to_string())

    # 3. newcomers' first jobs
    pull = r.time_submitted.max()
    first = r.groupby("to_user_id").time_submitted.min()
    now = b.groupby("bidder_id").reviews.max().fillna(0)
    n = w[(w.held == 0) & (w.submitted < pd.Timestamp("2025-07-01").timestamp())]
    n = n.sort_values("submitted").drop_duplicates("bidder_id")  # each newcomer's first sampled bid
    n["got_job"] = n.bidder_id.map(now) > 0
    n["first"] = n.bidder_id.map(first)
    n["months"] = (n["first"] - n.submitted) / YEAR * 12
    n["within_12m"] = (n.got_job & (n.months <= 12)).astype(float)
    n.loc[n.got_job & n["first"].isna(), "within_12m"] = np.nan  # 100+ reviews now: first job date not pulled
    print(f"\n== 3. Newcomers (no reviews at a sampled bid placed by June 2025), first job by {pd.Timestamp(pull, unit='s'):%b %Y} ==")
    print(n.groupby("india").agg(newcomers=("bidder_id", "size"), any_job=("got_job", "mean"),
                                 within_12m=("within_12m", "mean"),
                                 median_months=("months", "median")).round(3).to_string())
    fj = r.sort_values("time_submitted").drop_duplicates("to_user_id")
    fj = fj[fj.to_user_id.isin(n.bidder_id) & (fj.bid_amount > 0) & fj.paid_amount.notna()]
    fj = fj.assign(india=fj.to_user_id.map(n.set_index("bidder_id").india), ratio=fj.paid_amount / fj.bid_amount)
    print("first job: paid as agreed (within 5%), marked incomplete, median agreed bid (own currency):")
    print(fj.groupby("india").agg(jobs=("id", "size"), agreed=("ratio", lambda s: s.between(0.95, 1.05).mean()),
                                  incomplete=("review_project_status", lambda s: (s != "complete").mean()),
                                  median_bid=("bid_amount", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
