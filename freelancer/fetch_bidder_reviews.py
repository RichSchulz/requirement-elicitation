"""Bidders' review histories: reviews held at the time of each bid, and newcomers' first jobs.

bids.jsonl records each bidder's review count on the day the bids were fetched, not on the day of the bid,
so a winner of a reviewed job can never show zero reviews there. The bid object's own `reputation` is no
fix either: it does not match the reviews dated before the bid (checked by hand on a few bidders). This
pulls the dated reviews instead, for every bidder on a software post in the bid sample.

- Bidders with no reviews at fetch time had none at any bid: no call.
- Up to 100 reviews at fetch time: their full history (reviews/?to_users[]=, several bidders per call),
  one row per review in monthly/bidders/reviews.jsonl. This covers the newcomers' first jobs.
- More than 100: the count of reviews dated before their first bid (reviews_count=true, to_time=), in
  monthly/bidders/counts.jsonl. Where that is under 100, the counts before each of their bids as well.

    python freelancer/fetch_bidder_reviews.py --pause 1.5

Resumable: a batch of bidders goes to bidders/done.txt once all its pages are in.
"""

import argparse
import json
import time
import urllib.error
from pathlib import Path

import pandas as pd

import sample_projects
from sample_projects import drop_partial_line, get

SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}
KEEP = ["id", "to_user_id", "from_user_id", "project_id", "time_submitted", "rating", "bid_amount", "paid_amount",
        "review_project_status", "role"]


def history(uids):
    rows = []
    for page in range(30):
        r = get("reviews/", {"to_users[]": uids, "limit": 100, "offset": 100 * page})
        revs = r.get("reviews") or []
        rows += [{k: v.get(k) for k in KEEP} | {"currency": (v.get("currency") or {}).get("code")}
                 for v in revs if v.get("role") == "freelancer"]
        if len(revs) < 100:
            return rows
    print(f"  batch at {uids[0]}: capped at 30 pages", flush=True)
    return rows


def count_before(uid, t):
    return get("reviews/", {"to_users[]": [uid], "limit": 1, "to_time": int(t) - 1,
                            "reviews_count": "true"}).get("reviews_count")


def retry(f, *args):
    while True:
        try:
            return f(*args)
        except urllib.error.HTTPError as e:
            print(f"  {f.__name__} {args[0] if not isinstance(args[0], list) else args[0][0]}: HTTP {e.code}, "
                  "skipped", flush=True)
            return None
        except Exception as e:  # get() gave up after its own retries: keep waiting
            print(f"  {e}; trying again in 10 min", flush=True)
            time.sleep(600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/freelancer/monthly")
    ap.add_argument("--pause", type=float, default=1.5)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    d = Path(a.data)
    out = d / "bidders"
    out.mkdir(exist_ok=True)
    rev_f, cnt_f, done_f = out / "reviews.jsonl", out / "counts.jsonl", out / "done.txt"
    for f in (rev_f, cnt_f, done_f):
        drop_partial_line(f)

    posts = pd.read_json(d / "projects.jsonl", lines=True)
    sw = set(posts[posts.categories.apply(lambda c: bool(SOFTWARE & set(c or [])))].id)
    b = pd.read_json(d / "bids.jsonl", lines=True)
    b = b[b.project_id.isin(sw) & (b.retracted != True)]
    now = b.groupby("bidder_id").reviews.max().fillna(0)
    bid_times = b.groupby("bidder_id").submitted.apply(lambda s: sorted(set(s.dropna().astype(int))))
    done = set(map(int, done_f.read_text().split())) if done_f.exists() else set()
    small = [int(u) for u in now[(now > 0) & (now <= 100)].sort_values().index if u not in done]
    big = [int(u) for u in now[now > 100].index if u not in done]
    print(f"{len(now):,} bidders: {(now == 0).sum():,} without reviews, {len(small):,} small and {len(big):,} "
          "big to go", flush=True)

    # small: pack bidders so a batch holds about 90 reviews, at most 40 bidders
    batches, cur, tot = [], [], 0
    for u in small:
        if cur and (tot + now[u] > 90 or len(cur) == 40):
            batches.append(cur)
            cur, tot = [], 0
        cur.append(u)
        tot += now[u]
    batches += [cur] if cur else []
    with open(rev_f, "a") as f, open(done_f, "a") as dn:
        for n, ch in enumerate(batches, 1):
            rows = retry(history, ch) or []
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            dn.write("".join(f"{u}\n" for u in ch))
            dn.flush()
            if n % 100 == 0:
                print(f"  small {n}/{len(batches)}  {time.strftime('%H:%M')}", flush=True)

    with open(cnt_f, "a") as f, open(done_f, "a") as dn:
        for n, u in enumerate(big, 1):
            ts = bid_times.get(u) or []
            if ts:
                c0 = retry(count_before, u, ts[0])
                f.write(json.dumps({"user_id": u, "time": ts[0], "count": c0}) + "\n")
                if c0 is not None and c0 < 100:
                    for t in ts[1:]:
                        f.write(json.dumps({"user_id": u, "time": t, "count": retry(count_before, u, t)}) + "\n")
            f.flush()
            dn.write(f"{u}\n")
            dn.flush()
            if n % 200 == 0:
                print(f"  big {n}/{len(big)}  {time.strftime('%H:%M')}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
