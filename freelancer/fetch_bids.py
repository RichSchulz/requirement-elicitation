"""Fetch the bids on sampled software posts, with each bidder's country.

One call per 100 bids. Country comes from the `users` block, so the call asks
for user details; the bid's own `bidder_country` field is empty. Resumable:
projects already in bids_done.txt are skipped.

    python freelancer/fetch_bids.py --workers 3
    python freelancer/fetch_bids.py --data data/freelancer/monthly --all-posts \
        --per-month 150 --workers 1 --pause 1.5    # every category, for where freelancers move
"""

import argparse
import json
import random
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sample_projects
from sample_projects import drop_partial_line, get

MAX_BIDS = 500  # per project; a handful of posts draw thousands


def bids_for(pid):
    rows, off = [], 0
    while off < MAX_BIDS:
        try:
            r = get(f"projects/{pid}/bids/", {"limit": 100, "offset": off, "user_details": "true",
                                              "user_country_details": "true", "user_reputation": "true"})
        except urllib.error.HTTPError as e:  # post deleted or hidden since sampling: skip it, don't crash-loop
            print(f"  project {pid}: HTTP {e.code}, skipped", flush=True)
            return rows
        users = r.get("users") or {}
        for b in r["bids"]:
            u = users.get(str(b["bidder_id"])) or {}
            loc = (u.get("location") or {}).get("country") or {}
            rep = ((u.get("reputation") or {}).get("entire_history") or {})
            rows.append({
                "project_id": pid, "bid_id": b["id"], "bidder_id": b["bidder_id"],
                "country": loc.get("name"), "country_code": loc.get("code"),
                "registered": u.get("registration_date"),
                "reviews": rep.get("reviews"), "rating": rep.get("overall"),
                "amount": b.get("amount"), "period": b.get("period"), "hourly_rate": b.get("hourly_rate"),
                "submitted": b.get("submitdate"), "retracted": b.get("retracted"),
                "award_status": b.get("award_status"), "paid_amount": b.get("paid_amount"),
                "complete_status": b.get("complete_status"),
            })
        if len(r["bids"]) < 100:
            break
        off += 100
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/freelancer")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--per-year", type=int, default=0, help="random posts per year (0 = all)")
    ap.add_argument("--per-month", type=int, default=0, help="same as --per-year, for the monthly sample")
    ap.add_argument("--all-posts", action="store_true", help="every category, not only scored software posts")
    ap.add_argument("--pause", type=float, default=sample_projects.PAUSE, help="seconds between calls")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    data = Path(a.data)

    posts = [json.loads(l) for l in open(data / "projects.jsonl")]
    if a.all_posts:
        want = [p for p in posts if p["bid_count"]]
    else:
        scores = {json.loads(l)["id"]: json.loads(l)["task_type"] for l in open(data / "scores_all.jsonl")}
        want = [p for p in posts if scores.get(p["id"], "non_software") != "non_software" and p["bid_count"]]
    rng = random.Random(a.seed)
    per = a.per_year or a.per_month
    if per:  # same seed, same subsample, so reruns resume it
        by = {}
        for p in want:
            by.setdefault(p["month"], []).append(p["id"])
        want = [i for m in sorted(by) for i in rng.sample(by[m], min(per, len(by[m])))]
    else:
        want = [p["id"] for p in want]
    rng.shuffle(want)  # years interleaved, so a partial run is balanced
    done_f = data / "bids_done.txt"
    drop_partial_line(data / "bids.jsonl")  # after a hard stop
    drop_partial_line(done_f)
    done = set(map(int, done_f.read_text().split())) if done_f.exists() else set()
    todo = [i for i in want if i not in done]
    print(f"{len(todo)} projects to fetch ({len(done)} done)", flush=True)

    lock = threading.Lock()
    with open(data / "bids.jsonl", "a") as out, open(done_f, "a") as dn, ThreadPoolExecutor(a.workers) as ex:
        for n, (pid, rows) in enumerate(zip(todo, ex.map(bids_for, todo)), 1):
            with lock:
                for r in rows:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                dn.write(f"{pid}\n")
                out.flush(), dn.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
