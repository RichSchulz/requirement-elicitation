"""Fetch the post text of every job the freelancer panel completed since 2019.

The review refetch (fetch_reviews.py --panel freelancers) gives each job's
project ID and title only. To score the jobs (score_contract.py) we need the
description, so we look the projects up, 100 per call.

Resumable: looked-up IDs go to jobs_done.txt after their rows are written, so a
restart repeats at most one batch. Projects that come back empty (deleted or
private) are listed there too and simply have no row.

    python freelancer/fetch_job_texts.py --pause 3
"""

import argparse
import datetime as dt
import json
import urllib.error
from pathlib import Path

import sample_projects
from sample_projects import drop_partial_line, flatten, lookup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/freelancer")
    ap.add_argument("--since", default="2019-01-01")
    ap.add_argument("--pause", type=float, default=3)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause

    d = Path(a.data)
    since = dt.datetime.fromisoformat(a.since).replace(tzinfo=dt.UTC).timestamp()
    who = {}
    for l in open(d / "reviews/freelancers.jsonl"):
        r = json.loads(l)
        if r["time_submitted"] >= since and r.get("role") == "freelancer":
            who.setdefault(r["project_id"], (r["to_user_id"], r["time_submitted"]))

    out, done_f = d / "freelancers/jobs.jsonl", d / "freelancers/jobs_done.txt"
    for f in (out, done_f):
        drop_partial_line(f)
    done = {int(l) for l in open(done_f)} if done_f.exists() else set()
    todo = sorted(set(who) - done)
    print(f"{len(todo):,} of {len(who):,} jobs to look up", flush=True)
    for i in range(0, len(todo), 100):
        ids = todo[i:i + 100]
        try:
            ps, users = lookup(ids, details=True)
        except urllib.error.HTTPError as e:  # 4xx other than 429: skip the batch, don't crash-loop
            print(f"  batch at {ids[0]}: HTTP {e.code}, skipped", flush=True)
            ps, users = [], {}
        with open(out, "a") as f:
            for p in ps:
                fl, t = who[p["id"]]
                row = flatten(p, users) | {"freelancer_id": fl, "review_time": t}
                row["month"] = row["date"][:7]
                f.write(json.dumps(row) + "\n")
        with open(done_f, "a") as f:
            f.write("".join(f"{x}\n" for x in ids))
        if i // 100 % 20 == 0:
            print(f"  {i + len(ids):,}/{len(todo):,}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
