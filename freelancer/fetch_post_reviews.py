"""Client reviews of the jobs hired on the monthly sample's software posts: agreed bid, amount paid, completion.

Posts and bids show the agreed price but not what was paid in the end; the client's review of the finished job
does (bid_amount, paid_amount, review_project_status). This pulls those reviews for every sampled post in the
platform's software categories, so payment outcomes come from the same random sample as hiring and bids.
A job that was hired but not (yet) reviewed has no row.

    python freelancer/fetch_post_reviews.py --pause 2

Rows go to monthly/reviews.jsonl (the API's review object, currency reduced to its code); a chunk of posts goes
to monthly/reviews_done.txt once all its pages are in, so a restart picks up after the last finished chunk.
"""

import argparse
import json
import time
import urllib.error
from pathlib import Path

import sample_projects
from sample_projects import drop_partial_line, get

SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}
CHUNK = 50


def reviews(ids):
    rows = []
    for page in range(20):
        r = get("reviews/", {"projects[]": ids, "limit": 100, "offset": 100 * page})
        revs = r.get("reviews") or []
        rows += [v | {"currency": (v.get("currency") or {}).get("code")} for v in revs if v.get("role") == "freelancer"]
        if len(revs) < 100:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/freelancer/monthly")
    ap.add_argument("--pause", type=float, default=2)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    d = Path(a.data)
    rows_f, done_f = d / "reviews.jsonl", d / "reviews_done.txt"
    drop_partial_line(rows_f)
    drop_partial_line(done_f)
    posts = [json.loads(l) for l in open(d / "projects.jsonl")]
    ids = sorted(p["id"] for p in posts if SOFTWARE & set(p["categories"] or []))
    done = set(map(int, done_f.read_text().split())) if done_f.exists() else set()
    todo = [i for i in ids if i not in done]
    chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
    print(f"{len(ids):,} software posts, {len(done):,} done, {len(chunks):,} calls to go", flush=True)
    with open(rows_f, "a") as f, open(done_f, "a") as dn:
        for n, ch in enumerate(chunks, 1):
            while True:
                try:
                    rows = reviews(ch)
                    break
                except urllib.error.HTTPError as e:  # a 4xx for the whole chunk: log it and move on
                    print(f"  chunk at {ch[0]}: HTTP {e.code}, skipped", flush=True)
                    rows = []
                    break
                except Exception as e:  # get() gave up after its own retries: keep waiting
                    print(f"  chunk at {ch[0]}: {e}; trying again in 10 min", flush=True)
                    time.sleep(600)
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            dn.write("".join(f"{i}\n" for i in ch))
            dn.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(chunks)}  {time.strftime('%H:%M')}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
