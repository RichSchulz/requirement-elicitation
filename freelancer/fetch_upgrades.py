"""Paid upgrades and direct-hire flags of the monthly sample's software posts.

A client can pay for upgrades when posting. The one that matters here is Recruiter ("recruiter"/"assisted"):
Freelancer staff contact the client to help write the brief and shortlist bidders, i.e. the platform sells
requirement elicitation. "hireme" marks a post made to hire one named freelancer directly. projects.jsonl
does not carry these, so this looks the posts up again, 100 per call.

    python freelancer/fetch_upgrades.py --pause 1.5

One row per post in monthly/upgrades.jsonl: id, hireme, local, the upgrades that are switched on, the post's
current status. Posts the API no longer returns (deleted or hidden) have no row. Resumable: posts already in
the file are skipped.
"""

import argparse
import json
from pathlib import Path

import sample_projects
from sample_projects import drop_partial_line, get

SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/freelancer/monthly")
    ap.add_argument("--pause", type=float, default=1.5)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    d = Path(a.data)
    out = d / "upgrades.jsonl"
    drop_partial_line(out)
    posts = [json.loads(l) for l in open(d / "projects.jsonl")]
    ids = sorted({p["id"] for p in posts if SOFTWARE & set(p["categories"] or [])})
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    tried = d / "upgrades_done.txt"
    done |= set(map(int, tried.read_text().split())) if tried.exists() else set()
    todo = [i for i in ids if i not in done]
    print(f"{len(ids):,} software posts, {len(todo):,} to look up", flush=True)
    with open(out, "a") as f, open(tried, "a") as tr:
        for n, k in enumerate(range(0, len(todo), 100), 1):
            ch = todo[k:k + 100]
            ps = get("projects/", {"projects[]": ch, "upgrade_details": "true"})["projects"]
            for p in (ps.values() if isinstance(ps, dict) else ps):
                up = p.get("upgrades") or {}
                f.write(json.dumps({"id": p["id"], "hireme": bool(p.get("hireme")), "local": bool(p.get("local")),
                                    "upgrades": sorted(u for u, v in up.items() if v is True),
                                    "status": p.get("frontend_project_status")}) + "\n")
            f.flush()
            tr.write("".join(f"{i}\n" for i in ch))
            tr.flush()
            if n % 50 == 0:
                print(f"  {n * 100:,}/{len(todo):,}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
