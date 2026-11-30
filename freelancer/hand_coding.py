"""Blind hand-coding sheets to validate the classification and the post scores.

    python freelancer/hand_coding.py make            # writes the sheets (once; refuses to overwrite)
    python freelancer/hand_coding.py score A.csv B.csv   # agreement, once coders have filled them in

`make` draws 50 software posts per June, shuffled, and writes to
data/freelancer/hand_coding/:

- sheet.csv: what coders fill in, blind (no dates, no LLM labels): the Index
  category (middle level, from categories.md), feasibility and completeness.
- check.csv: done after sheet.csv. Shows the LLM's leaf category; the coder
  says whether it fits.
- categories.md: the 92 middle-level categories, grouped by area.
- key.csv: post IDs, months and LLM labels. Coders must not open it.

The rubric is freelancer/hand_coding_rubric.md.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/freelancer")
OUT = DATA / "hand_coding"
PER_YEAR = 50


def mid_codes(codes):
    """Middle-level categories, coded M01.. in area order."""
    seen = {}
    for leaf in codes["aug_leaf"].values():
        key = (leaf["l2_code"], leaf["l1"])
        if key not in seen:
            seen[key] = f"M{len(seen) + 1:02d}"
    return seen


def make():
    if (OUT / "sheet.csv").exists():
        sys.exit(f"{OUT}/sheet.csv exists; delete it first if you really want a new draw")
    OUT.mkdir(parents=True, exist_ok=True)
    codes = json.load(open(DATA / "aei_codes.json"))
    mids = mid_codes(codes)
    s1 = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "aei_stage1.jsonl")}
    s2 = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "aei_stage2.jsonl")}
    sc = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "scores_all.jsonl")}
    posts = [json.loads(l) for l in open(DATA / "projects.jsonl")]
    posts = [p for p in posts if p["id"] in s1 and p["description"]]

    rng = random.Random(20261023)
    draw = []
    for m in sorted({p["month"] for p in posts}):
        pool = [p for p in posts if p["month"] == m]
        draw += rng.sample(pool, min(PER_YEAR, len(pool)))
    rng.shuffle(draw)

    sheet, check, key = [], [], []
    for i, p in enumerate(draw, 1):
        cid = f"H{i:03d}"
        text = {"code_id": cid, "title": p["title"], "description": (p["description"] or "")[:4000]}
        sheet.append(text | {"category_code": "", "feasibility_1_5": "", "completeness_1_5": "", "notes": ""})
        leaf = s2.get(p["id"], {}).get("aug_leaf", "NONE")
        L = codes["aug_leaf"].get(leaf)
        check.append({"code_id": cid, "title": p["title"],
                      "llm_category": f"{L['name']}: {L['desc']}" if L else "NONE (no category fits)",
                      "fits_yes_partly_no": ""})
        s = sc.get(p["id"], {})
        key.append({"code_id": cid, "post_id": p["id"], "month": p["month"],
                    "llm_aug_top": s1[p["id"]]["aug_top"],
                    "llm_mid_code": mids.get((L["l2_code"], L["l1"])) if L else "NONE",
                    "llm_leaf": leaf, "llm_feb_mid": s1[p["id"]]["feb_mid"],
                    "llm_feasibility": s.get("feasibility"), "llm_completeness": s.get("completeness"),
                    "ai_drafted": s.get("ai_drafted")})
    pd.DataFrame(sheet).to_csv(OUT / "sheet.csv", index=False)
    pd.DataFrame(check).to_csv(OUT / "check.csv", index=False)
    pd.DataFrame(key).to_csv(OUT / "key.csv", index=False)

    lines = ["# Categories (Anthropic Economic Index, August 2025 1P API)\n",
             "Put the code of the closest category (e.g. M07) in `category_code`, or NONE.\n"]
    last = None
    for (c2, l1), mc in mids.items():
        if c2 != last:
            lines.append(f"\n## {codes['aug_l2'][c2]['name']}\n")
            last = c2
        lines.append(f"- **{mc}** {l1}")
    (OUT / "categories.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(sheet)} posts to {OUT}/ (sheet.csv, check.csv, categories.md, key.csv)")


def kappa(x, y):
    """Cohen's kappa for two label vectors."""
    labels = sorted(set(x) | set(y))
    po = np.mean(np.array(x) == np.array(y))
    pe = sum(np.mean(np.array(x) == l) * np.mean(np.array(y) == l) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def wkappa(x, y, k=5):
    """Quadratic-weighted kappa for 1..k ratings."""
    x, y = np.asarray(x, int) - 1, np.asarray(y, int) - 1
    O = np.zeros((k, k))
    for i, j in zip(x, y):
        O[i, j] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.subtract.outer(np.arange(k), np.arange(k)) ** 2 / (k - 1) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


def score(files):
    key = pd.read_csv(OUT / "key.csv")
    key["year"] = key.month.str[:4].astype(int)
    codes = json.load(open(DATA / "aei_codes.json"))
    area_of = {mc: c2 for (c2, _), mc in mid_codes(codes).items()} | {"NONE": "NONE"}
    coders = []
    for f in files:
        c = pd.read_csv(f).dropna(subset=["category_code"])
        c["category_code"] = c.category_code.str.strip().str.upper()
        coders.append(c.merge(key, on="code_id"))
    for f, c in zip(files, coders):
        print(f"== {f}: {len(c)} posts coded, LLM vs coder ==")
        c["area"] = c.category_code.map(area_of)
        c["llm_area"] = c.llm_mid_code.map(area_of)
        for y, g in [("all", c)] + list(c.groupby("year")):
            ok = g.dropna(subset=["feasibility_1_5", "llm_feasibility"])
            print(f"  {y}: n={len(g)}  middle category agree {np.mean(g.category_code == g.llm_mid_code):.2f} "
                  f"(kappa {kappa(g.category_code, g.llm_mid_code):.2f}), "
                  f"area agree {np.mean(g.area == g.llm_area):.2f}, "
                  f"feasibility weighted kappa {wkappa(ok.feasibility_1_5, ok.llm_feasibility):.2f}")
    if len(coders) == 2:
        b = coders[0].merge(coders[1], on="code_id", suffixes=("_a", "_b"))
        ok = b.dropna(subset=["feasibility_1_5_a", "feasibility_1_5_b"])
        print(f"== coder vs coder (n={len(b)}): middle category kappa "
              f"{kappa(b.category_code_a, b.category_code_b):.2f}, feasibility weighted kappa "
              f"{wkappa(ok.feasibility_1_5_a, ok.feasibility_1_5_b):.2f}  (the ceiling for LLM agreement)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"]:
        make()
    elif sys.argv[1:2] == ["score"]:
        score(sys.argv[2:])
    else:
        print(__doc__)
