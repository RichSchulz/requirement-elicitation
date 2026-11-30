"""Per-category exposure measures from the Anthropic Economic Index 1P API data.

August 2025 (leaf and middle level): automation share, i.e. the share of
conversations whose collaboration pattern is directive or feedback loop, among
those with a classified pattern (the Index's own automation/augmentation split).

February 2026 (middle level): task success rate, mean AI autonomy (1-5),
speed-up, and the automation share. Speed-up is the log ratio of the mean
estimated time a professional needs alone (asked in hours) to the mean time the
user spent with Claude (asked in minutes; see the v4 appendix prompts).

    python freelancer/aei_measures.py      # writes aei_measures_aug.csv, aei_measures_feb.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

AUTO = ["directive", "feedback loop"]
PATTERNS = AUTO + ["task iteration", "learning", "validation"]


def _split(df):
    parts = df.cluster_name.str.rsplit("::", n=1)
    return df.assign(cat=parts.str[0], sub=parts.str[1])


def collaboration(a, level):
    c = _split(a[(a.facet == "request::collaboration") & (a.level == level)
                 & (a.variable == "request_collaboration_count")])
    c = c.pivot_table(index="cat", columns="sub", values="value", aggfunc="sum").reindex(columns=PATTERNS).fillna(0)
    out = pd.DataFrame({"auto": c[AUTO].sum(axis=1) / c.sum(axis=1), "directive": c["directive"] / c.sum(axis=1)})
    out["n_collab"] = c.sum(axis=1)
    return out


def mean_of(a, facet, level):
    x = _split(a[(a.facet == f"request::{facet}") & (a.level == level)
                 & (a.variable == f"request_{facet}_mean")])
    return x.set_index("cat").value.rename(facet)


def load(lit):
    lit = Path(lit)
    aug = pd.read_csv(lit / "aei_1p_api_2025-08.csv")
    aug = aug[aug.geo_id == "GLOBAL"]
    feb = pd.read_csv(lit / "aei_1p_api_2026-02.csv")
    feb = feb[feb.geo_id == "GLOBAL"]

    def count(a, level):
        r = a[(a.facet == "request") & (a.level == level) & (a.variable == "request_count")]
        return r.set_index("cluster_name").value.rename("n_conv")

    out_aug = {}
    for level, name in [(0, "leaf"), (1, "mid")]:
        out_aug[name] = collaboration(aug, level).join(count(aug, level), how="outer")

    ts = _split(feb[(feb.facet == "request::task_success") & (feb.level == 1)
                    & (feb.variable == "request_task_success_count")])
    ts = ts.pivot_table(index="cat", columns="sub", values="value", aggfunc="sum")
    m = collaboration(feb, 1).join(count(feb, 1), how="outer")
    m["success"] = ts["yes"] / (ts["yes"] + ts["no"])
    m = m.join(mean_of(feb, "ai_autonomy", 1)).join(mean_of(feb, "human_only_time", 1)) \
        .join(mean_of(feb, "human_with_ai_time", 1))
    m["speedup"] = np.log(60 * m.human_only_time / m.human_with_ai_time)  # hours vs minutes
    return out_aug["leaf"], out_aug["mid"], m


def attach(df, codes, lit):
    """Add measures to a frame with aug_leaf and feb_mid code columns."""
    leaf, mid, feb = load(lit)
    L, F = codes["aug_leaf"], codes["feb_l1"]
    df = df.copy()
    df["aug_leaf_name"] = df.aug_leaf.map(lambda c: L.get(c, {}).get("name"))
    df["aug_mid_name"] = df.aug_leaf.map(lambda c: L.get(c, {}).get("l1"))
    df["feb_mid_name"] = df.feb_mid.map(lambda c: F.get(c, {}).get("name"))
    df = df.join(leaf.add_prefix("aug_leaf_"), on="aug_leaf_name")
    df = df.join(mid.add_prefix("aug_mid_"), on="aug_mid_name")
    df = df.join(feb.add_prefix("feb_"), on="feb_mid_name")
    return df


if __name__ == "__main__":
    lit = Path("data/exposure_lit")
    leaf, mid, feb = load(lit)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 70)
    print(f"Aug 2025: {len(leaf)} leaf categories, {len(mid)} middle; Feb 2026: {len(feb)} middle\n")
    print("Feb 2026 measures, correlations across categories:")
    print(feb[["auto", "success", "ai_autonomy", "speedup"]].corr().round(2), "\n")
    print(feb.sort_values("auto")[["auto", "success", "ai_autonomy", "speedup", "n_conv"]].round(2).to_string())
    leaf.to_csv(lit / "aei_measures_aug_leaf.csv")
    mid.to_csv(lit / "aei_measures_aug_mid.csv")
    feb.to_csv(lit / "aei_measures_feb_mid.csv")
