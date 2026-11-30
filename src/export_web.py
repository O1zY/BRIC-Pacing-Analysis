"""Export a compact per-rower JSON for the interactive dashboard (docs/rowers.json).

All aggregation happens in the browser so the filters can drive every chart.
"""
import json

import pandas as pd

from common import DOCS, PROCESSED

KEEP = {
    "year": "y", "category": "c", "age_group": "a", "sex": "s", "weight": "w",
    "race_id": "race", "field_size": "fs", "place": "p", "name": "n", "club": "cl",
    "finish": "f", "split1": "s1", "split2": "s2", "split3": "s3", "split4": "s4",
    "rate1": "r1", "rate2": "r2", "rate3": "r3", "rate4": "r4",
    "pos1": "q1", "pos2": "q2", "pos3": "q3",
    "pct1": "x1", "pct2": "x2", "pct3": "x3", "pct4": "x4",
    "finish_pctile": "fp", "archetype": "arch", "start_vs_mid_pct": "sv", "tier": "t",
}


def main():
    df = pd.read_csv(PROCESSED / "rower_metrics.csv")[list(KEEP)].rename(columns=KEEP)
    for col in ["x1", "x2", "x3", "x4", "sv"]:
        df[col] = df[col].round(2)
    df["fp"] = df["fp"].round(4)
    df["cl"] = df["cl"].fillna("")
    recs = df.where(df.notna(), None).to_dict(orient="records")
    # One record per line keeps the file diff-able and readable.
    body = "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in recs) + "\n]\n"
    (DOCS / "rowers.json").write_text(body, encoding="utf-8")
    print(f"wrote {len(recs)} rows, {len(body)/1024:.0f} KB")


if __name__ == "__main__":
    main()
