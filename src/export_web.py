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


def export_winners():
    """Category winners for every in-person championship with published results
    (2015-2019, 2023-2025; 2019 from the medallists list). Virtual 2020/2021 are excluded."""
    from common import normalise_category
    h = pd.read_csv(PROCESSED / "athlete_history.csv")
    h = h[(h["status"] == "OK") & ~h["virtual"].fillna(False).astype(bool) & (h["distance"] == 2000)]
    h = h[h["event"].map(lambda e: normalise_category(e) is not None)].copy()
    meta = h["event"].map(normalise_category).apply(pd.Series)
    h = pd.concat([h.drop(columns=[c for c in meta.columns if c in h.columns]), meta], axis=1)
    h = h.sort_values("seconds").drop_duplicates(["year", "category"])
    splits = pd.read_csv(PROCESSED / "bric_2000m_splits.csv").query("place == 1")
    splits = splits.set_index(["year", "category"])[["split1", "split2", "split3", "split4"]]
    splits = splits[~splits.index.duplicated()]
    recs = []
    for _, r in h.sort_values(["category", "year"]).iterrows():
        sp = [float(v) for v in splits.loc[(r["year"], r["category"])].to_numpy().ravel()[:4]] if (r["year"], r["category"]) in splits.index else None
        recs.append({"y": int(r["year"]), "c": r["category"], "a": r["age_group"], "s": r["sex"], "w": r["weight"],
                     "n": r["name"], "cl": "" if pd.isna(r["club"]) else r["club"], "f": round(float(r["seconds"]), 1),
                     "fs": None if pd.isna(r["field_size"]) else int(r["field_size"]), "sp": sp})
    (DOCS / "winners.json").write_text(json.dumps(recs, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {len(recs)} winners")


def main():
    export_winners()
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
