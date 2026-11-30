"""Combine all sources into one tidy, validated dataset: data/processed/bric_2000m_splits.csv"""
from __future__ import annotations

import numpy as np
import pandas as pd

import parse_2018_pdf
import scrape_racecreator
from common import PROCESSED

COLS = ["year", "category", "age_group", "sex", "weight", "place", "name", "club",
        "split1", "split2", "split3", "split4", "rate1", "rate2", "rate3", "rate4",
        "cum1", "cum2", "cum3", "cum4", "finish", "status", "category_raw", "source"]


def build() -> pd.DataFrame:
    df = pd.concat([parse_2018_pdf.parse(), scrape_racecreator.scrape()], ignore_index=True)
    df = df[COLS].copy()

    report = {"rows_scraped": len(df)}
    split_cols = ["split1", "split2", "split3", "split4"]

    # 1. Need a finish place and all four 500m splits
    ok = df["status"].eq("OK") & df[split_cols].notna().all(axis=1) & df["finish"].notna()
    report["dropped_incomplete"] = int((~ok).sum())
    df = df[ok].copy()

    # 2. Splits must add up to the finish time (tolerance 0.5s for rounding)
    df["split_sum_error"] = (df[split_cols].sum(axis=1) - df["finish"]).abs()
    bad = df["split_sum_error"] > 0.5
    report["dropped_split_mismatch"] = int(bad.sum())
    df = df[~bad].drop(columns="split_sum_error")

    # 3. Sanity: a 500m split outside 1:15-3:30 is a data glitch for 2k racing
    glitch = ~df[split_cols].apply(lambda s: s.between(75, 210)).all(axis=1)
    report["dropped_implausible_split"] = int(glitch.sum())
    df = df[~glitch]

    # 4. Recompute cumulative from splits (2018 PDF gives intervals only)
    cum = df[split_cols].cumsum(axis=1).round(1)
    for i in range(4):
        df[f"cum{i+1}"] = cum.iloc[:, i]

    # 5. Field size + re-rank on finish time within each year/category (robust to DNFs)
    g = df.groupby(["year", "category"])
    df["field_size"] = g["finish"].transform("size")
    df["place"] = g["finish"].rank(method="min").astype(int)
    df["race_id"] = df["year"].astype(str) + " " + df["category"]

    df = df.sort_values(["year", "category", "place"]).reset_index(drop=True)
    df.to_csv(PROCESSED / "bric_2000m_splits.csv", index=False)
    report["rows_final"] = len(df)
    pd.Series(report).to_csv(PROCESSED / "data_quality_report.csv", header=["count"])
    print(pd.Series(report))
    return df


if __name__ == "__main__":
    d = build()
    print(d.pivot_table(index="category", columns="year", values="finish", aggfunc="size", fill_value=0))
