"""Pacing analysis of BRIC 2000m races (2018, 2023-2025, headline categories).

Outputs data/processed/rower_metrics.csv and data/processed/findings.json, which the
dashboard and the write-up are built from.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from common import PROCESSED, fmt_time

MIN_FIELD = 5          # races smaller than this are excluded from "who wins" stats
THRESH = 0.01          # 1% of pace = "meaningfully" faster/slower (~1s at 1:40/500m)
SEG = ["0-500m", "500-1000m", "1000-1500m", "1500-2000m"]
ARCHETYPES = ["Classic U", "Fly & die", "Build & sprint", "Even"]


def load() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "bric_2000m_splits.csv")


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["avg_split"] = df["finish"] / 4
    for i in range(1, 5):
        # 100 = race-average pace; <100 faster than own average, >100 slower
        df[f"pct{i}"] = df[f"split{i}"] / df["avg_split"] * 100
    g = df.groupby("race_id")
    for i in range(1, 4):
        df[f"pos{i}"] = g[f"cum{i}"].rank(method="min").astype(int)
    df["pos4"] = df["place"]
    # Finish percentile: 0 = winner, 1 = last
    df["finish_pctile"] = np.where(df["field_size"] > 1,
                                   (df["place"] - 1) / (df["field_size"] - 1), 0.0)
    df["gap_to_winner_pct"] = (df["finish"] / g["finish"].transform("min") - 1) * 100

    mid = (df["split2"] + df["split3"]) / 2
    fast_start = df["split1"] < mid * (1 - THRESH)
    sprint = df["split4"] < mid * (1 - THRESH)
    df["archetype"] = np.select(
        [fast_start & sprint, fast_start & ~sprint, ~fast_start & sprint],
        ARCHETYPES[:3], default="Even")
    df["start_vs_mid_pct"] = (mid - df["split1"]) / mid * 100       # +ve = faster start
    df["finish_vs_mid_pct"] = (mid - df["split4"]) / mid * 100      # +ve = sprint finish
    df["split_cv"] = df[[f"split{i}" for i in range(1, 5)]].std(axis=1) / df["avg_split"] * 100
    df["rate_mid"] = (df["rate2"] + df["rate3"]) / 2
    df["rate_lift"] = df["rate4"] - df["rate_mid"]
    df["tier"] = pd.cut(df["finish_pctile"], [-0.01, 0.25, 0.75, 1.0],
                        labels=["Top quarter", "Middle half", "Bottom quarter"])
    df.loc[df["place"] <= 3, "podium"] = True
    df["podium"] = df["podium"].fillna(False).astype(bool)
    return df


def leader_conversion(df):
    races = df[df["field_size"] >= MIN_FIELD]
    out = {"n_races": int(races["race_id"].nunique())}
    rows = []
    for rid, r in races.groupby("race_id"):
        winner = r.loc[r["place"] == 1].iloc[0]
        rec = {"race_id": rid, "year": int(winner["year"]), "category": winner["category"],
               "field_size": int(winner["field_size"]), "winner": winner["name"],
               "winner_time": fmt_time(winner["finish"])}
        for i, cp in enumerate(["500m", "1000m", "1500m"], start=1):
            rec[f"winner_pos_{cp}"] = int(winner[f"pos{i}"])
            leaders = r[r[f"pos{i}"] == 1]
            rec[f"leader_won_{cp}"] = bool((leaders["place"] == 1).any())
        # How many times did the lead change hands across checkpoints?
        leaders_seq = [r.loc[r[f"pos{i}"] == 1, "name"].iloc[0] for i in range(1, 5)]
        rec["lead_changes"] = sum(a != b for a, b in zip(leaders_seq, leaders_seq[1:]))
        rows.append(rec)
    lc = pd.DataFrame(rows)
    for cp in ["500m", "1000m", "1500m"]:
        out[f"leader_won_{cp}_pct"] = round(lc[f"leader_won_{cp}"].mean() * 100, 1)
        out[f"leader_won_{cp}_n"] = int(lc[f"leader_won_{cp}"].sum())
    out["winner_pos_500m_dist"] = lc["winner_pos_500m"].clip(upper=5).value_counts().sort_index().to_dict()
    out["winner_top3_at_500m_pct"] = round((lc["winner_pos_500m"] <= 3).mean() * 100, 1)
    out["wire_to_wire_pct"] = round((lc["lead_changes"] == 0).mean() * 100, 1)
    out["median_winner_pos_500m"] = float(lc["winner_pos_500m"].median())
    out["worst_winner_pos_500m"] = lc.sort_values("winner_pos_500m").iloc[-1][
        ["race_id", "winner", "winner_pos_500m", "field_size"]].to_dict()
    lc.to_csv(PROCESSED / "race_leader_summary.csv", index=False)
    return out, lc


def checkpoint_correlation(df):
    """Spearman rho between rank at checkpoint and final place, pooled within races."""
    races = df[df["field_size"] >= MIN_FIELD]
    res = {}
    for i, cp in enumerate(["500m", "1000m", "1500m"], start=1):
        rhos = [stats.spearmanr(r[f"pos{i}"], r["place"])[0]
                for _, r in races.groupby("race_id")]
        res[cp] = round(float(np.nanmean(rhos)), 3)
    # Pooled finish-time correlation with each individual 500m split (all rowers)
    res["split_vs_finish_r"] = {SEG[i - 1]: round(float(np.corrcoef(df[f"split{i}"], df["finish"])[0, 1]), 3)
                                for i in range(1, 5)}
    return res


def win_probability(df):
    """P(win) and P(podium) given rank at each checkpoint (races >= MIN_FIELD)."""
    races = df[df["field_size"] >= MIN_FIELD]
    rows = []
    for i, cp in enumerate(["500m", "1000m", "1500m"], start=1):
        for pos in range(1, 6):
            sub = races[races[f"pos{i}"] == pos]
            if len(sub):
                rows.append({"checkpoint": cp, "position": pos, "n": len(sub),
                             "p_win": round((sub["place"] == 1).mean() * 100, 1),
                             "p_podium": round((sub["place"] <= 3).mean() * 100, 1)})
    return rows


def position_changes(df):
    races = df[df["field_size"] >= MIN_FIELD].copy()
    out = {}
    for a, b, seg in [(1, 2, "500-1000m"), (2, 3, "1000-1500m"), (3, 4, "1500-2000m")]:
        delta = races[f"pos{a}"] - races[f"pos{b}"]                  # +ve = gained places
        norm = delta.abs() / (races["field_size"] - 1)
        out[seg] = {"mean_places_moved": round(delta.abs().mean(), 2),
                    "mean_pct_of_field_moved": round(norm.mean() * 100, 1),
                    "pct_rowers_changed_position": round((delta != 0).mean() * 100, 1)}
    # Podium finishers: positions gained/lost from 500m to finish
    pod = races[races["podium"]]
    out["podium_from_outside_top3_at_500m_pct"] = round((pod["pos1"] > 3).mean() * 100, 1)
    out["podium_from_outside_top3_at_1500m_pct"] = round((pod["pos3"] > 3).mean() * 100, 1)
    return out


def pacing_profiles(df):
    def prof(sub):
        return [round(sub[f"pct{i}"].mean(), 2) for i in range(1, 5)]
    out = {"all": prof(df)}
    for col in ["tier", "age_group", "sex", "weight", "archetype"]:
        out[col] = {str(k): prof(v) for k, v in df.groupby(col, observed=True)}
    out["winners"] = prof(df[(df["place"] == 1) & (df["field_size"] >= MIN_FIELD)])
    out["by_year_winners"] = {int(y): prof(v) for y, v in
                              df[(df["place"] == 1) & (df["field_size"] >= MIN_FIELD)].groupby("year")}
    return out


def archetype_stats(df):
    df = df[df["field_size"] >= MIN_FIELD]
    t = df.groupby("archetype").agg(n=("name", "size"),
                                    mean_finish_pctile=("finish_pctile", "mean"),
                                    podium_rate=("podium", "mean"),
                                    mean_gap_to_winner=("gap_to_winner_pct", "mean"))
    t["share_pct"] = t["n"] / t["n"].sum() * 100
    t = t.reindex(ARCHETYPES).round(3)
    mix = {}
    for col in ["tier", "age_group", "sex", "weight"]:
        ct = pd.crosstab(df[col], df["archetype"], normalize="index") * 100
        mix[col] = ct.reindex(columns=ARCHETYPES).round(1).to_dict(orient="index")
    # Kruskal-Wallis: does finish percentile differ by archetype?
    groups = [g["finish_pctile"].values for _, g in df.groupby("archetype")]
    kw = stats.kruskal(*groups)
    return {"n_rowers": len(df), "table": t.reset_index().to_dict(orient="records"), "mix": {k: {str(a): b for a, b in v.items()} for k, v in mix.items()},
            "kruskal_H": round(float(kw.statistic), 2), "kruskal_p": float(kw.pvalue)}


def start_effect(df):
    """Does going out harder than your own race pace help or hurt?"""
    df = df[df["field_size"] >= MIN_FIELD]
    r, p = stats.spearmanr(df["start_vs_mid_pct"], df["finish_pctile"])
    r2, p2 = stats.spearmanr(df["finish_vs_mid_pct"], df["finish_pctile"])
    r3, p3 = stats.spearmanr(df["split_cv"], df["finish_pctile"])
    bins = pd.cut(df["start_vs_mid_pct"], [-50, 0, 1, 2, 3, 5, 50],
                  labels=["Slower than mid", "0-1%", "1-2%", "2-3%", "3-5%", ">5%"])
    by_bin = df.groupby(bins, observed=True).agg(n=("name", "size"),
                                                 mean_pctile=("finish_pctile", "mean")).round(3)
    return {"start_vs_pctile_rho": round(float(r), 3), "start_p": float(p),
            "sprint_vs_pctile_rho": round(float(r2), 3), "sprint_p": float(p2),
            "cv_vs_pctile_rho": round(float(r3), 3), "cv_p": float(p3),
            "by_start_bin": {str(k): v for k, v in by_bin.to_dict(orient="index").items()}}


def stroke_rate(df):
    d = df.dropna(subset=["rate1", "rate2", "rate3", "rate4"])
    out = {"n": len(d), "mean_by_segment": [round(d[f"rate{i}"].mean(), 1) for i in range(1, 5)]}
    out["by_tier"] = {str(k): [round(v[f"rate{i}"].mean(), 1) for i in range(1, 5)]
                      for k, v in d.groupby("tier", observed=True)}
    out["by_sex"] = {k: [round(v[f"rate{i}"].mean(), 1) for i in range(1, 5)] for k, v in d.groupby("sex")}
    out["by_age"] = {k: [round(v[f"rate{i}"].mean(), 1) for i in range(1, 5)] for k, v in d.groupby("age_group")}
    out["mean_rate_lift"] = round(d["rate_lift"].mean(), 1)
    out["rate_lift_by_tier"] = {str(k): round(v["rate_lift"].mean(), 1) for k, v in d.groupby("tier", observed=True)}
    r, p = stats.spearmanr(d["rate_mid"], d["finish_pctile"])
    out["mid_rate_vs_pctile_rho"], out["mid_rate_p"] = round(float(r), 3), float(p)
    r, p = stats.spearmanr(d["rate_lift"], d["finish_pctile"])
    out["lift_vs_pctile_rho"], out["lift_p"] = round(float(r), 3), float(p)
    # Within-sex: distance per stroke proxy (metres per stroke in middle 1000m)
    d = d.assign(m_per_stroke=500 / ((d["split2"] + d["split3"]) / 2 * d["rate_mid"] / 60))
    out["m_per_stroke_by_tier"] = {str(k): round(v["m_per_stroke"].mean(), 2) for k, v in d.groupby("tier", observed=True)}
    return out


def winning_times(df):
    w = df[df["place"] == 1][["year", "category", "name", "club", "finish", "field_size",
                               "split1", "split2", "split3", "split4"]].copy()
    w["finish_fmt"] = w["finish"].map(fmt_time)
    w.to_csv(PROCESSED / "winners.csv", index=False)
    top = df[df["place"] <= 3].groupby(["category", "year"])["finish"].mean().unstack().round(1)
    return {"winners": w.sort_values(["category", "year"]).to_dict(orient="records"),
            "podium_mean": {c: {int(y): v for y, v in r.dropna().items()} for c, r in top.iterrows()}}


def main():
    df = add_metrics(load())
    df.to_csv(PROCESSED / "rower_metrics.csv", index=False)
    lead, _ = leader_conversion(df)
    findings = {
        "dataset": {"rowers": len(df), "races": int(df["race_id"].nunique()),
                    "years": sorted(df["year"].unique().tolist()),
                    "categories": sorted(df["category"].unique().tolist()),
                    "races_min_field": lead["n_races"]},
        "leader_conversion": lead,
        "checkpoint_rank_correlation": checkpoint_correlation(df),
        "win_probability": win_probability(df),
        "position_changes": position_changes(df),
        "pacing_profiles": pacing_profiles(df),
        "archetypes": archetype_stats(df),
        "start_effect": start_effect(df),
        "stroke_rate": stroke_rate(df),
        "winning_times": winning_times(df),
    }
    (PROCESSED / "findings.json").write_text(json.dumps(findings, indent=2, default=str))
    return df, findings


if __name__ == "__main__":
    _, f = main()
    print(json.dumps({k: v for k, v in f.items() if k != "winning_times"}, indent=1, default=str)[:9000])
