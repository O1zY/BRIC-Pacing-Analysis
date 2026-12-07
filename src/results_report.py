"""Build docs/results.json for the 2026 results page: the frozen forecast next to what happened.

    python results_report.py            # after score_forecast.py has been run

Uses the forecast frozen at score_forecast.FROZEN_COMMIT, the saved official results and the
scorecard. Also re-runs the three model versions that were not chosen, so the page can show what
each would have said about the medallists (an honest check on the model-selection decision).
"""
import json

import numpy as np
import pandas as pd

import predict
import score_forecast as sf
from common import DOCS, PROCESSED, fmt_time

CATS = ["Men", "Women", "U23 Men", "U23 Women", "U19 Boys", "U19 Girls"]


def main():
    pred = sf.frozen_forecast()
    res = sf.results_2026_saved()
    m = sf.match(pred, res)
    card = json.loads((PROCESSED / "forecast_scorecard_2026.json").read_text())
    bt = json.loads((PROCESSED / "predictions_2026.json").read_text())["backtest"]

    cats, gb_deb, beat = {}, {}, {}
    for cat in CATS:
        g = m[m["category"] == cat].copy()
        raced = g["actual_place"].notna()
        g["pw"] = np.where(raced, g["p_win"] / g.loc[raced, "p_win"].sum(), np.nan)
        rows = []
        for _, r in g.sort_values(["actual_place", "p_win"], ascending=[True, False], na_position="last").iterrows():
            rows.append({"name": r["name"], "club": r["club"] if isinstance(r["club"], str) else "",
                         "gb": bool(r["gb"]), "debutant": int(r["n_prior_results"]) == 0,
                         "p_win": round(float(r["p_win"]), 4), "p_podium": round(float(r["p_podium"]), 4),
                         "p_win_raced": None if pd.isna(r["pw"]) else round(float(r["pw"]), 4),
                         "pred_time": round(float(r["pred_time"]), 1), "pred_lo": round(float(r["pred_lo"]), 1),
                         "pred_hi": round(float(r["pred_hi"]), 1),
                         "place": None if pd.isna(r["actual_place"]) else int(r["actual_place"]),
                         "finish": None if pd.isna(r["actual_finish"]) else round(float(r["actual_finish"]), 1),
                         "status": r["actual_status"], "basis": r["basis"]})
        cats[cat] = {"entrants": int(len(g)), "finishers": int(raced.sum()), "did_not_start": int((~raced).sum()),
                     "rows": rows}
        d = g[(g["n_prior_results"] == 0) & g["gb"]]
        if len(d):
            gb_deb[cat] = {"expected_podium": round(float(d["p_podium"].sum()), 2),
                           "expected_win": round(float(d["p_win"].sum()), 2),
                           "actual_podium": int((d["actual_place"] <= 3).sum()),
                           "medallists": d.loc[d["actual_place"] <= 3].sort_values("actual_place")["name"].tolist(),
                           "entrants": int(len(d))}
        h = g[raced & (g["n_prior_results"] > 0)]
        if len(h):
            diff = h["actual_finish"] - h["pred_time"]
            beat[cat] = {"n": int(len(h)), "faster": int((diff < 0).sum()), "median_diff_s": round(float(diff.median()), 1)}

    # What the versions that weren't chosen would have said about the medallists and favourites.
    hist = predict.load_history()
    entries = pd.read_csv(PROCESSED / "entries_2026.csv")
    entries = entries[entries["category"].isin(["Men", "Women"])]
    years = sorted(hist["year"].unique())
    focus = {c: set(r["name"] for r in cats[c]["rows"] if r["place"] and r["place"] <= 3) |
             {max(cats[c]["rows"], key=lambda r: r["p_win"])["name"]} for c in ["Men", "Women"]}
    versions = {}
    for key, var in predict.VARIANTS.items():
        p, _ = predict.predict(entries, hist, 2026, var, years, with_dns=False)
        for c in ["Men", "Women"]:
            for n in focus[c]:
                row = p[(p["category"] == c) & (p["name"] == n)]
                if len(row):
                    versions.setdefault(c, {}).setdefault(n, {})[key] = round(float(row["p_win"].iloc[0]), 3)
    out = {
        "frozen_commit": sf.FROZEN_COMMIT, "scorecard": card,
        "backtest": {k: bt[k] for k in ("favourite_won", "races", "winner_in_pred_top3", "podium_hits",
                                        "podium_slots", "brier_skill", "chosen_variant")},
        "variant_labels": {k: v["label"] for k, v in predict.VARIANTS.items()},
        "categories": cats, "gb_debutants": gb_deb, "beat_prediction": beat, "versions": versions,
    }
    (DOCS / "results.json").write_text(json.dumps(out, separators=(",", ":"), default=str))
    return out


if __name__ == "__main__":
    o = main()
    print({k: o["scorecard"][k] for k in ("favourites_won", "winners_in_top3", "podium_hits", "brier_skill")})
    print(o["gb_debutants"])
    print(o["beat_prediction"])
    print(json.dumps(o["versions"], indent=1))
    for c in CATS:
        print(c, [(r["place"], r["name"], fmt_time(r["finish"]) if r["finish"] else r["status"], r["p_win_raced"]) for r in o["categories"][c]["rows"][:3]])
