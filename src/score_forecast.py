"""Score the frozen BRIC 2026 forecast against the real results.

The forecast is read from the git commit made BEFORE the championships (FROZEN_COMMIT), so the
score can't be improved after the fact by re-running the model.

    python score_forecast.py              # score 2026 (run after the racing on 5 Dec 2026)
    python score_forecast.py --dry-run    # test the whole pipeline on 2025 results vs the 2025 backtest

Outputs data/processed/forecast_scorecard_<year>.json and docs/scorecard.json (2026 only).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from scipy import stats

from common import DOCS, PROCESSED, RAW, USER_AGENT, fmt_time, normalise_category, to_seconds
from predict import MAIN, PRIOR_CAT, alias, norm
from scrape_racecreator import list_categories

FROZEN_COMMIT = "068e847"          # last commit before racing; holds the published forecast
RESULTS_2026 = "https://racecreator.online/BRIC26/Results"
BRIC26 = {"BRIC Open 2000m": "Men", "BRIC Women 2000m": "Women", "BRIC Under 23 Open 2000m": "U23 Men",
          "BRIC Under 23 Women 2000m": "U23 Women", "BRIC U19 Boys 2000m": "U19 Boys",
          "BRIC U19 Girls 2000m": "U19 Girls"}


def parse_results(html: str) -> pd.DataFrame:
    """Works for both the pre-race list and finished results: place, name, club, finish time."""
    rows = []
    for body in BeautifulSoup(html, "lxml").select("table tbody"):
        tr = body.find("tr", class_="rc-row")
        if tr is None:
            continue
        place = tr.find("td").get_text(strip=True)
        res = tr.select_one("td.rc-result")
        first = res.get_text(" ", strip=True).split(" ")[0] if res else ""
        rows.append({"name": body.get("data-name", "").strip(), "club": body.get("data-team", "").strip(),
                     "place": int(place) if place.isdigit() else None,
                     "finish": to_seconds(first) if re.match(r"^\d+:\d{2}\.\d$", first) else None,
                     "status": "OK" if place.isdigit() else (first or place or "NA")})
    return pd.DataFrame(rows)


def fetch_2026() -> pd.DataFrame:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    index = s.get(RESULTS_2026, timeout=30).text
    event_id, _ = list_categories(index)
    soup = BeautifulSoup(index, "lxml")
    out = []
    for btn in soup.select("button[data-handler]"):
        name_el = btn.select_one(".rc-name")
        name = name_el.get_text(strip=True) if name_el else ""
        if name not in BRIC26:
            continue
        r = s.get(RESULTS_2026, timeout=30, headers={"X-Requested-With": "XMLHttpRequest"},
                  params={"handler": btn["data-handler"], "recordId": btn["data-record-id"], "eventId": event_id})
        r.raise_for_status()
        raw = RAW / "racecreator" / "2026" / f"results_{btn['data-record-id']}.html"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(r.text, encoding="utf-8")
        out.append(parse_results(r.text).assign(category=BRIC26[name]))
    return pd.concat(out, ignore_index=True)


def results_2025_dry_run() -> pd.DataFrame:
    """2025 results from the cached RaceCreator pages, labelled like the 2026 categories."""
    idx = (RAW / "racecreator" / "2025" / "index.html").read_text(encoding="utf-8")
    _, cats = list_categories(idx)
    out = []
    for rid, name, _ in cats:
        meta = normalise_category(name)
        path = RAW / "racecreator" / "2025" / f"cat_{rid}.html"
        if not meta or not path.exists():
            continue
        cat = {v: k for k, v in PRIOR_CAT.items()}.get(meta["category"], meta["category"])
        if cat in MAIN:
            out.append(parse_results(path.read_text(encoding="utf-8")).assign(category=cat))
    return pd.concat(out, ignore_index=True)


def frozen_forecast() -> pd.DataFrame:
    txt = subprocess.run(["git", "show", f"{FROZEN_COMMIT}:data/processed/predictions_2026.json"],
                         capture_output=True, text=True, check=True, cwd=PROCESSED.parent.parent).stdout
    return pd.DataFrame(json.loads(txt)["predictions"])


def match(pred: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Attach each forecast rower's actual result (exact name, then first + last name)."""
    res = res.assign(k=res["name"].map(norm))
    res["k2"] = res["k"].map(alias)
    out = []
    for cat, p in pred.groupby("category"):
        r = res[res["category"] == cat]
        for _, row in p.iterrows():
            k = norm(row["name"])
            hit = r[r["k"] == k]
            if hit.empty:
                hit = r[r["k2"] == alias(k)]
            h = hit.iloc[0] if len(hit) else None
            out.append({**row.to_dict(), "actual_place": None if h is None else h["place"],
                        "actual_finish": None if h is None else h["finish"],
                        "actual_status": "not in results" if h is None else h["status"]})
    return pd.DataFrame(out)


def score(m: pd.DataFrame) -> dict:
    """Score the forecast on the rowers who actually finished."""
    fin = m[m["actual_place"].notna()].copy()
    if fin.empty:
        return {"status": "no results yet", "races": 0}
    fin["place"] = fin.groupby("category")["actual_finish"].rank(method="min")  # BRIC-only ranking
    fin["won"], fin["podium"] = fin["place"] == 1, fin["place"] <= 3
    races, briers, naive = [], [], []
    for cat, g in fin.groupby("category"):
        g = g.copy()
        # renormalise forecast chances over the rowers who actually raced
        g["pw"] = g["p_win"] / g["p_win"].sum()
        g["pp"] = g["p_podium"] * min(3, len(g)) / g["p_podium"].sum()
        g["pp"] = g["pp"].clip(upper=1)
        fav = g.loc[g["pw"].idxmax()]
        winner = g.loc[g["won"]].iloc[0]
        top3 = set(g.nlargest(3, "pp")["name"])
        actual3 = g.loc[g["podium"]].sort_values("place")
        hist = g[g["n_prior_results"] > 0]
        mae = float((hist["pred_time"] - hist["actual_finish"]).abs().mean()) if len(hist) else None
        briers.append(((g["pp"] - g["podium"]) ** 2).tolist())
        naive.append(((min(3, len(g)) / len(g) - g["podium"]) ** 2).tolist())
        races.append({
            "category": cat, "finishers": len(g), "entrants": int((m["category"] == cat).sum()),
            "favourite": fav["name"], "favourite_p_win": round(float(fav["pw"]), 3), "favourite_won": bool(fav["won"]),
            "favourite_place": int(fav["place"]),
            "winner": winner["name"], "winner_time": fmt_time(winner["actual_finish"]),
            "winner_p_win": round(float(winner["pw"]), 3),
            "winner_pred_rank": int(g["pw"].rank(ascending=False, method="min")[winner.name]),
            "podium": [{"name": r["name"], "time": fmt_time(r["actual_finish"]), "pred_podium": round(float(r["pp"]), 3)}
                       for _, r in actual3.iterrows()],
            "podium_hits": len(top3 & set(actual3["name"])),
            "rank_rho": round(float(stats.spearmanr(g["exp_place"], g["place"])[0]), 3) if len(g) > 2 else None,
            "time_mae_s": None if mae is None else round(mae, 1), "time_mae_n": int(len(hist)),
        })
    b = float(np.mean(sum(briers, [])))
    b0 = float(np.mean(sum(naive, [])))
    w = fin[fin["won"]]
    w_pw = [r["winner_p_win"] for r in races]
    return {
        "status": "scored", "races": len(races), "finishers": int(len(fin)),
        "favourites_won": int(sum(r["favourite_won"] for r in races)),
        "winners_in_top3": int(sum(r["winner_pred_rank"] <= 3 for r in races)),
        "podium_hits": int(sum(r["podium_hits"] for r in races)), "podium_slots": 3 * len(races),
        "brier": round(b, 4), "brier_naive": round(b0, 4), "brier_skill": round(1 - b / b0, 3),
        "winner_logloss": round(float(-np.mean(np.log(np.clip(w_pw, 1e-3, 1)))), 3),
        "not_started": int((m["actual_status"] != "OK").sum()),
        "by_race": races,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="test on 2025 results vs the 2025 backtest")
    args = ap.parse_args()
    if args.dry_run:
        bt = pd.read_csv(PROCESSED / "backtest_predictions.csv").query("year == 2025")
        pred = bt[["category", "name", "club", "n_prior_results", "pred_time", "p_win", "p_podium", "exp_place"]]
        res, year = results_2025_dry_run(), 2025
    else:
        pred, res, year = frozen_forecast(), fetch_2026(), 2026
    card = {"year": year, "frozen_commit": None if args.dry_run else FROZEN_COMMIT, **score(match(pred, res))}
    (PROCESSED / f"forecast_scorecard_{year}{'_dryrun' if args.dry_run else ''}.json").write_text(json.dumps(card, indent=1, default=str))
    if not args.dry_run and card["status"] == "scored":
        (DOCS / "scorecard.json").write_text(json.dumps(card, separators=(",", ":"), default=str))
    return card


if __name__ == "__main__":
    c = main()
    print({k: v for k, v in c.items() if k != "by_race"})
    if c.get("by_race"):
        print(pd.DataFrame(c["by_race"]).drop(columns="podium").to_string())
