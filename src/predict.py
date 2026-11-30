"""Predict BRIC 2026 podiums from prior BRIC results, with an honest backtest on 2024 and 2025.

Model (all in log 500m-pace space):
  1. Every prior result -> 2k-equivalent pace. 500m / 1000m / timed events are converted with a
     Paul's-law style penalty of B seconds per doubling of distance, B fitted on rowers who raced
     both a 2k and a shorter event in the same year.
  2. Progression: log(target 2k pace) - log(prior eq. pace) regressed on years-gap by age stage
     (junior / U23 / senior) and on the source type. Residual SD by source = how much we trust it.
  3. Prior for each entrant = distribution of BRIC debutants in that category (split by GB Rowing
     Team status where there is enough data). Prior and history predictions are combined by
     inverse-variance weighting (normal-normal update).
  4. Monte Carlo: sample every entrant's time, rank, repeat -> P(win), P(podium), expected place.
     Optionally each entrant also fails to start with their category's historical DNS rate.
Every parameter is fitted using only data available before the year being predicted.
"""
from __future__ import annotations

import json
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats

from common import DOCS, PROCESSED, fmt_time, normalise_category

N_SIMS = 20000
RNG = np.random.default_rng(2026)
JUNIOR = re.compile(r"year \d|sixth form|u17|u19|junior", re.I)
U23 = re.compile(r"under 23|u23", re.I)
GB = re.compile(r"gb rowing|great britain", re.I)
# 2026 renamed Sixth Form -> U19; priors and history use the Sixth Form label
PRIOR_CAT = {"U19 Boys": "Sixth Form Boys", "U19 Girls": "Sixth Form Girls"}
MAIN = ["Men", "Women", "U23 Men", "U23 Women", "U19 Boys", "U19 Girls"]


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", s)).strip()


def alias(k: str) -> str:
    """first name + final surname token: 'jessica armstrong milburn' -> 'jessica milburn'."""
    parts = k.split()
    return f"{parts[0]} {parts[-1]}" if len(parts) >= 2 else k


def stage(event: str) -> str:
    return "junior" if JUNIOR.search(event) else "u23" if U23.search(event) else "senior"


def source(row) -> str:
    if row["distance"] == 2000:
        return "2k"
    if row["kind"] == "time":
        return "timed"
    return "500m" if row["distance"] <= 500 else "1000m"


def load_history() -> pd.DataFrame:
    h = pd.read_csv(PROCESSED / "athlete_history.csv")
    h["k"] = h["name"].map(norm)
    h["k2"] = h["k"].map(alias)
    h["gb"] = h["club"].fillna("").str.contains(GB)
    h["cat"] = h["event"].map(lambda n: (normalise_category(n) or {}).get("category"))
    h["stage"] = h["event"].map(stage)
    return h


# --------------------------------------------------------------------------- fitting
LEVEL_BINS = [-1, 3, 8, 15, 1000]
LOOKBACK = 3      # results older than this many years are ignored (treated as a debutant)
T_DF = 5          # Student-t noise: race-day surprises are more common than a normal allows   # % behind the category winner on the source result


def stage_shift(coef: dict, stage_: str, g: int) -> float:
    """Progression over g years. Juniors progress at the junior rate for 2 years, then U23 for 3,
    then senior; U23s at the U23 rate for 3 years, then senior."""
    plan = {"junior": ["junior"] * 2 + ["u23"] * 3, "u23": ["u23"] * 3, "senior": []}[stage_]
    return sum(coef[f"g_{plan[i] if i < len(plan) else 'senior'}"] for i in range(g))


def fit_params(h: pd.DataFrame, max_year: int, years=None) -> dict:
    years = set(years) if years is not None else {y for y in h["year"].unique() if y <= max_year}
    ok = h[(h["status"] == "OK") & h["year"].isin(years)].dropna(subset=["pace500", "distance"])
    ok = ok[ok["distance"] > 0].copy()
    ok["src"] = ok.apply(source, axis=1)

    # 1. distance conversion: seconds per doubling, same athlete same year
    two = ok[ok["src"] == "2k"][["k", "sex", "year", "pace500"]].rename(columns={"pace500": "p2k"})
    pair = ok[ok["src"] != "2k"].merge(two, on=["k", "sex", "year"])
    dbl = np.log2(2000 / pair["distance"])
    B = float(np.median((pair["p2k"] - pair["pace500"]) / dbl)) if len(pair) >= 10 else 6.5
    ok["eq"] = ok["pace500"] + B * np.log2(2000 / ok["distance"])
    # how far behind the winner of that event this result was (consistency depends on level)
    ok["gap"] = (ok["pace500"] / ok.groupby(["year", "event"])["pace500"].transform("min") - 1) * 100
    ok["lvl"] = pd.cut(ok["gap"], LEVEL_BINS, labels=False)

    # 2. progression: prior obs -> later headline 2k
    tgt = ok[(ok["src"] == "2k") & ok["cat"].notna()][["k", "sex", "year", "pace500"]]
    tgt = tgt.rename(columns={"year": "ty", "pace500": "tp"})
    pr = ok[["k", "sex", "year", "eq", "src", "stage", "lvl"]].merge(tgt, on=["k", "sex"])
    pr = pr[pr["year"] < pr["ty"]].copy()
    pr["g"] = pr["ty"] - pr["year"]
    pr["y"] = np.log(pr["tp"]) - np.log(pr["eq"])
    X = pd.DataFrame({f"g_{s}": pr["g"] * (pr["stage"] == s) for s in ["junior", "u23", "senior"]})
    for s in ["500m", "1000m", "timed"]:
        X[f"src_{s}"] = (pr["src"] == s).astype(float)
    coef, *_ = np.linalg.lstsq(X.values, pr["y"].values, rcond=None)
    coef = dict(zip(X.columns, coef))
    pr["res"] = pr["y"] - X.values @ np.array(list(coef.values()))
    sd_src = pr.groupby("src")["res"].std().to_dict()
    pooled = float(pr["res"].std())
    for s in ["2k", "500m", "1000m", "timed"]:
        if not np.isfinite(sd_src.get(s, np.nan)):
            sd_src[s] = pooled
    # residual SD by level (2k sources vs converted sources), robust to small bins
    pr["is2k"] = pr["src"] == "2k"
    sd_lvl = {}
    for is2k in (True, False):
        sub = pr[pr["is2k"] == is2k]
        fallback = float(sub["res"].std()) if len(sub) > 5 else pooled
        for lv in range(len(LEVEL_BINS) - 1):
            r = sub.loc[sub["lvl"] == lv, "res"]
            sd_lvl[(is2k, lv)] = float(r.std()) if len(r) >= 6 else fallback
    # enforce non-decreasing SD with level (closer to the winner = more consistent)
    for is2k in (True, False):
        run = 0.0
        for lv in range(len(LEVEL_BINS) - 1):
            run = max(run, sd_lvl[(is2k, lv)])
            sd_lvl[(is2k, lv)] = run
    # extra uncertainty per year of gap (seniors change less than juniors, so fit it pooled)
    gap_sd = float(np.sqrt(max(pr.loc[pr["g"] >= 2, "res"].var() - pr.loc[pr["g"] == 1, "res"].var(), 0)))
    if not np.isfinite(gap_sd):          # no 1-year pairs to compare against
        gap_sd = 0.01

    # 3. debutant priors: first-ever BRIC appearance in a headline 2k category
    first = ok.groupby(["k", "sex"])["year"].min().rename("fy")
    hl = ok[ok["cat"].notna() & (ok["src"] == "2k")].join(first, on=["k", "sex"])
    deb = hl[(hl["fy"] == hl["year"]) & (hl["year"] >= 2023)]
    if deb.empty:
        deb = hl
    deb = deb.assign(lp=np.log(deb["pace500"]))
    priors = {}
    for cat, g in deb.groupby("cat"):
        base = (float(g["lp"].mean()), float(max(g["lp"].std(ddof=1) if len(g) > 2 else 0.08, 0.02)), len(g))
        priors[(cat, False)] = priors[(cat, True)] = base
        for gb, gg in g.groupby("gb"):
            if len(gg) >= 6:
                priors[(cat, bool(gb))] = (float(gg["lp"].mean()), float(max(gg["lp"].std(ddof=1), 0.01)), len(gg))

    # 4. did-not-start rates (entries with no result), GB vs others
    ent = h[h["year"].isin(years) & (h["year"] >= 2023) & h["cat"].notna()]
    dns = ent.groupby(["gb"])["status"].apply(lambda s: float((s != "OK").mean())).to_dict()

    return {"B": B, "coef": coef, "sd_src": sd_src, "sd_lvl": sd_lvl, "gap_sd": gap_sd, "priors": priors,
            "dns": dns, "n_pairs": int(len(pr)), "n_conversion_pairs": int(len(pair)), "ok": ok}


# --------------------------------------------------------------------------- prediction
def estimate(entries: pd.DataFrame, P: dict, max_year: int) -> pd.DataFrame:
    ok = P["ok"]
    ok = ok[ok["year"] <= max_year]
    target_year = max_year + 1
    out = []
    for _, e in entries.iterrows():
        pcat = PRIOR_CAT.get(e["category"], e["category"])
        gb = bool(GB.search(str(e.get("club", ""))))
        prior = P["priors"].get((pcat, gb)) or P["priors"].get((pcat, False)) or (np.log(110), 0.1, 0)
        recent = ok[(ok["sex"] == e["sex"]) & (ok["year"] >= target_year - LOOKBACK)]
        k = norm(e["name"])
        hist = recent[recent["k"] == k]
        if hist.empty:  # fall back to first name + last surname (double-barrelled / changed names)
            hist = recent[recent["k2"] == alias(k)]
        mus, vars_, best, basis_obs = [], [], None, None
        for _, o in hist.iterrows():
            g = int(target_year - o["year"])
            shift = stage_shift(P["coef"], o["stage"], g) + P["coef"].get(f"src_{o['src']}", 0.0)
            lv = int(o["lvl"]) if pd.notna(o["lvl"]) else len(LEVEL_BINS) - 2
            base_sd = P["sd_lvl"][(o["src"] == "2k", lv)]
            sd = np.sqrt(base_sd ** 2 + (P["gap_sd"] * max(g - 1, 0)) ** 2)
            mus.append(np.log(o["eq"]) + shift)
            vars_.append(sd ** 2)
            if best is None or sd < best:
                best, basis_obs = sd, o
        if mus:
            # Results from the same athlete are not independent: weight them by precision but keep
            # the uncertainty of the single most informative result.
            w = 1 / np.array(vars_)
            mu, sd = float(np.sum(w * np.array(mus)) / w.sum()), float(np.sqrt(min(vars_)))
        else:
            mu, sd = prior[0], prior[1]
        if basis_obs is not None:
            res = basis_obs["seconds"] if basis_obs["kind"] == "distance" else basis_obs["distance"]
            res_txt = fmt_time(res) if basis_obs["kind"] == "distance" else f"{int(res)}m"
            place = f", {int(basis_obs['place'])}{'st' if basis_obs['place']==1 else 'nd' if basis_obs['place']==2 else 'rd' if basis_obs['place']==3 else 'th'}" if pd.notna(basis_obs.get("place")) else ""
            basis = f"{int(basis_obs['year'])} {basis_obs['event']}: {res_txt}{place}"
        else:
            basis = "No BRIC history: category debutant prior" + (" (GB Rowing Team)" if gb else "")
        out.append({**e.to_dict(), "gb": gb, "n_prior_results": len(hist), "basis": basis,
                    "mu": mu, "sd": sd, "p_start": 1 - P["dns"].get(gb, 0.25)})
    return pd.DataFrame(out)


def simulate(field: pd.DataFrame, with_dns: bool) -> pd.DataFrame:
    n = len(field)
    # t-distributed noise scaled so its SD equals the model SD
    z = RNG.standard_t(T_DF, size=(N_SIMS, n)) * np.sqrt((T_DF - 2) / T_DF)
    lp = field["mu"].values + z * field["sd"].values
    t = np.exp(lp) * 4
    if with_dns:
        starts = RNG.random((N_SIMS, n)) < field["p_start"].values
        t = np.where(starts, t, np.inf)
    order = np.argsort(t, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(N_SIMS)[:, None], order] = np.arange(1, n + 1)
    started = np.isfinite(t)
    win = ((ranks == 1) & started).mean(0)
    pod = ((ranks <= 3) & started).mean(0)
    exp_rank = np.where(started, ranks, np.nan)
    return pd.DataFrame({"p_win": win, "p_podium": pod,
                         "exp_place": np.nanmean(exp_rank, axis=0)}, index=field.index)


def predict(entries: pd.DataFrame, h: pd.DataFrame, max_year: int, with_dns=True, param_years=None):
    P = fit_params(h, max_year, years=param_years)
    est = estimate(entries, P, max_year)
    parts = []
    for cat, f in est.groupby("category"):
        cond = simulate(f, with_dns=False)
        f = f.assign(p_win=cond["p_win"], p_podium=cond["p_podium"], exp_place=cond["exp_place"])
        if with_dns:
            d = simulate(f, with_dns=True)
            f = f.assign(p_win_dns=d["p_win"], p_podium_dns=d["p_podium"])
        parts.append(f)
    est = pd.concat(parts)
    est["pred_time"] = np.exp(est["mu"]) * 4
    est["pred_lo"] = np.exp(est["mu"] - 1.2816 * est["sd"]) * 4  # 80% interval
    est["pred_hi"] = np.exp(est["mu"] + 1.2816 * est["sd"]) * 4
    return est, P


# --------------------------------------------------------------------------- backtest
def backtest(h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for year in (2024, 2025):
        actual = h[(h["year"] == year) & (h["status"] == "OK") & h["cat"].notna()
                   & (h["distance"] == 2000)].copy()
        actual["category"] = actual["cat"].replace({v: k for k, v in PRIOR_CAT.items()})
        actual = actual[actual["category"].isin(MAIN)]
        actual["place"] = actual.groupby("category")["seconds"].rank(method="min")
        ent = actual[["category", "name", "club", "sex", "place", "seconds"]].copy()
        pyears = None if year == 2025 else [2018, 2023, 2025]
        pred, _ = predict(ent, h, year - 1, with_dns=False, param_years=pyears)
        pred["year"] = year
        pred["strict"] = year == 2025
        rows.append(pred)
    bt = pd.concat(rows, ignore_index=True)
    bt["won"] = bt["place"] == 1
    bt["podium"] = bt["place"] <= 3
    bt["n_field"] = bt.groupby(["year", "category"])["name"].transform("size")
    bt["p_naive"] = np.minimum(3 / bt["n_field"], 1)
    races = []
    for (y, c), g in bt.groupby(["year", "category"]):
        fav = g.loc[g["p_win"].idxmax()]
        winner = g.loc[g["won"]].iloc[0]
        rho = stats.spearmanr(g["exp_place"], g["place"])[0]
        top3_pred = set(g.nlargest(3, "p_podium")["name"])
        races.append({"year": int(y), "category": c, "field": len(g), "favourite": fav["name"],
                      "fav_p_win": round(float(fav["p_win"]), 3), "favourite_won": bool(fav["won"]),
                      "winner": winner["name"], "winner_p_win": round(float(winner["p_win"]), 3),
                      "winner_pred_rank": int(g["p_win"].rank(ascending=False, method="min")[winner.name]),
                      "podium_hits": len(top3_pred & set(g.loc[g["podium"], "name"])),
                      "rank_rho": round(float(rho), 3)})
    races = pd.DataFrame(races)
    brier = float(((bt["p_podium"] - bt["podium"]) ** 2).mean())
    brier0 = float(((bt["p_naive"] - bt["podium"]) ** 2).mean())
    # calibration of podium probabilities
    bins = pd.cut(bt["p_podium"], [-0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0])
    cal = bt.groupby(bins, observed=True).agg(n=("name", "size"), pred=("p_podium", "mean"),
                                              actual=("podium", "mean")).round(3)
    summary = {
        "races": len(races), "rowers": len(bt),
        "favourite_won": int(races["favourite_won"].sum()),
        "winner_in_pred_top3": int((races["winner_pred_rank"] <= 3).sum()),
        "podium_hits": int(races["podium_hits"].sum()), "podium_slots": int(3 * len(races)),
        "mean_rank_rho": round(float(races["rank_rho"].mean()), 3),
        "brier_podium": round(brier, 4), "brier_naive": round(brier0, 4),
        "brier_skill": round(1 - brier / brier0, 3),
        "strict_2025": {"favourite_won": int(races.loc[races.year == 2025, "favourite_won"].sum()),
                        "races": int((races.year == 2025).sum()),
                        "brier": round(float(((bt.loc[bt.strict, "p_podium"] - bt.loc[bt.strict, "podium"]) ** 2).mean()), 4),
                        "brier_naive": round(float(((bt.loc[bt.strict, "p_naive"] - bt.loc[bt.strict, "podium"]) ** 2).mean()), 4)},
        "calibration": [{"bin": str(k), **v} for k, v in cal.to_dict(orient="index").items()],
        "by_race": races.to_dict(orient="records"),
    }
    bt.to_csv(PROCESSED / "backtest_predictions.csv", index=False)
    return bt, summary


def main():
    h = load_history()
    bt, summary = backtest(h)
    entries = pd.read_csv(PROCESSED / "entries_2026.csv")
    entries = entries[entries["category"].isin(MAIN)]
    pred, P = predict(entries, h, 2025)
    cols = ["category", "name", "club", "gb", "n_prior_results", "basis", "pred_time", "pred_lo",
            "pred_hi", "p_win", "p_podium", "exp_place", "p_win_dns", "p_podium_dns", "p_start"]
    pred = pred[cols].sort_values(["category", "p_win", "p_podium"], ascending=[True, False, False])
    pred.to_csv(PROCESSED / "predictions_2026.csv", index=False)
    model = {"seconds_per_doubling": round(P["B"], 2), "conversion_pairs": P["n_conversion_pairs"],
             "progression_pairs": P["n_pairs"],
             "progression_pct_per_year": {k: round((np.exp(v) - 1) * 100, 2) for k, v in P["coef"].items()},
             "sd_by_source_pct": {k: round(v * 100, 2) for k, v in P["sd_src"].items()},
             "sd_by_level_pct": {f"{'2k' if k[0] else 'converted'} | {LEVEL_BINS[k[1]]+0 if k[1] else 0}-{LEVEL_BINS[k[1]+1]}% behind winner": round(v * 100, 2) for k, v in P["sd_lvl"].items()},
             "gap_sd_pct": round(P["gap_sd"] * 100, 2),
             "dns_rate": {("GB Rowing Team" if k else "Other"): round(v, 3) for k, v in P["dns"].items()},
             "priors": {f"{c}{' (GB)' if gb else ''}": {"pace": fmt_time(np.exp(m)), "sd_pct": round(s * 100, 1), "n": n}
                        for (c, gb), (m, s, n) in P["priors"].items()}}
    out = {"model": model, "backtest": summary,
           "predictions": json.loads(pred.round(4).to_json(orient="records"))}
    (PROCESSED / "predictions_2026.json").write_text(json.dumps(out, indent=1, default=str))
    (DOCS / "predictions.json").write_text(json.dumps(out, separators=(",", ":"), default=str))
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps(o["model"], indent=1))
    b = o["backtest"]
    print({k: v for k, v in b.items() if k not in ("by_race", "calibration")})
    print(pd.DataFrame(b["by_race"]).to_string())
    print(pd.DataFrame(b["calibration"]).to_string())
    p = pd.DataFrame(o["predictions"])
    for c, g in p.groupby("category"):
        print("\n", c)
        print(g.head(6)[["name", "basis", "pred_time", "p_win", "p_podium", "p_podium_dns"]].assign(pred_time=lambda d: d.pred_time.map(fmt_time)).to_string(index=False))
