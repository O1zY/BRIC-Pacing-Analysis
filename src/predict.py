"""Forecast BRIC 2026 podiums from every prior BRIC result (2015-2025), with backtests.

Model (all in log 500m-pace space, so effects are percentages):
  1. Every prior result becomes a 2k-equivalent pace. 500m / 1000m / timed events are converted
     with a Paul's-law penalty of B seconds per doubling of distance, B fitted on rowers who raced
     a 2k and a shorter event in the same year.
  2. Progression: log(later 2k pace) - log(earlier eq. pace) is regressed on the years between
     them by age stage (junior / U23 / senior) and on the source type (500m, timed, virtual...).
  3. Uncertainty: the residual SD depends on how close the source result was to that event's
     winner (front-runners are more consistent), on the source type, and grows with every
     extra year between the result and the race being forecast.
  4. Each entrant's history results are combined by precision weighting. Entrants with no
     history get the category's debutant distribution (GB Rowing Team debutants separately).
     Model variants (recent results only / all years / all years + population prior) are
     compared on backtests; a paired bootstrap over races decides which differences are real,
     and the simplest version that isn't significantly worse than the best is used for 2026.
  5. Monte Carlo: 20,000 simulated races per category with Student-t noise -> P(win),
     P(podium), expected place; optionally each entrant fails to start at the historical rate.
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
T_DF = 5                         # Student-t noise: surprises are more common than a normal allows
LEVEL_BINS = [-1, 3, 8, 15, 1000]  # % behind that event's winner on the source result
LEVEL_LABELS = ["within 3% of the winner", "3-8% behind", "8-15% behind", "15%+ behind"]
JUNIOR = re.compile(r"year \d|sixth form|u17|u19|junior", re.I)
U23 = re.compile(r"under 23|u23", re.I)
GB = re.compile(r"gb rowing|great britain", re.I)
PRIOR_CAT = {"U19 Boys": "Sixth Form Boys", "U19 Girls": "Sixth Form Girls"}  # 2026 renamed Sixth Form
MAIN = ["Men", "Women", "U23 Men", "U23 Women", "U19 Boys", "U19 Girls"]
BACKTEST_YEARS = [2016, 2017, 2018, 2023, 2024, 2025]
VARIANTS = {
    "recent_only": {"lookback": 3, "prior": "none",
                    "label": "Last 3 years only", "desc": "Only results from the previous 3 years; older history ignored."},
    "all_years": {"lookback": None, "prior": "none",
                  "label": "All years", "desc": "Every result since 2015, with uncertainty growing for each year since."},
    "all_years_prior": {"lookback": None, "prior": "population",
                        "label": "All years + population prior", "desc": "As 'All years', but every forecast is also pulled towards the typical time in that category (and GB status)."},
    "all_years_weak_prior": {"lookback": None, "prior": "weak",
                             "label": "All years + prior only for stale form", "desc": "As 'All years', but a rower whose evidence is less certain than knowing nothing about them (old or converted results) is pulled towards the typical time in their category."},
}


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
    if row["virtual"]:
        return "virtual"
    if row["distance"] == 2000:
        return "2k"
    if row["kind"] == "time":
        return "timed"
    return "500m" if row["distance"] <= 500 else "1000m"


def rsd(x) -> float:
    """Robust SD (1.4826 x median absolute deviation): name collisions and one-off disasters
    shouldn't decide how uncertain everyone else's forecast is."""
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def sd_group(src: str) -> str:
    return "2k" if src == "2k" else "virtual" if src == "virtual" else "converted"


def ordinal(n) -> str:
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def load_history() -> pd.DataFrame:
    h = pd.read_csv(PROCESSED / "athlete_history.csv")
    h["virtual"] = h["virtual"].fillna(False).astype(bool)
    h["k"] = h["name"].map(norm)
    h["k2"] = h["k"].map(alias)
    h["gb"] = h["club"].fillna("").str.contains(GB)
    h["cat"] = h["event"].map(lambda n: (normalise_category(n) or {}).get("category"))
    h.loc[h["virtual"], "cat"] = None            # virtual races never count as championship targets
    h["stage"] = h["event"].map(stage)
    return h


def stage_shift(coef: dict, stage_: str, g: int) -> float:
    """Progression over g years: juniors at the junior rate for 2 years, then U23 for 3, then
    senior; U23s at the U23 rate for 3 years, then senior."""
    plan = {"junior": ["junior"] * 2 + ["u23"] * 3, "u23": ["u23"] * 3, "senior": []}[stage_]
    return sum(coef[f"g_{plan[i] if i < len(plan) else 'senior'}"] for i in range(g))


# --------------------------------------------------------------------------- fitting
def fit_params(h: pd.DataFrame, years) -> dict:
    years = set(years)
    ok = h[(h["status"] == "OK") & h["year"].isin(years)].dropna(subset=["pace500", "distance"])
    ok = ok[ok["distance"] > 0].copy()
    ok["src"] = ok.apply(source, axis=1)

    # 1. distance conversion (in-person results, same athlete, same year)
    inp = ok[~ok["virtual"]]
    two = inp[inp["src"] == "2k"][["k", "sex", "year", "pace500"]].rename(columns={"pace500": "p2k"})
    pair = inp[inp["src"] != "2k"].merge(two, on=["k", "sex", "year"])
    B = float(np.median((pair["p2k"] - pair["pace500"]) / np.log2(2000 / pair["distance"]))) if len(pair) >= 10 else 6.5
    ok["eq"] = ok["pace500"] + B * np.log2(2000 / ok["distance"])
    ok["gap"] = (ok["pace500"] / ok.groupby(["year", "event"])["pace500"].transform("min") - 1) * 100
    ok["lvl"] = pd.cut(ok["gap"], LEVEL_BINS, labels=False)

    # 2. progression: any earlier result -> later in-person headline 2k
    tgt = ok[(ok["src"] == "2k") & ok["cat"].notna()][["k", "sex", "year", "pace500"]]
    tgt = tgt.rename(columns={"year": "ty", "pace500": "tp"})
    pr = ok[["k", "sex", "year", "eq", "src", "stage", "lvl"]].merge(tgt, on=["k", "sex"])
    pr = pr[(pr["year"] < pr["ty"])].copy()
    pr["g"] = pr["ty"] - pr["year"]
    pr["y"] = np.log(pr["tp"]) - np.log(pr["eq"])
    # stage-aware progression features that match stage_shift (juniors taper into U23/senior)
    feats = []
    for st, g in zip(pr["stage"], pr["g"]):
        plan = {"junior": ["junior"] * 2 + ["u23"] * 3, "u23": ["u23"] * 3, "senior": []}[st]
        f = {"g_junior": 0, "g_u23": 0, "g_senior": 0}
        for i in range(int(g)):
            f[f"g_{plan[i] if i < len(plan) else 'senior'}"] += 1
        feats.append(f)
    X = pd.DataFrame(feats, index=pr.index)
    for s in ["500m", "1000m", "timed", "virtual"]:
        X[f"src_{s}"] = (pr["src"] == s).astype(float)
    X = X.loc[:, X.abs().sum() > 0]
    coef, *_ = np.linalg.lstsq(X.values, pr["y"].values, rcond=None)
    coef = {**{c: 0.0 for c in ["g_junior", "g_u23", "g_senior"]}, **dict(zip(X.columns, coef))}
    pr["res"] = pr["y"] - X.values @ np.array([coef[c] for c in X.columns])
    pr["grp"] = pr["src"].map(sd_group)

    # 3. uncertainty: variance = level/source variance (1-year gap) + extra variance per extra year
    one = pr[pr["g"] == 1]
    pooled = rsd(one["res"]) if len(one) > 10 else rsd(pr["res"])
    sd_lvl = {}
    for grp in ["2k", "converted", "virtual"]:
        sub = one[one["grp"] == grp]
        fallback = rsd(sub["res"]) if len(sub) > 8 else pooled * (1.3 if grp != "2k" else 1)
        run = 0.0
        for lv in range(len(LEVEL_BINS) - 1):
            r = sub.loc[sub["lvl"] == lv, "res"]
            v = rsd(r) if len(r) >= 8 else fallback
            run = max(run, v)                      # SD never shrinks further down the field
            sd_lvl[(grp, lv)] = run
    # extra variance per extra year between result and race: robust SD by gap, slope vs gap
    ins = pr[pr["grp"] != "virtual"]
    base = rsd(ins.loc[ins["g"] == 1, "res"]) ** 2
    pts = [(g - 1, rsd(r) ** 2 - base, len(r)) for g, r in ins.groupby("g")["res"] if g >= 2 and len(r) >= 15]
    if pts:
        gx, dv, n = map(np.array, zip(*pts))
        per_year_var = float(max(np.sum(n * gx * dv) / np.sum(n * gx ** 2), 0.0))
    else:
        per_year_var = 0.0001
    per_year_var = min(per_year_var, 0.0009)       # cap at 3% SD per extra year

    # 4. priors (in-person headline 2k results only)
    first = ok.groupby(["k", "sex"])["year"].min().rename("fy")
    hl = ok[ok["cat"].notna() & (ok["src"] == "2k") & (ok["year"] >= 2016)].join(first, on=["k", "sex"])
    hl = hl.assign(lp=np.log(hl["pace500"]))

    def summarise(df):
        """(mean, sd, n, samples) of log pace per category, split by GB status when n >= 6.
        Non-GB entrants are compared only with non-GB debutants: the GB debutants are a
        different, much faster population."""
        def pack(g):
            return (float(g["lp"].mean()), float(max(g["lp"].std(ddof=1) if len(g) > 2 else 0.08, 0.01)),
                    len(g), g["lp"].to_numpy())
        out = {}
        for cat, g in df.groupby("cat"):
            out[(cat, False)] = out[(cat, True)] = pack(g)
            for gb, gg in g.groupby("gb"):
                if len(gg) >= 6:
                    out[(cat, bool(gb))] = pack(gg)
        return out
    priors = summarise(hl[hl["fy"] == hl["year"]])     # debutants
    population = summarise(hl)                         # everyone

    # 5. did-not-start rates (only RaceCreator years list non-starters)
    ent = h[h["year"].isin(years) & (h["year"] >= 2023) & h["cat"].notna()]
    dns = ent.groupby("gb")["status"].apply(lambda s: float((s != "OK").mean())).to_dict()

    return {"B": B, "coef": coef, "sd_lvl": sd_lvl, "per_year_var": per_year_var, "priors": priors,
            "population": population, "dns": dns, "n_pairs": int(len(pr)),
            "n_conversion_pairs": int(len(pair)), "ok": ok}


# --------------------------------------------------------------------------- prediction
def result_text(o) -> str:
    res = fmt_time(o["seconds"]) if o["kind"] == "distance" else f"{int(o['distance'])}m"
    place = f", {ordinal(o['place'])}" if pd.notna(o.get("place")) else ""
    return f"{res}{place}"


def estimate(entries: pd.DataFrame, P: dict, target_year: int, variant: dict, explain=False) -> pd.DataFrame:
    ok = P["ok"][P["ok"]["year"] < target_year]
    if variant["lookback"]:
        ok = ok[ok["year"] >= target_year - variant["lookback"]]
    out = []
    for _, e in entries.iterrows():
        pcat = PRIOR_CAT.get(e["category"], e["category"])
        gb = bool(GB.search(str(e.get("club", ""))))
        deb = P["priors"].get((pcat, gb)) or P["priors"].get((pcat, False)) or (np.log(110), 0.1, 0, np.array([np.log(110)]))
        pop = P["population"].get((pcat, gb)) or P["population"].get((pcat, False)) or deb
        k = norm(e["name"])
        cand = ok[ok["sex"] == e["sex"]]
        hist = cand[cand["k"] == k]
        if hist.empty:  # first name + last surname (double-barrelled / changed names)
            hist = cand[cand["k2"] == alias(k)]
        ev = []
        for _, o in hist.iterrows():
            g = int(target_year - o["year"])
            shift = stage_shift(P["coef"], o["stage"], g) + P["coef"].get(f"src_{o['src']}", 0.0)
            lv = int(o["lvl"]) if pd.notna(o["lvl"]) else len(LEVEL_BINS) - 2
            var = P["sd_lvl"][(sd_group(o["src"]), lv)] ** 2 + P["per_year_var"] * max(g - 1, 0)
            ev.append({"o": o, "g": g, "shift": shift, "lv": lv, "mu": float(np.log(o["eq"]) + shift), "var": float(var)})
        if ev:
            best_var = min(x["var"] for x in ev)
            ev = [x for x in ev if x["var"] <= 2.25 * best_var]   # keep results nearly as informative as the best
            w = np.array([1 / x["var"] for x in ev])
            mu_h = float(np.sum(w * np.array([x["mu"] for x in ev])) / w.sum())
            var_h = float(min(x["var"] for x in ev))   # same athlete: results aren't independent
            if variant["prior"] == "population" or (variant["prior"] == "weak" and var_h > pop[1] ** 2):
                wp, wh = 1 / pop[1] ** 2, 1 / var_h
                mu, var = (wp * pop[0] + wh * mu_h) / (wp + wh), 1 / (wp + wh)
                prior_share = wp / (wp + wh)
            else:
                mu, var, prior_share = mu_h, var_h, 0.0
            best = min(ev, key=lambda x: x["var"])["o"]
            basis = f"{int(best['year'])} {best['event']}: {result_text(best)}"
        else:
            mu, var, prior_share = float(np.median(deb[3])), deb[1] ** 2, 1.0
            window = f"No BRIC result since {target_year - variant['lookback']}" if variant["lookback"] else "No BRIC history"
            basis = f"{window}: debutant estimate" + (" (GB Rowing Team)" if gb else "")
        rec = {**e.to_dict(), "gb": gb, "n_prior_results": len(hist), "basis": basis,
               "mu": float(mu), "sd": float(np.sqrt(var)), "p_start": 1 - P["dns"].get(gb, 0.25),
               "debutant": not ev, "deb_samples": deb[3] if not ev else None}
        if explain:
            evid = []
            hist_share = 1 - prior_share
            tot = sum(1 / x["var"] for x in ev)
            for x in sorted(ev, key=lambda x: x["var"])[:8]:
                o = x["o"]
                evid.append({"year": int(o["year"]), "event": o["event"], "result": result_text(o),
                             "source": o["src"], "level": LEVEL_LABELS[x["lv"]],
                             "eq2k": fmt_time(o["eq"] * 4), "adjust_pct": round((np.exp(x["shift"]) - 1) * 100, 1),
                             "projected": fmt_time(np.exp(x["mu"]) * 4), "sd_pct": round(np.sqrt(x["var"]) * 100, 1),
                             "weight": round((1 / x["var"]) / tot * hist_share * 100, 1)})
            if not ev:
                split = gb and P["priors"].get((pcat, True)) is not P["priors"].get((pcat, False))
                evid.append({"prior": f"{deb[2]} past {pcat} debutants" + (" from the GB Rowing Team" if split else (" (not GB Rowing Team)" if P["priors"].get((pcat, True)) is not P["priors"].get((pcat, False)) else "")),
                             "projected": fmt_time(np.exp(np.median(deb[3])) * 4),
                             "fastest": fmt_time(np.exp(np.min(deb[3])) * 4),
                             "range80": f"{fmt_time(np.exp(np.quantile(deb[3], .1)) * 4)}–{fmt_time(np.exp(np.quantile(deb[3], .9)) * 4)}",
                             "n": deb[2], "weight": 100.0})
            elif prior_share > 0:
                evid.append({"prior": f"Typical {pcat} finisher" + (" (GB Rowing Team)" if gb else ""),
                             "projected": fmt_time(np.exp(pop[0]) * 4), "sd_pct": round(pop[1] * 100, 1), "n": pop[2],
                             "weight": round(prior_share * 100, 1)})
            rec["evidence"] = evid
        out.append(rec)
    return pd.DataFrame(out)


def simulate(field: pd.DataFrame, with_dns: bool, rng) -> pd.DataFrame:
    n = len(field)
    z = rng.standard_t(T_DF, size=(N_SIMS, n)) * np.sqrt((T_DF - 2) / T_DF)
    lp = field["mu"].values + z * field["sd"].values
    # debutants: resample real debutant times in that category (+1% jitter) instead of a symmetric
    # curve, because debutant times are skewed: many slow first-timers, very few fast ones
    for j, (is_deb, samples) in enumerate(zip(field["debutant"], field["deb_samples"])):
        if is_deb:
            lp[:, j] = rng.choice(samples, size=N_SIMS) + rng.normal(0, 0.01, size=N_SIMS)
    t = np.exp(lp) * 4
    if with_dns:
        t = np.where(rng.random((N_SIMS, n)) < field["p_start"].values, t, np.inf)
    order = np.argsort(t, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(N_SIMS)[:, None], order] = np.arange(1, n + 1)
    started = np.isfinite(t)
    return pd.DataFrame({"p_win": ((ranks == 1) & started).mean(0), "p_podium": ((ranks <= 3) & started).mean(0),
                         "exp_place": np.nanmean(np.where(started, ranks, np.nan), axis=0)}, index=field.index)


def predict(entries, h, target_year, variant, param_years, with_dns=True, explain=False):
    rng = np.random.default_rng(target_year)
    P = fit_params(h, param_years)
    est = estimate(entries, P, target_year, variant, explain=explain)
    parts = []
    for _, f in est.groupby("category"):
        f = f.join(simulate(f, False, rng))
        if with_dns:
            d = simulate(f, True, rng)
            f = f.assign(p_win_dns=d["p_win"], p_podium_dns=d["p_podium"])
        parts.append(f)
    est = pd.concat(parts)
    est["pred_time"] = np.exp(est["mu"]) * 4
    est["pred_lo"] = np.exp(est["mu"] - 1.2816 * est["sd"]) * 4   # 80% interval
    est["pred_hi"] = np.exp(est["mu"] + 1.2816 * est["sd"]) * 4
    deb = est["debutant"]
    est.loc[deb, "pred_lo"] = est.loc[deb, "deb_samples"].map(lambda s: np.exp(np.quantile(s, 0.1)) * 4)
    est.loc[deb, "pred_hi"] = est.loc[deb, "deb_samples"].map(lambda s: np.exp(np.quantile(s, 0.9)) * 4)
    est = est.drop(columns="deb_samples")
    return est, P


# --------------------------------------------------------------------------- backtest
def actual_field(h, year):
    a = h[(h["year"] == year) & (h["status"] == "OK") & h["cat"].notna() & (h["distance"] == 2000)].copy()
    a["category"] = a["cat"].replace({v: k for k, v in PRIOR_CAT.items()})
    a = a[a["category"].isin(MAIN)].drop_duplicates(["category", "k"])
    a["place"] = a.groupby("category")["seconds"].rank(method="min")
    return a[["category", "name", "club", "sex", "place", "seconds"]]


def score(bt: pd.DataFrame) -> dict:
    bt = bt.assign(won=bt["place"] == 1, podium=bt["place"] <= 3)
    n_field = bt.groupby(["year", "category"])["name"].transform("size")
    p_naive = np.minimum(3 / n_field, 1)
    brier = float(((bt["p_podium"] - bt["podium"]) ** 2).mean())
    brier0 = float(((p_naive - bt["podium"]) ** 2).mean())
    w = bt[bt["won"]]
    logloss = float(-np.log(np.clip(w["p_win"], 1e-3, 1)).mean())
    logloss0 = float(-np.log(1 / n_field[w.index]).mean())
    fav_won = bt.loc[bt.groupby(["year", "category"])["p_win"].idxmax(), "won"]
    return {"brier": round(brier, 4), "brier_naive": round(brier0, 4), "brier_skill": round(1 - brier / brier0, 3),
            "winner_logloss": round(logloss, 3), "winner_logloss_naive": round(logloss0, 3),
            "favourite_won": int(fav_won.sum()), "races": int(len(fav_won))}


def backtest(h: pd.DataFrame):
    all_years = sorted(h["year"].unique())
    preds = {v: [] for v in VARIANTS}
    for year in BACKTEST_YEARS:
        field = actual_field(h, year)
        if field.empty:
            continue
        pyears = [y for y in all_years if y != year]   # structural params: every other year
        for name, var in VARIANTS.items():
            p, _ = predict(field, h, year, var, pyears, with_dns=False)
            preds[name].append(p.assign(year=year))
    comparison, frames = {}, {}
    for name in VARIANTS:
        bt = pd.concat(preds[name], ignore_index=True)
        frames[name] = bt
        comparison[name] = {**score(bt), "label": VARIANTS[name]["label"], "desc": VARIANTS[name]["desc"]}
    # Model selection: a paired bootstrap over races asks whether each version's Brier score is
    # really worse than the best one, or just within the noise of 36 races. Among versions the
    # data can't tell apart, the simplest (first in VARIANTS) is used: fewer moving parts, and
    # forecasts that don't jump when the data changes slightly.
    def race_sse(name):
        d = frames[name].assign(sq=(frames[name]["p_podium"] - (frames[name]["place"] <= 3)) ** 2)
        return d.groupby(["year", "category"])["sq"].agg(["sum", "size"])
    sse = {n: race_sse(n) for n in VARIANTS}
    best_brier = min(comparison, key=lambda n: comparison[n]["brier"])
    rng = np.random.default_rng(7)
    races_idx = sse[best_brier].index
    boot = rng.integers(0, len(races_idx), size=(4000, len(races_idx)))
    for name in VARIANTS:
        a_, b_ = sse[name].loc[races_idx], sse[best_brier].loc[races_idx]
        diff = (a_["sum"].to_numpy()[boot].sum(1) / a_["size"].to_numpy()[boot].sum(1)
                - b_["sum"].to_numpy()[boot].sum(1) / b_["size"].to_numpy()[boot].sum(1))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        comparison[name].update({"brier_diff_vs_best": round(float(diff.mean()), 5),
                                 "brier_diff_ci95": [round(float(lo), 5), round(float(hi), 5)],
                                 "tied_with_best": bool(lo <= 0 <= hi) or name == best_brier})
    best = next(n for n in VARIANTS if comparison[n]["tied_with_best"])   # simplest tied version
    bt = frames[best].assign(won=lambda d: d["place"] == 1, podium=lambda d: d["place"] <= 3)
    races = []
    for (y, c), g in bt.groupby(["year", "category"]):
        fav, winner = g.loc[g["p_win"].idxmax()], g.loc[g["won"]].iloc[0]
        top3 = set(g.nlargest(3, "p_podium")["name"])
        races.append({"year": int(y), "category": c, "field": len(g), "favourite": fav["name"],
                      "fav_p_win": round(float(fav["p_win"]), 3), "favourite_won": bool(fav["won"]),
                      "winner": winner["name"], "winner_p_win": round(float(winner["p_win"]), 3),
                      "winner_pred_rank": int(g["p_win"].rank(ascending=False, method="min")[winner.name]),
                      "podium_hits": len(top3 & set(g.loc[g["podium"], "name"])),
                      "rank_rho": round(float(stats.spearmanr(g["exp_place"], g["place"])[0]), 3) if len(g) > 2 else None})
    races = pd.DataFrame(races)
    cal = bt.groupby(pd.cut(bt["p_podium"], [-0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0]), observed=True).agg(
        n=("name", "size"), pred=("p_podium", "mean"), actual=("podium", "mean")).round(3)
    summary = {"chosen_variant": best, "best_brier_variant": best_brier, "variants": comparison, **comparison[best],
               "years": BACKTEST_YEARS, "rowers": len(bt),
               "winner_in_pred_top3": int((races["winner_pred_rank"] <= 3).sum()),
               "podium_hits": int(races["podium_hits"].sum()), "podium_slots": int(3 * len(races)),
               "mean_rank_rho": round(float(races["rank_rho"].dropna().mean()), 3),
               "calibration": [{"bin": str(k), **v} for k, v in cal.to_dict(orient="index").items()],
               "by_race": races.to_dict(orient="records")}
    bt.to_csv(PROCESSED / "backtest_predictions.csv", index=False)
    return summary


# --------------------------------------------------------------------------- main
def main():
    h = load_history()
    summary = backtest(h)
    variant = VARIANTS[summary["chosen_variant"]]
    entries = pd.read_csv(PROCESSED / "entries_2026.csv")
    entries = entries[entries["category"].isin(MAIN)]
    pred, P = predict(entries, h, 2026, variant, sorted(h["year"].unique()), explain=True)
    cols = ["category", "name", "club", "gb", "n_prior_results", "basis", "pred_time", "pred_lo", "pred_hi",
            "p_win", "p_podium", "exp_place", "p_win_dns", "p_podium_dns", "p_start", "evidence"]
    pred = pred[cols].sort_values(["category", "p_win", "p_podium"], ascending=[True, False, False])
    pred.drop(columns="evidence").to_csv(PROCESSED / "predictions_2026.csv", index=False)
    gb_share = {c: {"gb_entrants": int(g["gb"].sum()), "entrants": len(g),
                    "p_gb_wins": round(float(g.loc[g["gb"], "p_win"].sum()), 3),
                    "p_gb_podium_slots": round(float(g.loc[g["gb"], "p_podium"].sum()) / 3, 3)}
                for c, g in pred.groupby("category")}
    hist_years = sorted(int(y) for y in h["year"].unique())
    model = {
        "variant": summary["chosen_variant"], "variant_label": variant["label"], "lookback_years": variant["lookback"],
        "history_years": hist_years, "history_results": int((h["status"] == "OK").sum()),
        "seconds_per_doubling": round(P["B"], 2), "conversion_pairs": P["n_conversion_pairs"],
        "progression_pairs": P["n_pairs"],
        "progression_pct_per_year": {k: round((np.exp(v) - 1) * 100, 2) for k, v in P["coef"].items()},
        "sd_by_level_pct": {f"{g} | {LEVEL_LABELS[lv]}": round(np.sqrt(v2) * 100, 2) if False else round(v * 100, 2)
                            for (g, lv), v in P["sd_lvl"].items()},
        "extra_sd_pct_per_year": round(np.sqrt(P["per_year_var"]) * 100, 2),
        "dns_rate": {("GB Rowing Team" if k else "Other"): round(v, 3) for k, v in P["dns"].items()},
        "debutant_priors": {f"{c}{' (GB)' if gb else ''}": {"median": fmt_time(np.exp(np.median(x)) * 4), "fastest": fmt_time(np.exp(np.min(x)) * 4), "n": n}
                            for (c, gb), (m, s, n, x) in P["priors"].items()},
        "gb_share": gb_share,
    }
    out = {"model": model, "backtest": summary,
           "predictions": json.loads(pred.round(4).to_json(orient="records"))}
    (PROCESSED / "predictions_2026.json").write_text(json.dumps(out, indent=1, default=str))
    (DOCS / "predictions.json").write_text(json.dumps(out, separators=(",", ":"), default=str))
    return out


if __name__ == "__main__":
    o = main()
    m, b = o["model"], o["backtest"]
    print(json.dumps({k: v for k, v in m.items() if k not in ("debutant_priors",)}, indent=1))
    print(json.dumps(b["variants"], indent=1))
    print({k: b[k] for k in ("chosen_variant", "winner_in_pred_top3", "podium_hits", "podium_slots", "mean_rank_rho", "rowers")})
    print(pd.DataFrame(b["calibration"]).to_string())
    print(pd.DataFrame(b["by_race"]).to_string())
    p = pd.DataFrame(o["predictions"])
    for c, g in p.groupby("category"):
        print("\n", c)
        print(g.head(6)[["name", "basis", "pred_time", "p_win", "p_podium"]].assign(pred_time=lambda d: d.pred_time.map(fmt_time)).to_string(index=False))
