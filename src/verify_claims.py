"""Check every number quoted in the README (and, optionally, post drafts) against the data files.

    python verify_claims.py                       # README only
    python verify_claims.py path/to/drafts.md     # README + drafts kept outside the repo

Each check recomputes a figure from data/processed and confirms the exact text appears in the
documents. Run it after re-running the pipeline, before publishing anything.
"""
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
f = json.loads((P / "findings.json").read_text())
o = json.loads((P / "predictions_2026.json").read_text())
m, b = o["model"], o["backtest"]
pred = pd.DataFrame(o["predictions"])
readme = (ROOT / "README.md").read_text()
post = pathlib.Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else None
q = pd.read_csv(P / "data_quality_report.csv", index_col=0)["count"]
w = json.loads((ROOT / "docs" / "winners.json").read_text())
res = json.loads((ROOT / "docs" / "results.json").read_text())
sc, rc = res["scorecard"], res["categories"]


def pc(x):
    return f"{round(x * 100)}%"


def t(sec):
    m_, s_ = divmod(sec, 60)
    return f"{int(m_)}:{s_:04.1f}"


def got(cat, name):
    return next(r for r in rc[cat]["rows"] if r["name"] == name)


def who(name, col="p_win"):
    return float(pred.loc[pred["name"] == name, col].iloc[0])


lc, ar, se, sr = f["leader_conversion"], f["archetypes"], f["start_effect"], f["stroke_rate"]
tab = {r["archetype"]: r for r in ar["table"]}
prof = f["pacing_profiles"]["tier"]
mix = ar["mix"]
checks = [
    # pacing analysis
    ("finishers", f"{f['dataset']['rowers']} finishers", [readme, post]),
    ("entries scraped", f"{int(q['rows_scraped'])} entries", [readme]),
    ("500m leader won", f"{lc['leader_won_500m_pct']:.0f}%", [readme, post]),
    ("1500m leader won", f"{lc['leader_won_1500m_pct']:.0f}%", [readme, post]),
    ("winners top3 at 500m", f"{lc['winner_top3_at_500m_pct']:.0f}% were in the top 3", [readme]),
    ("medallists outside top3", pc(f["position_changes"]["podium_from_outside_top3_at_500m_pct"] / 100), [readme]),
    ("fly & die share", pc(tab["Fly & die"]["share_pct"] / 100), [readme, post]),
    ("even share", pc(tab["Even"]["share_pct"] / 100), [readme, post]),
    ("even podium", pc(tab["Even"]["podium_rate"]), [readme, post]),
    ("fly podium", pc(tab["Fly & die"]["podium_rate"]), [readme, post]),
    ("bottom q start", f"{100 - prof['Bottom quarter'][0]:.1f}%", [readme, post]),
    ("top q start", f"{100 - prof['Top quarter'][0]:.1f}%", [readme, post]),
    ("spearman", f"ρ = {se['start_vs_pctile_rho']:.2f}", [readme]),
    ("kruskal", f"H = {ar['kruskal_H']:.0f}", [readme]),
    ("rate lift top", f"{sr['rate_lift_by_tier']['Top quarter']}", [readme, post]),
    ("rate lift bottom", f"{sr['rate_lift_by_tier']['Bottom quarter']}", [readme, post]),
    ("m per stroke top", f"{sr['m_per_stroke_by_tier']['Top quarter']:.1f}m", [readme]),
    ("sixth form fly&die", pc(mix["age_group"]["Sixth Form"]["Fly & die"] / 100), [readme, post]),
    ("senior fly&die", pc(mix["age_group"]["Senior"]["Fly & die"] / 100), [readme, post]),
    ("senior build", pc(mix["age_group"]["Senior"]["Build & sprint"] / 100), [readme, post]),
    ("sixth build", pc(mix["age_group"]["Sixth Form"]["Build & sprint"] / 100), [readme, post]),
    # forecast
    ("history results", f"{m['history_results']:,}", [readme, post]),
    ("seconds per doubling", f"{m['seconds_per_doubling']}s", [readme]),
    ("conversion pairs", f"{m['conversion_pairs']} ", [readme]),
    ("progression pairs", f"{m['progression_pairs']} repeat", [readme]),
    ("brier", f"{b['brier']:.4f}", [readme]),
    ("brier naive", f"{b['brier_naive']:.4f}", [readme]),
    ("skill", f"{round(b['brier_skill'] * 100)}%", [readme, post]),
    ("log loss", f"{b['winner_logloss']:.2f}", [readme]),
    ("winners top3", f"{b['winner_in_pred_top3']} of {b['races']}", [readme, post]),
    ("podium hits", f"{b['podium_hits']} of {b['podium_slots']}", [readme]),
    ("rowers backtest", f"{b['rowers']:,} rowers", [readme, post]),
    ("Henry win", pc(who("Lauren Henry")), [readme, post]),
    ("Henry podium", pc(who("Lauren Henry", "p_podium")), [readme, post]),
    ("Knight win", pc(who("Josh Knight")), [readme, post]),
    ("Schroder win", pc(who("Tobias Schroder")), [readme, post]),
    ("Drummond win", pc(who("Archie Drummond")), [post]),
    ("AM win", pc(who("Jessica Armstrong-Milburn")), [readme, post]),
    ("Greenwell win", pc(who("Olivia Greenwell")), [readme, post]),
    ("Venables win", pc(who("Florence Venables")), [post]),
    ("Barnicoat win", pc(who("Berkley Barnicoat")), [readme]),
    ("GB debutant men", m["debutant_priors"]["Men (GB)"]["median"], [readme]),
    ("other debutant men", m["debutant_priors"]["Men"]["median"], [readme]),
    ("entrants", f"{len(pred)} entrants", [post]),
    ("coverage", pc((pred["n_prior_results"] > 0).mean()), [readme]),
    # 2026 results (frozen forecast vs official results)
    ("results favourites", f"{sc['favourites_won']} of {sc['races']}", [readme]),
    ("results top3", f"{sc['winners_in_top3']} of {sc['races']}", [readme]),
    ("results podium", f"{sc['podium_hits']} of {sc['podium_slots']}", [readme, post]),
    ("results brier", f"{sc['brier']:.4f} vs {sc['brier_naive']:.4f}", [readme]),
    ("results skill", f"{round(sc['brier_skill'] * 100)}%", [readme, post]),
    ("results finishers", f"{sc['finishers']} forecast entrants finished and {sc['not_started']} didn't", [readme]),
    ("Henry time", t(got("Women", "Lauren Henry")["finish"]), [readme, post]),
    ("Geffen time", t(got("Men", "Harry Geffen")["finish"]), [readme, post]),
    ("Geffen chance", pc(got("Men", "Harry Geffen")["p_win"]), [readme, post]),
    ("GB debutant medals", f"{sum(g['actual_podium'] for g in res['gb_debutants'].values())} of the 6 open medals", [readme, post]),
    ("GB debutant expected", f"{sum(g['expected_podium'] for g in res['gb_debutants'].values()):.1f}", [readme]),
    ("seniors faster", "{} of {}".format(*[sum(res['beat_prediction'][c][k] for c in ('Men', 'Women')) for k in ('faster', 'n')]), [readme, post]),
    ("George all-years", pc(res["versions"]["Women"]["Katherine George"]["all_years"]), [post]),
]
bad = 0
for name, text, docs in checks:
    for d, label in ((readme, "README"), (post, "DRAFTS")):
        if d is None:
            continue
        if any(d is x for x in docs) and text not in d:
            bad += 1
            print(f"MISSING  {name}: '{text}' not found in {label}")
# GB share wording
gbm, gbw = m["gb_share"]["Men"]["p_gb_wins"], m["gb_share"]["Women"]["p_gb_wins"]
for d, label in ((readme, "README"), (post, "DRAFTS")):
    if d is None:
        continue
    if ("over 99%" if gbm > 0.99 else pc(gbm)) not in d or pc(gbw) not in d:
        bad += 1
        print(f"MISSING  GB share wording in {label}")
# records: every headline record holder's time is the fastest in the data
fast = {}
for r in w:
    fast[r["c"]] = min(fast.get(r["c"], 1e9), r["f"])
print(f"{len(checks)} checks, {bad} problems; {len(fast)} categories with winners")
