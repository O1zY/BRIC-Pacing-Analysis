# BRIC 2k Pacing Analysis

How do people pace a 2000m ergo race, and does it decide who wins?

This project scrapes every 500m split, stroke rate and finishing place from the **British Rowing Indoor Championships (BRIC)** 2000m events and analyses pacing across 816 finishers from the in-person championships of 2018, 2023, 2024 and 2025.

**Interactive dashboard:** `docs/index.html` (filter by year, age group, sex and weight). **2026 forecast:** `docs/predictions.html`. Serve it with `python -m http.server --directory docs` and open http://localhost:8000, or publish `docs/` with GitHub Pages.

![Pacing profile](assets/images/02-pacing-profile.png)

## Key findings

| Question | Answer |
|---|---|
| Does the 500m leader win? | 66% of the time (21 of 32 races). The 1000m leader wins 75%, the 1500m leader 88%. |
| Where did winners sit at 500m? | 97% were in the top 3; 66% were leading. |
| Can you medal from behind? | 25% of medallists were outside the top 3 at 500m; only 9% were outside it at 1500m. |
| How does the field pace? | 50% "fly & die" (fast start, no sprint). Only 9% pace evenly. |
| Which pacing wins medals? | Even pacers: 34% podium rate, average finish in the top 28% of the field. Fly & die: 7% podium rate, average finish 56% of the way down. |
| How hard do people start? | Bottom-quarter finishers row the first 500m 4.5% faster than their own average; the top quarter 1.2%. Start-aggression vs finish percentile: Spearman ρ = 0.45 (p < 0.001). |
| Where do places change hands? | 500–1000m: 71% of rowers change position, the most of any segment. |
| Stroke rate? | Top-quarter finishers rate higher throughout and lift by 2.3 spm in the last 500m (bottom quarter: 0.9), while covering more distance per stroke (9.8m vs 8.7m mid-race). |
| Age and weight? | Fly & die: 57% of sixth form and U23 rowers vs 44% of seniors. Build & sprint: 18% of seniors vs 5% of sixth form. |

## 2026 podium forecast

`docs/predictions.html` forecasts the BRIC 2026 British championship 2000m entries: Open men, Women, U23 men and women, and U19 boys and girls. Each entrant gets a predicted time with an 80% range, a win chance, a podium chance, and a "why" panel that lists every past result used and how much it counted.

**Headline (if everyone starts):**

| Category | Favourite | Win | Podium |
|---|---|---|---|
| Women | Lauren Henry | 60% | 90% |
| Open men | Josh Knight | 27% | 57% |
| U23 women | Jessica Armstrong-Milburn | 88% | >99% |
| U19 girls | Olivia Greenwell | 40% | 93% |
| U19 boys | Berkley Barnicoat | 26% | 62% |

A GB Rowing Team athlete wins 91% of simulated open men's races and 98% of women's. U23 men is almost all debutants, so the page says plainly that it's too close to call.

**How it works** (`src/predict.py`). The model uses 8,079 results from 10 championships (2015–2021 and 2023–2025):
1. **Every result becomes a 2k-equivalent pace.** 500m sprints, junior timed pieces and virtual races are converted at +6.49s per 500m per doubling of distance. That rate is fitted on 573 rowers who raced both distances in the same year.
2. **Projection to 2026.** Fitted on 675 repeat appearances: juniors get 1.7% faster a year, U23s 1.1%, and seniors slow by 0.4%. Junior gains taper into U23, then senior, rates.
3. **Trust depends on the evidence.** These are robust (MAD-based) residual SDs:
   - **In-person 2k:** a result within 3% of the winner predicts next year to ±1.1%; back-markers to ±2.1%.
   - **Converted results:** about ±2.8%.
   - **Virtual results:** ±3.1%.
   - **Older results:** each extra year adds ±1.1%.

   Only results nearly as informative as a rower's best count. When someone's form is older or less certain than knowing nothing about them, it's pulled towards the typical finisher in their category (and GB status).
4. **Debutants** are simulated by resampling real debutant times from that category. GB Rowing Team debutants are kept separate: men median 5:58.0 vs 6:50.2 for other debutants; women 6:53.6 vs 7:41.6.
5. **20,000 simulated races** per category, with Student-t noise (df = 5) so upsets happen. The 2026 entry list is treated as the start list.

**What kind of model is it?** A probabilistic forecasting model: a statistical machine-learning pipeline in which every parameter is learned from past results and validated out-of-sample.

| Stage | Technique |
|---|---|
| Feature engineering | Paul's-law distance normalisation on log pace (fitted on 573 paired rowers) |
| Progression | Multiple linear regression (OLS) on log pace: age-stage year effects + source-type fixed effects (675 repeat appearances) |
| Uncertainty | Heteroscedastic error model with robust MAD variance estimation (by performance level, source type and years elapsed) |
| Evidence pooling | Inverse-variance (precision) weighting |
| Thin evidence | Empirical-Bayes normal–normal shrinkage towards the category × GB-status population |
| Cold start | Non-parametric bootstrap from historical debutant times |
| Outcome | Monte Carlo simulation (20,000 races per category, Student-t noise) |
| Selection | Time-aware backtesting of 4 model versions (Brier score, log loss, calibration) |

Why not gradient boosting or a neural network? The target is a finishing order within a field rather than a single number. Only a few hundred rowers have repeat results, and the output has to be a calibrated probability with a reason behind it. A regression with an explicit error model plus simulation delivers that; a black-box model would overfit and couldn't say how confident it is.

**Model selection and backtest.** Four versions were tested on 36 past races (2016, 2017, 2018, 2023, 2024 and 2025; 1,197 rowers). In each test, rowers' own histories are strictly earlier than the race; general parameters are learned from every other year.

| Version | Podium Brier | Skill vs equal chances | Winner log loss | Favourite won |
|---|---|---|---|---|
| Last 3 years only | 0.0649 | +17% | 2.35 | 14/36 |
| All years | 0.0640 | +18% | 2.35 | 15/36 |
| All years + population prior | 0.0641 | +18% | 2.43 | 12/36 |
| **All years + prior only for stale form** (used) | **0.0638** | **+18%** | 2.37 | 14/36 |
| Equal chances | 0.0781 | 0% | 3.27 | – |

The versions are close; the chosen one is best on Brier score, while "last 3 years" edges it on winner log loss.

How the chosen version performs:
- **Winners:** in the model's top 3 in 18 of 36 races.
- **Podium places:** 43 of 108 named correctly.
- **Calibration:** good below 40% (predicted 1% vs actual 1%, 11% vs 12%, 26% vs 28%). Slightly overconfident between 40% and 80%, though that rests on only 33 rowers.

**Limits:**
- Only 36% of 2026 entrants have BRIC history.
- There are no seed times.
- Rowers are matched by name, so two different rowers with the same name could be merged.

## Data

| Year | Source | Used for |
|---|---|---|
| 2015, 2016, 2017 | British Rowing results PDFs | Winning times + forecast history (finish times only) |
| 2018 | British Rowing results PDF | Pacing analysis (splits + stroke rates), winning times, forecast |
| 2019 | British Rowing medallists PDF | Winning times + forecast history. The full results site (indoorchampsresults.com) is offline and wasn't archived. |
| 2020, 2021 | Time-Team | Forecast history only, flagged virtual (rowed at home) |
| 2022 | – | No results published |
| 2023–2025 | RaceCreator results service | Pacing analysis, winning times, forecast |
| 2026 | RaceCreator entry lists | Forecast entrants |

Headline categories only: Open/Women, Lightweight, U23 (incl. lightweight) and Sixth Form/U19 2000m. Masters, para/adaptive and declassified events are excluded from the analysis. The forecast history also uses 500m and junior timed events.

Cleaning (`data/processed/data_quality_report.csv`): for the pacing data, 959 entries were scraped, 142 non-starters/DNFs removed, and 1 row removed because its splits didn't sum to its finish time (±0.5s). Every category winner 2015–2025 cross-checks against British Rowing's published championship records.

## Method

- **Pacing profile:** each 500m split as a % of the rower's own average 500m pace.
- **Positions:** rank by cumulative time at 500/1000/1500m within the year and category.
- **Finish percentile:** 0 = winner, 1 = last, so categories of different sizes are comparable.
- **Archetypes:** compare the first and last 500m with the middle-1000m average, using a 1% threshold (about 1s per 500m).
  - **Classic U:** fast start and sprint finish.
  - **Fly & die:** fast start, no sprint.
  - **Build & sprint:** no fast start, then a sprint finish.
  - **Even:** neither.
- **Outcome stats** (win, podium, archetype outcomes) use only races of 5+ finishers, so tiny lightweight fields don't inflate podium rates.
- Rank relationships use Spearman's ρ; archetype differences in finish percentile use Kruskal–Wallis (H = 81, p < 0.001).

### Caveats

- **Correlation, not causation.** Weaker rowers may start hard because they're chasing faster people.
- **Heats.** Large categories are rowed across several races on the day, so a "500m leader" is the fastest at 500m across the whole category, not necessarily the person on the next erg.
- **Small samples.** Lightweight and U23 lightweight fields are small.

## Project structure

```
src/
  common.py              paths, time parsing, category normalisation
  scrape_racecreator.py  2023–2025 scraper (cached raw HTML in data/raw/)
  parse_2018_pdf.py      2018 PDF parser (column positions via pdfplumber)
  build_dataset.py       merge + validation -> data/processed/bric_2000m_splits.csv
  analysis.py            metrics + findings -> rower_metrics.csv, findings.json
  export_web.py          compact JSON for the dashboard -> docs/rowers.json
  scrape_history.py      every individual BRIC event 2015-2025 -> athlete_history.csv
  parse_legacy.py        2015-2017 results PDFs + 2019 medallists
  scrape_virtual.py      2020-2021 virtual championships (Time-Team)
  scrape_entries_2026.py BRIC 2026 entry lists -> entries_2026.csv
  predict.py             forecast model, backtest and simulation -> docs/predictions.json
  capture_images.js      PNG exports of dashboard sections (Playwright)
docs/                    interactive dashboard (static, GitHub Pages ready)
data/processed/          clean dataset, per-rower metrics, winners, findings
assets/images/         chart images for sharing
```

## Reproduce

```bash
pip install -r requirements.txt
cd src
python build_dataset.py
python analysis.py
python scrape_history.py        # also runs parse_legacy.py and scrape_virtual.py
python scrape_entries_2026.py
python predict.py
python export_web.py
```

To publish the dashboard with GitHub Pages: open the repo's **Settings**, go to **Pages**, choose **Deploy from a branch**, then select `main` and `/docs`.

Raw pages are cached in `data/raw/`, so re-runs don't hit the results sites again.

---

Data © British Rowing and RaceCreator, used for non-commercial analysis. Analysis by Ollie Hanks.
