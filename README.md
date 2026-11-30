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

`docs/predictions.html` forecasts the BRIC 2026 British championship 2000m entries (Open men, Women, U23 men and women, U19 boys and girls). It gives each entrant a predicted time, a win chance and a podium chance.

**How it works** (`src/predict.py`):
1. **Every prior result becomes a 2k-equivalent pace.** 500m sprints and junior timed pieces are converted at +6.75s per 500m for each doubling of distance. That rate was fitted on 183 rowers who raced both distances in the same year.
2. **Progression is fitted from 148 repeat appearances.** Juniors get about 1.3% faster per year, U23s 0.5%, and seniors slow by 0.3%. Junior gains taper into U23, then senior, rates.
3. **Uncertainty depends on level.** Rowers within 3% of a winner repeat their 2k to within about 1.4%; back-markers vary by about 3.6%. Converted results and older results carry more uncertainty. Only results from the last 3 years are used.
4. **Debutants use a prior.** Entrants with no BRIC results since 2023 get the distribution of past debutants in their category, with a separate, much faster prior for GB Rowing Team debutants.
5. **Each race is simulated 20,000 times.** The simulation uses Student-t noise (df = 5) to allow for surprises. A toggle also includes the historical non-start rate: 32% for GB Rowing Team entrants, 23% for others.

**Backtest** (12 races, 289 rowers; 2025 strictly out-of-time):

| Measure | Result |
|---|---|
| Podium Brier score | 0.090, vs 0.105 for equal chances (+14% skill) |
| Calibration | Predicted under 5%: 2% happened. 5–20%: predicted 11%, actual 11%. 20–40%: predicted 28%, actual 29% |
| Favourites | Won 3 of 12; winner was in the model's top 3 in 5 of 12 |
| Podium places | 15 of 36 named correctly |

The model is honest about what it can't see. Only 31% of 2026 entrants have a BRIC result since 2023, U23 men is almost all debutants, and form from other events isn't in the data.

## Data

| Year | Source | Notes |
|---|---|---|
| 2018 | British Rowing results PDF | Interval splits + stroke rate per 500m |
| 2019, 2022 | n/a | No published splits (2019 has a medallists list only) |
| 2020, 2021 | Time-Team | **Excluded**: virtual events rowed at home |
| 2023–2025 | RaceCreator results service | Splits, rates and cumulative times per 500m |

Headline categories only: Open/Women, Lightweight, U23 (incl. lightweight) and Sixth Form 2000m. Masters, para/adaptive and declassified events are excluded.

Cleaning (`data/processed/data_quality_report.csv`): 959 entries scraped, 142 non-starters/DNFs removed, 1 row removed because its splits did not sum to its finish time (±0.5s). Every category winner cross-checks against British Rowing's published championship records.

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
  scrape_history.py      every individual BRIC event 2023-2025 (+2018 2k) -> athlete_history.csv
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
python export_web.py
python scrape_history.py
python scrape_entries_2026.py
python predict.py
```

To publish the dashboard with GitHub Pages: open the repo's **Settings**, go to **Pages**, choose **Deploy from a branch**, then select `main` and `/docs`.

Raw pages are cached in `data/raw/`, so re-runs don't hit the results sites again.

---

Data © British Rowing and RaceCreator, used for non-commercial analysis. Analysis by Ollie Hanks.
