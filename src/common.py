"""Shared helpers: paths, time parsing and category normalisation."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

for _p in (RAW, PROCESSED, DOCS):
    _p.mkdir(parents=True, exist_ok=True)

USER_AGENT = "bric-pacing-analysis/1.0 (personal sports-analytics project)"


def to_seconds(t: str | None) -> float | None:
    """'1:26.8' / '01:26.8' / '5:47.9' / '00:15.3' -> seconds as float."""
    if t is None:
        return None
    t = t.strip()
    m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)", t)
    if m:
        h, mins, secs = m.groups()
        return (int(h or 0) * 3600) + int(mins) * 60 + float(secs)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)", t)
    return float(m.group(1)) if m else None


def fmt_time(sec: float | None, decimals: int = 1) -> str:
    if sec is None or sec != sec:  # NaN check
        return ""
    m, s = divmod(sec, 60)
    return f"{int(m)}:{s:0{3 + decimals}.{decimals}f}"


# --------------------------------------------------------------------------
# Category normalisation.  We keep only the "headline" 2000m categories:
# Senior / U23 / Sixth Form x Men / Women x Openweight / Lightweight.
# Masters, para / adaptive and declassified events are excluded.
# --------------------------------------------------------------------------
_EXCLUDE = re.compile(r"masters|\bpr\d|\bi?ar\d|adaptive|para|declassified|\(|year \d", re.I)


def normalise_category(raw: str) -> dict | None:
    name = raw.strip()
    if "2000m" not in name or _EXCLUDE.search(name):
        return None
    low = name.lower()

    if "sixth form" in low:
        age = "Sixth Form"
    elif "under 23" in low or "u23" in low:
        age = "U23"
    else:
        age = "Senior"

    sex = "Women" if re.search(r"women|girls", low) else "Men"
    weight = "Lightweight" if re.search(r"\blwt\b|lightweight", low) else "Openweight"

    label_age = {"Senior": "", "U23": "U23 ", "Sixth Form": "Sixth Form "}[age]
    label_w = "Lwt " if weight == "Lightweight" else ""
    if age == "Sixth Form":
        label = f"Sixth Form {'Girls' if sex == 'Women' else 'Boys'}"
    else:
        label = f"{label_age}{label_w}{sex}".strip()
    return {"category": label, "age_group": age, "sex": sex, "weight": weight}
