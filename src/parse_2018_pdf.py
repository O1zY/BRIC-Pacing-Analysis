"""Parse the BRIC 2018 results PDF published by British Rowing.

Rows look like:
  Place  Name  Club  500 (rate)  1000 (rate)  1500 (rate)  2000 (rate)  Finish
where each split column is the *interval* time for that 500m and the bracket is the
average stroke rate for it. Name / club boundaries are taken from the x-position of the
"Club" header on each page, which is more reliable than whitespace.
"""
from __future__ import annotations

import re

import pandas as pd
import pdfplumber
import requests

from common import RAW, USER_AGENT, normalise_category, to_seconds

URL = "https://www.britishrowing.org/wp-content/uploads/2026/10/British-Rowing-Indoor-Championships-Results-2018.pdf"
PDF_PATH = RAW / "britishrowing" / "BRIC-2018-results.pdf"
TIME = re.compile(r"^\d{2}:\d{2}\.\d$")
RATE = re.compile(r"^\((\d+)\)$")


def download():
    if not PDF_PATH.exists():
        PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
        PDF_PATH.write_bytes(r.content)


def _lines(words, tol=3):
    """Group words into lines by their 'top' coordinate."""
    lines = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines and abs(lines[-1][0] - w["top"]) <= tol:
            lines[-1][1].append(w)
        else:
            lines.append([w["top"], [w]])
    return [sorted(ws, key=lambda w: w["x0"]) for _, ws in lines]


def parse() -> pd.DataFrame:
    download()
    out, category, club_x, split_x = [], None, None, None
    with pdfplumber.open(PDF_PATH) as pdf:
        for page in pdf.pages:
            for line in _lines(page.extract_words()):
                texts = [w["text"] for w in line]
                joined = " ".join(texts)
                if joined.startswith("British Rowing Indoor Championships"):
                    continue
                if texts[0] == "Place" and "Club" in texts:
                    club_x = next(w["x0"] for w in line if w["text"] == "Club")
                    split_x = next((w["x0"] for w in line if w["text"] == "500"), None)
                    continue
                times = [w for w in line if TIME.match(w["text"])]
                if not times:
                    # category heading, e.g. "Open Men 2000m"
                    if re.search(r"\b\d+m\b|\bmins?\b|relay", joined, re.I) and len(texts) <= 8:
                        category = joined
                    continue
                if category is None or "2000m" not in category or len(times) != 5:
                    continue
                meta = normalise_category(category)
                if meta is None:
                    continue
                left = [w for w in line if w["x0"] < (split_x or times[0]["x0"]) - 2]
                place_tok = left[0]["text"]
                name = " ".join(w["text"] for w in left[1:] if w["x0"] < club_x - 2)
                club = " ".join(w["text"] for w in left[1:] if w["x0"] >= club_x - 2)
                rates = [int(RATE.match(w["text"]).group(1)) for w in line if RATE.match(w["text"])]
                splits = [to_seconds(w["text"]) for w in times[:4]]
                rec = {
                    "year": 2018, "category_raw": category, "source": "British Rowing PDF",
                    "place_raw": place_tok, "name": name, "club": club,
                    "finish": to_seconds(times[4]["text"]), "n_splits": 4,
                    **meta,
                }
                cum = 0.0
                for i, s in enumerate(splits, start=1):
                    cum += s
                    rec[f"split{i}"], rec[f"cum{i}"] = s, round(cum, 1)
                    rec[f"rate{i}"] = rates[i - 1] if len(rates) >= i else None
                out.append(rec)
    df = pd.DataFrame(out)
    # "-" in the place column = dead heat with the row above -> inherit that place
    places, last, last_cat = [], None, None
    for p, cat in zip(df["place_raw"], df["category_raw"]):
        if cat != last_cat:
            last, last_cat = None, cat
        if p.isdigit():
            last = int(p)
        places.append(last)
    df["place"] = places
    df["status"] = "OK"
    return df.drop(columns="place_raw")


if __name__ == "__main__":
    d = parse()
    print(d.groupby("category").size())
    print(d.head())
