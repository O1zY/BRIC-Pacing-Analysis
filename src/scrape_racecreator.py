"""Scrape BRIC 2023-2025 2000m results (with 500m splits + stroke rates) from RaceCreator.

The results page lists every category as a collapsed section; each section's table is
loaded on demand from `?handler=EventCat&recordId=<id>&eventId=<uuid>`. We replicate that
request, cache the raw HTML under data/raw/racecreator/<year>/ and parse the rows.
"""
from __future__ import annotations

import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

from common import RAW, USER_AGENT, normalise_category, to_seconds

YEARS = {2023: "BRIC23", 2024: "BRIC24", 2025: "BRIC25"}
BASE = "https://racecreator.online/{slug}/Results"

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT


def fetch(url: str, cache_path, params=None, headers=None) -> str:
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    r = session.get(url, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(r.text, encoding="utf-8")
    time.sleep(0.5)  # be polite
    return r.text


def list_categories(html: str):
    event_id = re.search(r"data-event-id=\"?([0-9a-f-]{36})", html).group(1)
    soup = BeautifulSoup(html, "lxml")
    cats = []
    for btn in soup.select("button.rc-catbtn[data-handler=EventCat]"):
        name = btn.select_one(".rc-name").get_text(strip=True)
        cats.append((btn["data-record-id"], name, int(btn.get("data-count", 0))))
    return event_id, cats


def parse_category(html: str):
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    if table is None:
        return []
    heads = [th.get_text(strip=True) for th in table.select("thead th")]
    split_cols = [h for h in heads if re.fullmatch(r"\d+m", h)]
    rows = []
    for body in table.find_all("tbody"):
        tr = body.find("tr", class_="rc-row")
        if tr is None:
            continue
        tds = tr.find_all("td")
        place_txt = tds[0].get_text(strip=True)
        rec = {
            "place": int(place_txt) if place_txt.isdigit() else None,
            "status": "OK" if place_txt.isdigit() else (place_txt or "NA"),
            "name": body.get("data-name") or tr.select_one(".rc-cname").get_text(strip=True),
            "club": body.get("data-team") or "",
        }
        for i, cell in enumerate(tr.select("td.rc-sc"), start=1):
            b, sup, meta = cell.find("b"), cell.find("sup"), cell.select_one(".rc-meta")
            rec[f"split{i}"] = to_seconds(b.get_text(strip=True)) if b else None
            rec[f"rate{i}"] = int(sup.get_text(strip=True)) if sup and sup.get_text(strip=True).isdigit() else None
            rec[f"cum{i}"] = to_seconds(meta.get_text(strip=True)) if meta else None
        res = tr.select_one("td.rc-result")
        if res:
            first = res.get_text(" ", strip=True).split(" ")[0]
            rec["finish"] = to_seconds(first)
        rec["n_splits"] = len(split_cols)
        rows.append(rec)
    return rows


def scrape() -> pd.DataFrame:
    out = []
    for year, slug in YEARS.items():
        url = BASE.format(slug=slug)
        index_html = fetch(url, RAW / "racecreator" / str(year) / "index.html")
        event_id, cats = list_categories(index_html)
        for rec_id, name, count in cats:
            meta = normalise_category(name)
            if meta is None or count == 0:
                continue
            html = fetch(
                url,
                RAW / "racecreator" / str(year) / f"cat_{rec_id}.html",
                params={"handler": "EventCat", "recordId": rec_id, "eventId": event_id},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            rows = parse_category(html)
            for r in rows:
                r.update(meta, year=year, category_raw=name, source="RaceCreator")
            out.extend(rows)
            print(f"{year} {name:<28} {len(rows):>3} rows")
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = scrape()
    print(df.shape)
