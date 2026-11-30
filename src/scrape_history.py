"""Build an athlete performance history from every individual BRIC event 2023-2025 (+ 2018 2k).

Used by the prediction model: a 2026 entrant's ability is estimated from whatever they have
raced before, including 500m sprints and the junior timed events (2-6 minutes), not just 2k.
Relays, "The Chase", short super sprints (<500m / 1 min), Masters and adaptive events are skipped.
Rows include non-starters (status N/A) so we can also estimate did-not-start rates.
"""
from __future__ import annotations

import re

import pandas as pd
from bs4 import BeautifulSoup

from common import PROCESSED, RAW, to_seconds
from scrape_racecreator import BASE, YEARS, fetch, list_categories

SKIP = re.compile(r"relay|chase|challenge|masters|\bpr\d|\bi?ar\d|adaptive|\b100m|\b250m|\b1min", re.I)


def event_shape(name: str):
    """Return ('distance', metres) or ('time', seconds) from a category name."""
    m = re.search(r"(\d+)\s*mins?\b", name, re.I)
    if m:
        return "time", int(m.group(1)) * 60
    m = re.search(r"(\d+)m\b", name)
    if m:
        return "distance", int(m.group(1))
    return None, None


def sex_of(name: str) -> str:
    return "Women" if re.search(r"women|girls|female", name, re.I) else "Men"


def parse_any(html: str):
    soup = BeautifulSoup(html, "lxml")
    out = []
    for body in soup.select("table tbody"):
        tr = body.find("tr", class_="rc-row")
        if tr is None:
            continue
        place = tr.find("td").get_text(strip=True)
        res = tr.select_one("td.rc-result")
        txt = res.get_text(" ", strip=True) if res else ""
        pace = re.search(r"(\d+:\d{2}\.\d)/500m", txt)
        first = txt.split(" ")[0] if txt else ""
        out.append({
            "name": body.get("data-name", "").strip(), "club": body.get("data-team", "").strip(),
            "status": "OK" if place.isdigit() else (place or "NA"),
            "place": int(place) if place.isdigit() else None,
            "result_raw": first,
            "pace500": to_seconds(pace.group(1)) if pace else None,
        })
    return out


def scrape() -> pd.DataFrame:
    rows = []
    for year, slug in YEARS.items():
        url = BASE.format(slug=slug)
        index = fetch(url, RAW / "racecreator" / str(year) / "index.html")
        event_id, cats = list_categories(index)
        for rid, name, count in cats:
            kind, size = event_shape(name)
            if SKIP.search(name) or kind is None or count == 0:
                continue
            if kind == "distance" and size < 500:
                continue
            html = fetch(url, RAW / "racecreator" / str(year) / f"cat_{rid}.html",
                         params={"handler": "EventCat", "recordId": rid, "eventId": event_id},
                         headers={"X-Requested-With": "XMLHttpRequest"})
            for r in parse_any(html):
                r.update(year=year, event=name, kind=kind, size=size, sex=sex_of(name),
                         field_size=count)
                if kind == "distance":
                    r["distance"], r["seconds"] = size, to_seconds(r["result_raw"])
                else:
                    m = re.match(r"(\d+)m", r["result_raw"] or "")
                    r["distance"], r["seconds"] = (int(m.group(1)) if m else None), size
                rows.append(r)
    df = pd.DataFrame(rows)
    # 2018 2k results (from the PDF parser) for older history
    old = pd.read_csv(PROCESSED / "bric_2000m_splits.csv").query("year == 2018")
    old = old.assign(event=old["category_raw"], kind="distance", size=2000, distance=2000,
                     seconds=old["finish"], pace500=old["finish"] / 4, status="OK",
                     result_raw="", field_size=old["field_size"])
    df["source"] = "RaceCreator"
    old["source"] = "British Rowing PDF"
    df = pd.concat([df, old[df.columns.intersection(old.columns)]], ignore_index=True)
    # Older and virtual years (finish times only): 2015-2017 + 2019 medallists, 2020-2021 virtual
    import parse_legacy
    import scrape_virtual
    legacy, virtual = parse_legacy.parse(), scrape_virtual.scrape()
    cols = ["year", "event", "name", "club", "status", "place", "kind", "size", "distance",
            "seconds", "pace500", "sex", "field_size", "source"]
    df = pd.concat([df, legacy[cols], virtual[cols]], ignore_index=True)
    df["virtual"] = df["source"].str.contains("virtual")
    df.to_csv(PROCESSED / "athlete_history.csv", index=False)
    return df


if __name__ == "__main__":
    d = scrape()
    print(d.groupby(["year", "kind"]).size())
    print(d.status.value_counts())
