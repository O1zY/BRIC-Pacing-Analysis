"""BRIC 2020 and 2021 (virtual: rowed at home, results submitted online) from Time-Team.

Used only as forecast history, flagged `virtual` so the model can learn how far to trust it
(home ergs, no umpires, damper and drag settings unchecked). Not used in the pacing analysis.
"""
from __future__ import annotations

import re

import pandas as pd
from bs4 import BeautifulSoup

from common import PROCESSED, RAW, to_seconds
from scrape_racecreator import fetch

BASE = "https://regatta.time-team.nl/bric/{year}/results/"
CODES = {"M": "Open Men", "W": "Open Women", "LM": "Open LWT Men", "LW": "Open LWT Women",
         "M U23": "Under 23 Men", "W U23": "Under 23 Women", "LM U23": "Under 23 LWT Men",
         "LW U23": "Under 23 LWT Women", "SF B": "Sixth Form Boys", "SF G": "Sixth Form Girls"}
YEAR_GROUP = re.compile(r"^Yr\s*(\d+)\s+([BG])$")


def event_name(code: str) -> str | None:
    code = re.sub(r"\s+", " ", code).strip()
    if code in CODES:
        return CODES[code]
    m = YEAR_GROUP.match(code)
    if m:
        return f"Year {m.group(1)} {'Boys' if m.group(2) == 'B' else 'Girls'}"
    return None


def parse_event(html: str):
    soup = BeautifulSoup(html, "lxml")
    head = soup.find(["h1", "h2"]).get_text(" ", strip=True)
    m = re.search(r"\((\d+)\s*(m|mins?)\)", head)
    if not m:
        return None, []
    kind, size = ("time", int(m.group(1)) * 60) if m.group(2).startswith("min") else ("distance", int(m.group(1)))
    rows, trs = [], soup.find("table").find_all("tr")[1:]
    for a, b in zip(trs[0::2], trs[1::2]):
        ca = [c.get_text(" ", strip=True) for c in a.find_all("td")]
        cb = [c.get_text(" ", strip=True) for c in b.find_all("td")]
        if not ca or not re.match(r"^\d+\.$", ca[0]):
            continue
        vals = [v for v in ca[4:] if re.match(r"^(\d{1,2}:\d{2}\.\d|\d+m)$", v)]
        if not vals:
            continue
        fin = vals[-1]
        rows.append({"place": int(ca[0].rstrip(".")), "nation": ca[1], "name": ca[2],
                     "club": cb[2] if len(cb) > 2 else "", "result_raw": fin, "kind": kind, "size": size,
                     "distance": int(fin[:-1]) if fin.endswith("m") else size,
                     "seconds": size if kind == "time" else to_seconds(fin)})
    return (kind, size), rows


def scrape() -> pd.DataFrame:
    out = []
    for year in (2020, 2021):
        index = fetch(BASE.format(year=year) + "events.php", RAW / "timeteam" / str(year) / "events.html")
        soup = BeautifulSoup(index, "lxml")
        for a in soup.find_all("a", href=True):
            if not re.match(r"e[0-9a-f-]+\.php", a["href"]):
                continue
            ev = event_name(a.get_text(" ", strip=True))
            if ev is None:
                continue
            html = fetch(BASE.format(year=year) + a["href"], RAW / "timeteam" / str(year) / a["href"].replace(".php", ".html"))
            shape, rows = parse_event(html)
            if not rows:
                continue
            label = f"{ev} {shape[1]}m" if shape[0] == "distance" else f"{ev} {shape[1] // 60}mins"
            for r in rows:
                r.update(year=year, event=label, field_size=len(rows))
            out.extend(rows)
    df = pd.DataFrame(out)
    df["pace500"] = (df["seconds"] / (df["distance"] / 500)).round(2)
    df["sex"] = df["event"].str.contains("Women|Girls").map({True: "Women", False: "Men"})
    df["status"] = "OK"
    df["source"] = "Time-Team (virtual)"
    df.to_csv(PROCESSED / "virtual_history.csv", index=False)
    return df


if __name__ == "__main__":
    d = scrape()
    print(d.groupby(["year", "kind"]).size())
    print(d[d.event.isin(["Open Men 2000m", "Open Women 2000m"])].groupby(["year", "event"]).head(2)
          [["year", "event", "name", "club", "nation", "result_raw"]].to_string())
