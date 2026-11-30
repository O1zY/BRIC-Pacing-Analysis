"""Scrape the BRIC 2026 entry lists (World + British Rowing Indoor Championships, NEC, 5-6 Dec 2026).

RaceCreator lists BRIC and WRICH categories separately; we keep the BRIC (British championship)
lists for the headline 2000m categories. Raw HTML is cached under data/raw/racecreator/2026/.
"""
from __future__ import annotations

import re

import pandas as pd
from bs4 import BeautifulSoup

from common import PROCESSED, RAW
from scrape_racecreator import fetch

URL = "https://racecreator.online/BRIC26/Entries"

# 2026 renamed "Sixth Form" to U19 (and added U17). Map entry categories to our labels.
TARGETS = {
    "BRIC Open 2000m": ("Men", "Senior", "Men", "Openweight"),
    "BRIC Women 2000m": ("Women", "Senior", "Women", "Openweight"),
    "BRIC Under 23 Open 2000m": ("U23 Men", "U23", "Men", "Openweight"),
    "BRIC Under 23 Women 2000m": ("U23 Women", "U23", "Women", "Openweight"),
    "BRIC U19 Boys 2000m": ("U19 Boys", "Sixth Form", "Men", "Openweight"),
    "BRIC U19 Girls 2000m": ("U19 Girls", "Sixth Form", "Women", "Openweight"),
    "BRIC Lwt Open 2000m": ("Lwt Men", "Senior", "Men", "Lightweight"),
    "BRIC Lwt Women 2000m": ("Lwt Women", "Senior", "Women", "Lightweight"),
}


def scrape() -> pd.DataFrame:
    index = fetch(URL, RAW / "racecreator" / "2026" / "entries_index.html")
    event_id = re.search(r"data-event-id=\"?([0-9a-f-]{36})", index).group(1)
    soup = BeautifulSoup(index, "lxml")
    rows = []
    for btn in soup.select("button[data-handler=EntryCat]"):
        name = btn.select_one(".rc-name").get_text(strip=True)
        if name not in TARGETS:
            continue
        rid = btn["data-record-id"]
        html = fetch(URL, RAW / "racecreator" / "2026" / f"entries_{rid}.html",
                     params={"handler": "EntryCat", "recordId": rid, "eventId": event_id},
                     headers={"X-Requested-With": "XMLHttpRequest"})
        cat, age, sex, weight = TARGETS[name]
        for tr in BeautifulSoup(html, "lxml").select("tbody tr[data-name]"):
            nat = tr.select_one(".rc-nat")
            rows.append({"category": cat, "age_group": age, "sex": sex, "weight": weight,
                         "category_raw": name, "name": tr["data-name"].strip(),
                         "club": (tr.get("data-team") or "").strip(),
                         "nation": nat.get_text(strip=True) if nat else ""})
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED / "entries_2026.csv", index=False)
    return df


if __name__ == "__main__":
    d = scrape()
    print(d.groupby("category").size())
