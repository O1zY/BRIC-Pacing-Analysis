"""Older BRIC results for the forecast model's athlete history (finish times only, no splits).

- 2015, 2016, 2017: British Rowing's full results PDFs (every event: rank, name, team, result).
  Names and teams are centred in their columns, so they are separated by the largest gap
  between words rather than by fixed column positions.
- 2019: only the "2km and Relay Medallists" PDF survives (top 3 per category). Full 2019
  results were hosted on indoorchampsresults.com, which no longer exists and was not archived.
"""
from __future__ import annotations

import re

import pandas as pd
import pdfplumber
import requests

from common import PROCESSED, RAW, USER_AGENT, to_seconds

PDFS = {
    2015: "https://www.britishrowing.org/wp-content/uploads/2018/09/British-Rowing-Indoor-Champs-2015-Results.pdf",
    2016: "https://www.britishrowing.org/wp-content/uploads/2018/09/British-Rowing-Indoor-Champs-2016-Results.pdf",
    2017: "https://www.britishrowing.org/wp-content/uploads/2018/09/British-Rowing-Indoor-Championships-2017-Results.pdf",
    2019: "https://www.britishrowing.org/wp-content/uploads/2026/10/British-Rowing-Indoor-Championships-2019-2km-and-Relay-Medallists.pdf",
}
TIME = re.compile(r"^\d{1,2}:\d{2}\.\d$")
DIST = re.compile(r"^\d{3,4}m?$")


def download(year: int):
    path = RAW / "britishrowing" / f"BRIC-{year}-results.pdf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(PDFS[year], headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def lines_of(page, tol=3):
    out = []
    for w in sorted(page.extract_words(), key=lambda w: (round(w["top"]), w["x0"])):
        if out and abs(out[-1][0] - w["top"]) <= tol:
            out[-1][1].append(w)
        else:
            out.append([w["top"], [w]])
    return [sorted(ws, key=lambda w: w["x0"]) for _, ws in out]


def normalise_event(raw: str) -> str:
    """'E6 Open 2KM Men' -> 'Open Men 2000m'; keeps age/weight words; adds timed-event minutes."""
    e = re.sub(r"^E\d+\s+", "", raw).replace(" Results", "").strip()
    e = re.sub(r"\b2KM\b", "2000m", e, flags=re.I)
    e = re.sub(r"\bLwt\b", "LWT", e, flags=re.I)
    if re.match(r"^\d{2}-\d{2}\b", e):
        e = "Masters " + e
    if re.match(r"^U23\b", e):
        e = e.replace("U23", "Under 23", 1)
    dist = re.search(r"\b(2000m|500m|\d+\s*mins?)\b", e, re.I)
    if dist:  # move distance to the end: "Open 2000m LWT Men" -> "Open LWT Men 2000m"
        e = (e[:dist.start()] + e[dist.end():]).strip() + " " + dist.group(1)
    e = re.sub(r"\s+", " ", e)
    if re.match(r"Sixth Form (Boys|Girls)$", e):  # 2015 lists the sixth-form 2k without a distance
        e += " 2000m"
    year_group = re.match(r"Year (\d+)", e)
    if year_group and not re.search(r"\d+m\b|mins?", e):
        e += f" {int(year_group.group(1)) - 5}mins"  # Year 7 = 2 mins ... Year 11 = 6 mins
    return e


def parse_full(year: int) -> pd.DataFrame:
    rows, event = [], None
    with pdfplumber.open(download(year)) as pdf:
        for page in pdf.pages:
            for line in lines_of(page):
                texts = [w["text"] for w in line]
                joined = " ".join(texts)
                if re.match(r"^E\d+\s", joined) and joined.endswith("Results"):
                    event = normalise_event(joined)
                    continue
                if event is None or not texts[0].isdigit() or len(texts) < 3:
                    continue
                res = texts[-1]
                if not (TIME.match(res) or DIST.match(res)):
                    continue
                mid = line[1:-1]
                if not mid:
                    continue
                # split name / team at the largest horizontal gap between words
                gaps = [(mid[i + 1]["x0"] - mid[i]["x1"], i) for i in range(len(mid) - 1)]
                big = max(gaps) if gaps else (0, -1)
                if big[0] > 25:
                    name = " ".join(w["text"] for w in mid[: big[1] + 1])
                    team = " ".join(w["text"] for w in mid[big[1] + 1:])
                else:
                    name, team = " ".join(w["text"] for w in mid), ""
                rows.append({"year": year, "event": event, "place": int(texts[0]),
                             "name": name, "club": team, "result_raw": res})
    return pd.DataFrame(rows)


def parse_2019_medallists() -> pd.DataFrame:
    rows, event = [], None
    cat_map = {"Men": "Open Men 2000m", "LWT Men": "Open LWT Men 2000m", "U23 Men": "Under 23 Men 2000m",
               "U23 LWT Men": "Under 23 LWT Men 2000m", "Sixth Form Boys": "Sixth Form Boys 2000m",
               "Women": "Open Women 2000m", "LWT Women": "Open LWT Women 2000m",
               "U23 Women": "Under 23 Women 2000m", "U23 LWT Women": "Under 23 LWT Women 2000m",
               "Sixth Form Girls": "Sixth Form Girls 2000m"}
    with pdfplumber.open(download(2019)) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^(.+?)\s*\((\d+)(?: raced)?\)$", line)
        if m and m.group(1) in cat_map:
            event, field = cat_map[m.group(1)], int(m.group(2))
            continue
        if re.match(r"^(MASTERS|RELAY|PARA|ADAPTIVE)", line, re.I):
            event = None
        m = re.match(r"^(1st|2nd|3rd)\s+(.+?)\s+(\d{2}:\d{2}\.\d)$", line)
        if m and event:
            who = m.group(2)
            club = re.search(r"\(([^)]*)\)\s*$", who)
            name = who[: club.start()].strip() if club else who
            rows.append({"year": 2019, "event": event, "place": int(m.group(1)[0]), "name": name,
                         "club": club.group(1) if club else "", "result_raw": m.group(3), "field_size": field})
    return pd.DataFrame(rows)


def to_history(df: pd.DataFrame) -> pd.DataFrame:
    # individual events with a known distance or duration only (drops relays and adaptive 1km/timed codes)
    keep = df["event"].str.contains(r"\d+m\b|\d+\s*mins?\b", regex=True) & ~df["event"].str.contains("Relay", case=False)
    # same scope as the 2023-2025 history: no Masters, para/adaptive or declassified events
    keep &= ~df["event"].str.contains(r"Masters|\(PR|\(AR|\(IR|Para|Adaptive|DeClassified", case=False, regex=True)
    df = df[keep].copy()
    def shape(r):
        ev = r["event"]
        mins = re.search(r"(\d+)\s*mins?", ev)
        if mins:
            d = int(re.sub(r"\D", "", r["result_raw"]) or 0)
            return pd.Series({"kind": "time", "size": int(mins.group(1)) * 60, "distance": d,
                              "seconds": int(mins.group(1)) * 60})
        dist = int(re.search(r"(\d+)m\b", ev).group(1))
        return pd.Series({"kind": "distance", "size": dist, "distance": dist, "seconds": to_seconds(r["result_raw"])})
    df = pd.concat([df, df.apply(shape, axis=1)], axis=1)
    df = df[(df["distance"] > 0) & df["seconds"].notna()]
    df["pace500"] = (df["seconds"] / (df["distance"] / 500)).round(2)
    df["sex"] = df["event"].str.contains("Women|Girls", case=False).map({True: "Women", False: "Men"})
    df["status"] = "OK"
    if "field_size" not in df:
        df["field_size"] = None
    df["field_size"] = df["field_size"].fillna(df.groupby(["year", "event"])["name"].transform("size"))
    return df


def parse() -> pd.DataFrame:
    parts = [parse_full(y) for y in (2015, 2016, 2017)] + [parse_2019_medallists()]
    out = to_history(pd.concat(parts, ignore_index=True))
    out["source"] = "British Rowing PDF"
    out.to_csv(PROCESSED / "legacy_history.csv", index=False)
    return out


if __name__ == "__main__":
    d = parse()
    print(d.groupby(["year", "kind"]).size())
    print(d[d.event.str.contains("Open Men 2000m|Open Women 2000m")].groupby(["year", "event"]).head(2)
          [["year", "event", "place", "name", "club", "result_raw"]].to_string())
