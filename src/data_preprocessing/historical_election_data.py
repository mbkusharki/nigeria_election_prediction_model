"""
Download multi-year Nigerian presidential election state-level results.

Sources:
- Wikipedia state tables for 1999 and 2003.
- ERAD embedded state map attributes for 2011, 2015, 2019, and 2023.
- 2007 is recorded as unavailable because INEC did not disclose state-level
  presidential candidate totals in the public result table.
"""

from __future__ import annotations

import os
import re
import warnings
from io import StringIO

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

WIKI_URL = "https://en.wikipedia.org/wiki/{year}_Nigerian_presidential_election"
ERAD_URLS = {
    2011: "https://erad.ng/ctv/mapres11",
    2015: "https://erad.ng/ctv/mapres15",
    2019: "https://erad.ng/ctv/mapres19",
    2023: "https://erad.ng/ctv/mapres23",
}

WIKI_CANDIDATES = {
    1999: {
        "Obasanjo": {"candidate": "Olusegun Obasanjo", "party": "PDP"},
        "Falae": {"candidate": "Olu Falae", "party": "AD-APP"},
    },
    2003: {
        "Obasanjo": {"candidate": "Olusegun Obasanjo", "party": "PDP"},
        "Buhari": {"candidate": "Muhammadu Buhari", "party": "ANPP"},
        "Ojukwu": {"candidate": "Chukwuemeka Ojukwu", "party": "APGA"},
        "Others": {"candidate": "Others", "party": "OTH"},
    },
}

ERAD_CANDIDATES = {
    2011: {
        "pdpres": {"candidate": "Goodluck Jonathan", "party": "PDP"},
        "apcres": {"candidate": "Muhammadu Buhari", "party": "CPC"},
        "lpres": {"candidate": "Nuhu Ribadu", "party": "ACN"},
        "nnppres": {"candidate": "Ibrahim Shekarau", "party": "ANPP"},
    },
    2015: {
        "apcres": {"candidate": "Muhammadu Buhari", "party": "APC"},
        "pdpres": {"candidate": "Goodluck Jonathan", "party": "PDP"},
        "lpres": {"candidate": "Others", "party": "OTH"},
        "nnppres": {"candidate": "Others", "party": "OTH"},
    },
    2019: {
        "apcres": {"candidate": "Muhammadu Buhari", "party": "APC"},
        "pdpres": {"candidate": "Atiku Abubakar", "party": "PDP"},
        "lpres": {"candidate": "Others", "party": "OTH"},
        "nnppres": {"candidate": "Others", "party": "OTH"},
    },
    2023: {
        "apcres": {"candidate": "Tinubu", "party": "APC"},
        "pdpres": {"candidate": "Atiku", "party": "PDP"},
        "lpres": {"candidate": "Peter Obi", "party": "LP"},
        "nnppres": {"candidate": "Rabiu Kwankwaso", "party": "NNPP"},
    },
}

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
OUTPUT = os.path.join(PROCESSED_DIR, "historical_election_results_state.csv")
LEGACY_OUTPUT = os.path.join(PROCESSED_DIR, "election_results_state.csv")
SOURCE_NOTES = os.path.join(PROCESSED_DIR, "historical_election_results_sources.txt")

STATE_FIXES = {
    "Federal Capital Territory": "FCT",
    "Federal Capital Territory Abuja": "FCT",
    "F.C.T.": "FCT",
    "AkwaIbom": "Akwa Ibom",
    "CrossRiver": "Cross River",
}


def setup():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")


def get_html(url: str) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "NigeriaElectionPredictionModel/1.0 research"},
        timeout=45,
        verify=False,
    )
    response.raise_for_status()
    return response.text


def clean_number(value):
    if value is None or pd.isna(value):
        return None
    text = re.sub(r"\[[^\]]+\]", "", str(value))
    text = text.replace(",", "").replace("%", "").strip()
    text = re.sub(r"[^0-9.\-]", "", text)
    if text in {"", ".", "-"}:
        return None
    return float(text)


def clean_state(value: str) -> str:
    text = re.sub(r"\[[^\]]+\]", "", str(value)).strip()
    return STATE_FIXES.get(text, STATE_FIXES.get(text.replace(" ", ""), text))


def flatten_column(column) -> str:
    if isinstance(column, tuple):
        parts = [str(part).strip() for part in column if "Unnamed" not in str(part)]
        return " ".join(parts)
    return str(column).strip()


def first_col(columns, terms):
    for col in columns:
        if all(term.lower() in col.lower() for term in terms):
            return col
    raise KeyError(terms)


def scrape_wikipedia_year(year: int) -> pd.DataFrame:
    url = WIKI_URL.format(year=year)
    html = get_html(url)
    tables = pd.read_html(StringIO(html))
    candidates = WIKI_CANDIDATES[year]

    selected = None
    for table in tables:
        table = table.copy()
        table.columns = [flatten_column(col) for col in table.columns]
        joined = " ".join(table.columns)
        if "State" in joined and all(name in joined for name in candidates):
            selected = table
            break
    if selected is None:
        raise ValueError(f"No state-level table found for {year}")

    selected.to_csv(os.path.join(RAW_DIR, f"wikipedia_{year}_presidential_results_by_state.csv"), index=False)
    state_col = first_col(selected.columns, ["State"])

    rows = []
    for _, record in selected.iterrows():
        state = clean_state(record[state_col])
        if not state or state.lower() in {"total", "nan"} or state.lower().startswith("source:"):
            continue

        total_col = None
        for possible in ["Total Total Total", "Total Total", "Valid Valid Votes"]:
            try:
                total_col = first_col(selected.columns, possible.split())
                break
            except KeyError:
                pass

        total_votes = clean_number(record[total_col]) if total_col else None
        candidate_values = []
        for candidate_key, meta in candidates.items():
            votes_col = first_col(selected.columns, [candidate_key, "Votes"])
            pct_col = first_col(selected.columns, [candidate_key, "%"])
            votes = clean_number(record[votes_col])
            vote_share = clean_number(record[pct_col])
            candidate_values.append((candidate_key, meta, votes, vote_share))

        if total_votes is None:
            total_votes = sum(v for _, _, v, _ in candidate_values if v is not None)

        for _, meta, votes, vote_share in candidate_values:
            if votes is None:
                continue
            if vote_share is None and total_votes:
                vote_share = votes / total_votes * 100
            rows.append({
                "state": state,
                "candidate": meta["candidate"],
                "party": meta["party"],
                "votes": int(votes),
                "total_votes": int(total_votes) if total_votes is not None else None,
                "vote_share": round(float(vote_share), 4) if vote_share is not None else None,
                "turnout_pct": None,
                "election_year": year,
                "source": url,
            })
    return pd.DataFrame(rows)


def aggregate_duplicate_candidates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    group_cols = ["state", "candidate", "party", "election_year", "source"]
    agg = df.groupby(group_cols, as_index=False).agg({
        "votes": "sum",
        "total_votes": "first",
        "turnout_pct": "first",
    })
    agg = agg.assign(vote_share=(agg["votes"] / agg["total_votes"] * 100).round(4))
    return agg[["state", "candidate", "party", "votes", "total_votes", "vote_share", "turnout_pct", "election_year", "source"]]


def scrape_erad_year(year: int) -> pd.DataFrame:
    url = ERAD_URLS[year]
    soup = BeautifulSoup(get_html(url), "html.parser")
    rows = []
    for path in soup.find_all("path"):
        attrs = path.attrs
        state = attrs.get("title")
        valid_vote = clean_number(attrs.get("validvote"))
        if not state or valid_vote is None:
            continue
        state = clean_state(state)
        turnout_pct = None
        totalv = clean_number(attrs.get("totalv"))
        accr = clean_number(attrs.get("accr"))
        rejected = clean_number(attrs.get("rejected"))

        candidate_records = []
        for attr_name, meta in ERAD_CANDIDATES[year].items():
            votes = clean_number(attrs.get(attr_name))
            if votes is None:
                continue
            candidate_records.append((meta, votes))

        candidate_vote_sum = sum(votes for _, votes in candidate_records)
        state_total = valid_vote
        if not state_total or candidate_vote_sum > state_total:
            state_total = candidate_vote_sum

        for meta, votes in candidate_records:
            rows.append({
                "state": state,
                "candidate": meta["candidate"],
                "party": meta["party"],
                "votes": int(votes),
                "total_votes": int(state_total),
                "vote_share": round(votes / state_total * 100, 4) if state_total else None,
                "turnout_pct": turnout_pct,
                "election_year": year,
                "source": url,
                "accredited_voters": int(accr) if accr is not None else None,
                "rejected_votes": int(rejected) if rejected is not None else None,
                "total_votes_cast": int(totalv) if totalv is not None else None,
            })

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RAW_DIR, f"erad_{year}_presidential_results_by_state.csv"), index=False)
    return aggregate_duplicate_candidates(raw)


def scrape_all_historical_results() -> pd.DataFrame:
    setup()
    frames = []
    notes = []

    for year in [1999, 2003]:
        try:
            df = scrape_wikipedia_year(year)
            frames.append(df)
            notes.append(f"{year}: Wikipedia state table scraped from {WIKI_URL.format(year=year)} ({len(df)} rows)")
        except Exception as exc:
            notes.append(f"{year}: failed - {exc}")

    notes.append(
        "2007: state-level presidential candidate totals unavailable in the public INEC result table; "
        "Wikipedia reports that the released results did not disclose state totals or candidate percentages."
    )

    for year in [2011, 2015, 2019, 2023]:
        try:
            df = scrape_erad_year(year)
            frames.append(df)
            notes.append(f"{year}: ERAD embedded state map data scraped from {ERAD_URLS[year]} ({len(df)} rows)")
        except Exception as exc:
            notes.append(f"{year}: failed - {exc}")

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined = combined.dropna(subset=["state", "candidate", "vote_share"])
    combined = combined.sort_values(["election_year", "state", "candidate"]).reset_index(drop=True)
    combined.to_csv(OUTPUT, index=False)
    combined.to_csv(LEGACY_OUTPUT, index=False)

    with open(SOURCE_NOTES, "w", encoding="utf-8") as handle:
        handle.write("Multi-year Nigerian presidential election state-level results\n")
        handle.write("Generated by src/data_preprocessing/historical_election_data.py\n\n")
        handle.write("\n".join(notes))
        handle.write("\n")

    return combined


if __name__ == "__main__":
    df = scrape_all_historical_results()
    print(f"Saved {len(df)} rows to {OUTPUT}")
    if not df.empty:
        print(df.groupby("election_year").size().to_string())
        print(df.head().to_string(index=False))
