"""
Scrape public national presidential polling tables from Nigerian election pages.

These are national pre-election polls, not state-level polls. The output is useful
as a year/candidate signal, but it should not be mistaken for state polling.
"""

from __future__ import annotations

import os
import re
from io import StringIO

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

YEARS = [2011, 2015, 2019, 2023]
URL_TEMPLATE = "https://en.wikipedia.org/wiki/{year}_Nigerian_presidential_election"
OUTPUT = os.path.join("data", "processed", "public_polling_summary.csv")
RAW_OUTPUT = os.path.join("data", "raw", "public_polling_observations.csv")

CANDIDATE_TERMS = {
    "Tinubu": ["tinubu"],
    "Atiku": ["atiku", "abubakar"],
    "Peter Obi": ["obi"],
    "Rabiu Kwankwaso": ["kwankwaso"],
    "Muhammadu Buhari": ["buhari"],
    "Goodluck Jonathan": ["jonathan"],
    "Nuhu Ribadu": ["ribadu"],
    "Ibrahim Shekarau": ["shekarau"],
    "Olu Falae": ["falae"],
    "Olusegun Obasanjo": ["obasanjo"],
}


def flatten_column(column) -> str:
    if isinstance(column, tuple):
        return " ".join(str(part).strip() for part in column if "Unnamed" not in str(part))
    return str(column).strip()


def clean_percent(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().replace("%", "")
    text = text.replace("–", "").replace("—", "").replace("-", "")
    text = re.sub(r"\[[^\]]+\]", "", text)
    text = re.sub(r"[^0-9.]", "", text)
    if not text:
        return None
    return float(text)


def fetch_tables(year):
    url = URL_TEMPLATE.format(year=year)
    response = requests.get(url, headers={"User-Agent": "NigeriaElectionPredictionModel/1.0"}, verify=False, timeout=45)
    response.raise_for_status()
    return url, pd.read_html(StringIO(response.text))


def table_candidate_columns(table):
    table = table.copy()
    table.columns = [flatten_column(col) for col in table.columns]
    matches = {}
    for col in table.columns:
        lower = col.lower()
        for candidate, terms in CANDIDATE_TERMS.items():
            if any(term in lower for term in terms):
                matches[candidate] = col
    return table, matches


def scrape_public_polling():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    os.makedirs(os.path.dirname(RAW_OUTPUT), exist_ok=True)
    observations = []

    for year in YEARS:
        try:
            url, tables = fetch_tables(year)
        except Exception as exc:
            print(f"Warning: could not fetch polling tables for {year}: {exc}")
            continue

        for table_index, table in enumerate(tables):
            table, matches = table_candidate_columns(table)
            if len(matches) < 2:
                continue
            joined_cols = " ".join(table.columns).lower()
            if "poll" not in joined_cols and "fieldwork" not in joined_cols and "sample" not in joined_cols:
                continue

            org_col = next((col for col in table.columns if "polling" in col.lower() or "organisation" in col.lower() or "organization" in col.lower()), None)
            date_col = next((col for col in table.columns if "date" in col.lower() or "fieldwork" in col.lower()), None)
            sample_col = next((col for col in table.columns if "sample" in col.lower()), None)

            for _, row in table.iterrows():
                for candidate, col in matches.items():
                    support = clean_percent(row.get(col))
                    if support is None:
                        continue
                    observations.append({
                        "election_year": year,
                        "candidate": candidate,
                        "poll_support_pct": support,
                        "pollster": row.get(org_col) if org_col else None,
                        "fieldwork_date": row.get(date_col) if date_col else None,
                        "sample_size": row.get(sample_col) if sample_col else None,
                        "source": url,
                        "source_table": table_index,
                    })

    raw = pd.DataFrame(observations)
    raw.to_csv(RAW_OUTPUT, index=False)
    if raw.empty:
        print("No public polling observations found.")
        return raw

    summary = raw.groupby(["election_year", "candidate"], as_index=False).agg({
        "poll_support_pct": "mean",
        "source": "first",
    })
    summary = summary.rename(columns={"poll_support_pct": "avg_poll_support_pct"})
    summary.to_csv(OUTPUT, index=False)
    print(f"Saved {len(raw)} polling observations to {RAW_OUTPUT}")
    print(f"Saved {len(summary)} polling summary rows to {OUTPUT}")
    print(summary.head().to_string(index=False))
    return summary


if __name__ == "__main__":
    scrape_public_polling()
