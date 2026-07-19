"""
Download 2023 Nigerian presidential election state-level results.

Primary automated source: Wikipedia's state result table, which cites INEC result
references by state. The script writes a model-ready long table with one row per
state/candidate and a raw wide snapshot for auditability.
"""

from __future__ import annotations

import os
import re
import warnings
from io import StringIO
from typing import Iterable

import pandas as pd
import requests
import urllib3

SOURCE_URL = "https://en.wikipedia.org/wiki/2023_Nigerian_presidential_election"
RAW_OUTPUT = os.path.join("data", "raw", "wikipedia_2023_presidential_results_by_state.csv")
PROCESSED_OUTPUT = os.path.join("data", "processed", "election_results_state.csv")
METADATA_OUTPUT = os.path.join("data", "processed", "election_results_state_source.txt")

CANDIDATES = {
    "Bola Tinubu APC": {"candidate": "Tinubu", "party": "APC"},
    "Atiku Abubakar PDP": {"candidate": "Atiku", "party": "PDP"},
    "Peter Obi LP": {"candidate": "Peter Obi", "party": "LP"},
    "Rabiu Kwankwaso NNPP": {"candidate": "Rabiu Kwankwaso", "party": "NNPP"},
    "Others Others": {"candidate": "Others", "party": "OTH"},
}


STATE_ALIASES = {
    "AkwaIbom": "Akwa Ibom",
    "CrossRiver": "Cross River",
}


def flatten_column(column) -> str:
    if isinstance(column, tuple):
        parts = [str(part).strip() for part in column if "Unnamed" not in str(part)]
        return " ".join(parts)
    return str(column).strip()


def clean_number(value) -> float | None:
    if pd.isna(value):
        return None
    text = re.sub(r"\[[^\]]+\]", "", str(value))
    text = text.replace(",", "").replace("%", "").strip()
    text = re.sub(r"[^0-9.\-]", "", text)
    if text in {"", ".", "-"}:
        return None
    return float(text)


def clean_state(value) -> str:
    text = re.sub(r"\[[^\]]+\]", "", str(value)).strip()
    text = text.replace("Federal Capital Territory", "FCT")
    return STATE_ALIASES.get(text.replace(" ", ""), text)


def find_state_results_table(tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    for table in tables:
        columns = [flatten_column(col) for col in table.columns]
        table = table.copy()
        table.columns = columns
        joined = " ".join(columns)
        if (
            "State State State" in joined
            and "Bola Tinubu APC" in joined
            and "Atiku Abubakar PDP" in joined
            and "Peter Obi LP" in joined
            and "Total valid votes" in joined
        ):
            return table
    raise ValueError("Could not locate the Wikipedia state-level presidential results table.")


def first_matching_column(columns: Iterable[str], contains: list[str]) -> str:
    for column in columns:
        if all(term.lower() in column.lower() for term in contains):
            return column
    raise KeyError(f"Could not find column containing: {contains}")


def scrape_wikipedia_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(os.path.dirname(RAW_OUTPUT), exist_ok=True)
    os.makedirs(os.path.dirname(PROCESSED_OUTPUT), exist_ok=True)

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")

    response = requests.get(
        SOURCE_URL,
        headers={"User-Agent": "NigeriaElectionPredictionModel/1.0 (research; contact: local)"},
        timeout=30,
        verify=False,
    )
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    raw_table = find_state_results_table(tables)
    raw_table.to_csv(RAW_OUTPUT, index=False)

    state_col = first_matching_column(raw_table.columns, ["State"])
    total_votes_col = first_matching_column(raw_table.columns, ["Total valid votes"])
    turnout_col = first_matching_column(raw_table.columns, ["Turnout"])

    rows = []
    for _, record in raw_table.iterrows():
        state = clean_state(record[state_col])
        if not state or state.lower() in {"total", "nan"}:
            continue

        total_votes = clean_number(record[total_votes_col])
        turnout = clean_number(record[turnout_col])
        if total_votes is None:
            continue

        for candidate_key, metadata in CANDIDATES.items():
            votes_col = first_matching_column(raw_table.columns, [candidate_key, "Votes"])
            pct_col = first_matching_column(raw_table.columns, [candidate_key, "%"])
            votes = clean_number(record[votes_col])
            vote_share = clean_number(record[pct_col])
            if votes is None and vote_share is None:
                continue
            if vote_share is None and votes is not None and total_votes:
                vote_share = (votes / total_votes) * 100

            rows.append({
                "state": state,
                "candidate": metadata["candidate"],
                "party": metadata["party"],
                "votes": int(votes) if votes is not None else None,
                "total_votes": int(total_votes),
                "vote_share": round(float(vote_share), 4) if vote_share is not None else None,
                "turnout_pct": turnout,
                "election_year": 2023,
                "source": SOURCE_URL,
            })

    processed = pd.DataFrame(rows)
    processed.to_csv(PROCESSED_OUTPUT, index=False)

    with open(METADATA_OUTPUT, "w", encoding="utf-8") as f:
        f.write("2023 Nigerian presidential election state-level results\n")
        f.write(f"Automated source: {SOURCE_URL}\n")
        f.write("Official result portal referenced by INEC: https://inecnigeria.org/election-results/\n")
        f.write("ERAD research dashboard: https://erad.ng/ctv/mapres23\n")
        f.write("Generated files:\n")
        f.write(f"- {RAW_OUTPUT}\n")
        f.write(f"- {PROCESSED_OUTPUT}\n")

    return raw_table, processed


if __name__ == "__main__":
    raw, processed = scrape_wikipedia_results()
    print(f"Raw state results saved to {RAW_OUTPUT} ({len(raw)} rows)")
    print(f"Processed model target saved to {PROCESSED_OUTPUT} ({len(processed)} rows)")
    print(processed.head().to_string(index=False))
