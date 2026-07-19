"""
Collect public ACLED-derived Nigeria security indicators from HDX.

This uses the public HDX Nigeria ACLED package where available. If full event-level
ACLED API credentials are configured, this module can be extended to call the API;
for now it creates state/year features from the public HDX monthly resources.
"""

import os
from io import BytesIO

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HDX_DATASET_URL = "https://data.humdata.org/dataset/nigeria-acled-conflict-data"
RAW_DIR = os.path.join("data", "raw")
PROCESSED_PATH = os.path.join("data", "processed", "acled_security_index.csv")


def find_resource_links():
    response = requests.get(HDX_DATASET_URL, headers={"User-Agent": "Mozilla/5.0"}, verify=False, timeout=45)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    links = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        text = anchor.get_text(" ", strip=True).lower()
        if "/download/" in href and href.lower().endswith((".xlsx", ".csv")):
            url = href if href.startswith("http") else "https://data.humdata.org" + href
            if any(term in text for term in ["political_violence", "civilian_targeting", "demonstration"]):
                links.append((text, url))
    return links


def clean_column_names(df):
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_").replace("-", "_") for col in df.columns]
    return df


def load_resource(name, url):
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, verify=False, timeout=90)
    response.raise_for_status()
    os.makedirs(RAW_DIR, exist_ok=True)
    filename = os.path.basename(url.split("?")[0])
    raw_path = os.path.join(RAW_DIR, filename)
    with open(raw_path, "wb") as handle:
        handle.write(response.content)

    if filename.lower().endswith(".xlsx"):
        df = pd.read_excel(BytesIO(response.content))
    else:
        df = pd.read_csv(BytesIO(response.content))
    df = clean_column_names(df)
    df["resource_name"] = name
    return df


def pick_column(columns, candidates):
    for candidate in candidates:
        for column in columns:
            if candidate in column:
                return column
    return None


def process_security_frames(frames):
    normalized = []
    for df in frames:
        state_col = pick_column(df.columns, ["admin1", "state"])
        year_col = pick_column(df.columns, ["year"])
        month_col = pick_column(df.columns, ["month"])
        events_col = pick_column(df.columns, ["events", "event_count", "count"])
        fatalities_col = pick_column(df.columns, ["fatalities", "fatality"])

        if state_col is None:
            continue

        work = pd.DataFrame()
        work["state"] = df[state_col].astype(str).str.replace("Federal Capital Territory", "FCT", regex=False).str.strip()
        if year_col:
            work["year"] = pd.to_numeric(df[year_col], errors="coerce")
        elif month_col:
            dates = pd.to_datetime(df[month_col], errors="coerce")
            work["year"] = dates.dt.year
        else:
            continue

        work["event_count"] = pd.to_numeric(df[events_col], errors="coerce") if events_col else 1
        work["fatalities"] = pd.to_numeric(df[fatalities_col], errors="coerce") if fatalities_col else 0
        work["resource_name"] = df["resource_name"]
        normalized.append(work.dropna(subset=["state", "year"]))

    if not normalized:
        return pd.DataFrame()

    combined = pd.concat(normalized, ignore_index=True)
    combined["year"] = combined["year"].astype(int)
    grouped = combined.groupby(["state", "year"], as_index=False).agg({
        "event_count": "sum",
        "fatalities": "sum",
    })
    grouped["security_index"] = grouped["event_count"] + grouped["fatalities"]
    return grouped


def collect_acled_data():
    print(f"Scraping public ACLED-derived data from HDX at {HDX_DATASET_URL}...")
    try:
        links = find_resource_links()
        if not links:
            print("Warning: no downloadable ACLED HDX resources found.")
            return None
        frames = [load_resource(name, url) for name, url in links]
        security = process_security_frames(frames)
        if security.empty:
            print("Warning: downloaded ACLED resources, but could not derive state/year security features.")
            return None
        os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
        security.to_csv(PROCESSED_PATH, index=False)
        print(f"Processed ACLED security data saved to {PROCESSED_PATH}")
        print(security.head().to_string(index=False))
        return security
    except Exception as e:
        print(f"Failed to collect/process ACLED data: {e}")
        return None


if __name__ == "__main__":
    collect_acled_data()
