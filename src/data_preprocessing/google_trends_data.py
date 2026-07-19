"""
Data preprocessing script for Google Trends data proxy.
Fetches Wikipedia pageviews for major candidates as a proxy for search interest.
REQUIRES: Internet connection. No API key needed.
"""

import pandas as pd
import os
import requests
from datetime import datetime, timedelta

def collect_google_trends_data():
    """Collect Wikipedia pageviews data as proxy for Google Trends for Nigerian presidential candidates."""
    
    # Map candidates to their Wikipedia article titles
    candidates_wiki = {
        'Tinubu': 'Bola_Tinubu',
        'Atiku': 'Atiku_Abubakar',
        'Peter Obi': 'Peter_Obi'
    }

    end_date = datetime.now()
    start_date = end_date - timedelta(days=365) # Last 1 year
    
    start_str = start_date.strftime("%Y%m%d00")
    end_str = end_date.strftime("%Y%m%d00")

    headers = {
        'User-Agent': 'NigeriaElectionPredictionModel/1.0 (Research)'
    }

    all_data = []

    for candidate, article in candidates_wiki.items():
        try:
            url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/all-agents/{article}/daily/{start_str}/{end_str}"
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            if 'items' in data:
                for item in data['items']:
                    dt = datetime.strptime(item['timestamp'], "%Y%m%d%H")
                    all_data.append({
                        'date': dt,
                        candidate: item['views']
                    })
        except Exception as e:
            print(f"Error fetching pageviews for {candidate}: {e}")
            continue

    if not all_data:
        raise ConnectionError("Failed to fetch pageview data. No mock data will be generated.")

    # Convert to dataframe
    df_raw = pd.DataFrame(all_data)
    
    # We need to collapse rows so we have a 'date' column and one column per candidate
    df = df_raw.groupby('date').sum(numeric_only=True).reset_index()

    # Save to CSV
    output_path = os.path.join('data', 'raw', 'google_trends_candidates.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Wikipedia pageviews data saved to {output_path} (acting as Google Trends proxy)")

    return df

if __name__ == "__main__":
    collect_google_trends_data()