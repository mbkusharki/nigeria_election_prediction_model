"""
Data collection for INEC voter registration data.
Automated scraper plus local CSV normalization.
"""

import os

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def clean_column_names(df):
    df = df.copy()
    df.columns = [
        str(col).strip().lower().replace(' ', '_').replace('-', '_')
        for col in df.columns
    ]
    return df


def normalize_inec_columns(df):
    df = clean_column_names(df)
    return df.rename(columns={
        'registeredvoters': 'registered_voters',
        'eligiblevoters': 'eligible_voters',
        'noofpollingunits': 'polling_units',
        'noofwards': 'wards',
        'nooflgas': 'lgas',
    })


def process_inec_voter_data():
    """Scrape and process INEC voter registration data by state."""
    url = 'https://www.inecnigeria.org/'
    headers = {'User-Agent': 'Mozilla/5.0'}
    os.makedirs(os.path.join('data', 'raw'), exist_ok=True)

    print(f'Scraping INEC portal at {url}...')
    try:
        response = requests.get(url, headers=headers, verify=False, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        links = soup.find_all('a', href=True)
        csv_links = [link['href'] for link in links if link['href'].lower().endswith('.csv')]

        for link in csv_links:
            if 'voter' in link.lower() or 'register' in link.lower():
                full_link = link if link.startswith('http') else 'https://www.inecnigeria.org' + link
                dest_path = os.path.join('data', 'raw', 'inec_voter_register.csv')
                print('Downloading inec_voter_register.csv...')
                file_resp = requests.get(full_link, headers=headers, verify=False, timeout=30)
                file_resp.raise_for_status()
                with open(dest_path, 'wb') as f:
                    f.write(file_resp.content)
                break
    except Exception as e:
        print(f'Failed to scrape INEC data: {e}')

    file_path = os.path.join('data', 'raw', 'inec_voter_register.csv')
    if not os.path.exists(file_path):
        print(f'Warning: INEC voter data file not found at {file_path}. Skipping processing.')
        return None

    try:
        df = normalize_inec_columns(pd.read_csv(file_path))
        if 'state' not in df.columns or 'registered_voters' not in df.columns:
            print('Warning: Required columns missing from INEC data. Skipping.')
            return None

        numeric_cols = [col for col in df.select_dtypes(include='number').columns if col != 'year']
        voter_by_state = df.groupby('state', as_index=False)[numeric_cols].sum()

        output_path = os.path.join('data', 'processed', 'inec_voter_by_state.csv')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        voter_by_state.to_csv(output_path, index=False)
        print(f'INEC voter data processed and saved to {output_path}')
        return voter_by_state
    except Exception as e:
        print(f'Error processing INEC voter data: {e}')
        return None


if __name__ == '__main__':
    process_inec_voter_data()
