"""
Data collection for CBN Statistical Bulletin data.
Automated Web Scraper for CBN portal.
"""

import pandas as pd
import os
import requests
from bs4 import BeautifulSoup
import warnings
import urllib3

# Suppress insecure request warnings for government websites with bad SSL
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def process_cbn_statistical_data():
    """Scrape and process CBN statistical bulletin data."""
    url = "https://www.cbn.gov.ng/documents/Statbulletin.asp"
    
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    print(f"Scraping CBN portal at {url}...")
    try:
        response = requests.get(url, headers=headers, verify=False, timeout=30)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find all download links
        links = soup.find_all('a', href=True)
        csv_links = [link['href'] for link in links if link['href'].lower().endswith('.csv')]
        
        if not csv_links:
            print("Warning: No CSV data files found on the CBN statistical page.")
            # Since we couldn't find CSVs, let's gracefully return None so downstream skips
            return None
            
        # Download files
        for link in csv_links:
            if not link.startswith('http'):
                full_link = "https://www.cbn.gov.ng" + link
            else:
                full_link = link
                
            filename = os.path.basename(link)
            dest_path = os.path.join('data', 'raw', filename)
            
            print(f"Downloading {filename}...")
            file_resp = requests.get(full_link, headers=headers, verify=False, timeout=30)
            with open(dest_path, 'wb') as f:
                f.write(file_resp.content)
                
    except Exception as e:
        print(f"Failed to scrape CBN data: {e}")
        return None

    # Processing logic follows here if files were downloaded
    cbn_files = {
        'cbn_exchange_rates.csv': ['date', 'usd_ngn_rate', 'eur_ngn_rate'],
        'cbn_inflation_interest.csv': ['date', 'inflation_rate', 'monetary_policy_rate', 'interest_rate'],
        'cbn_money_supply.csv': ['date', 'm1_money_supply', 'm2_money_supply', 'm3_money_supply']
    }

    all_data = {}
    for filename, expected_cols in cbn_files.items():
        file_path = os.path.join('data', 'raw', filename)
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df['year'] = df['date'].dt.year
                    df['month'] = df['date'].dt.month
                all_data[filename.replace('.csv', '').replace('cbn_', '')] = df
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                
    if not all_data:
        print("Warning: No matching CBN statistical bulletin files found after scraping. Skipping.")
        return None

    combined_cbn = None
    if 'exchange_rates' in all_data:
        combined_cbn = all_data['exchange_rates'].copy()
        for indicator_name, df in all_data.items():
            if indicator_name != 'exchange_rates':
                if 'date' in df.columns and 'date' in combined_cbn.columns:
                    combined_cbn = combined_cbn.merge(df, on='date', how='outer')

    if combined_cbn is not None and 'year' in combined_cbn.columns:
        yearly_cbn = combined_cbn.groupby('year').mean(numeric_only=True).reset_index()
        output_path = os.path.join('data', 'processed', 'cbn_statistical_indicators.csv')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        yearly_cbn.to_csv(output_path, index=False)
        print(f"CBN statistical indicators saved to {output_path}")
        return yearly_cbn

    return None

if __name__ == "__main__":
    process_cbn_statistical_data()