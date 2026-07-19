"""
Data collection for NBS Nigeria economic indicators.
Automated Web Scraper for NBS portal.
"""

import pandas as pd
import os
import requests
from bs4 import BeautifulSoup
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def process_nbs_economic_data():
    """Scrape and process NBS Nigeria economic indicators."""
    url = "https://nigerianstat.gov.ng/elibrary"
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    print(f"Scraping NBS portal at {url}...")
    try:
        response = requests.get(url, headers=headers, verify=False, timeout=30)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        links = soup.find_all('a', href=True)
        csv_links = [link['href'] for link in links if link['href'].lower().endswith('.csv') or link['href'].lower().endswith('.xlsx')]
        
        if not csv_links:
            print("Warning: No data files found on the NBS page.")
            return None
            
        for link in csv_links:
            if not link.startswith('http'):
                full_link = "https://nigerianstat.gov.ng" + link
            else:
                full_link = link
                
            filename = os.path.basename(link)
            dest_path = os.path.join('data', 'raw', filename)
            
            print(f"Downloading {filename}...")
            file_resp = requests.get(full_link, headers=headers, verify=False, timeout=30)
            with open(dest_path, 'wb') as f:
                f.write(file_resp.content)
                
    except Exception as e:
        print(f"Failed to scrape NBS data: {e}")
        return None

    nbs_files = {
        'nbs_cpi_inflation.csv': ['year', 'month', 'cpi', 'inflation_rate'],
        'nbs_unemployment.csv': ['year', 'quarter', 'unemployment_rate'],
        'nbs_gdp.csv': ['year', 'quarter', 'gdp_value', 'gdp_growth'],
        'nbs_poverty.csv': ['year', 'poverty_rate', 'poverty_headcount']
    }

    all_data = {}
    for filename, expected_cols in nbs_files.items():
        file_path = os.path.join('data', 'raw', filename)
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                all_data[filename.replace('.csv', '').replace('nbs_', '')] = df
            except Exception as e:
                print(f"Error loading {filename}: {e}")

    if not all_data:
        print("Warning: No matching NBS files found after scraping. Skipping.")
        return None

    combined_economic = None
    if 'cpi_inflation' in all_data:
        combined_economic = all_data['cpi_inflation'].copy()
        for indicator_name, df in all_data.items():
            if indicator_name != 'cpi_inflation':
                merge_cols = ['year']
                if 'month' in df.columns and 'month' in combined_economic.columns:
                    merge_cols.append('month')
                elif 'quarter' in df.columns and 'quarter' in combined_economic.columns:
                    merge_cols.append('quarter')
                combined_economic = combined_economic.merge(df, on=merge_cols, how='outer')

    if combined_economic is not None and 'year' in combined_economic.columns:
        yearly_economic = combined_economic.groupby('year').mean(numeric_only=True).reset_index()
        output_path = os.path.join('data', 'processed', 'nbs_economic_indicators.csv')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        yearly_economic.to_csv(output_path, index=False)
        print(f"NBS economic indicators saved to {output_path}")
        return yearly_economic

    return None

if __name__ == "__main__":
    process_nbs_economic_data()