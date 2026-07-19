"""
Data preprocessing for Afrobarometer polling data.
Automated scraper.
"""

import pandas as pd
import os
import requests
from bs4 import BeautifulSoup
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def process_afrobarometer_data():
    """Scrape and process Afrobarometer approval ratings for Nigeria."""
    url = "https://www.afrobarometer.org/data/"
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    print(f"Scraping Afrobarometer data at {url}...")
    try:
        response = requests.get(url, headers=headers, verify=False, timeout=30)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        links = soup.find_all('a', href=True)
        csv_links = [link['href'] for link in links if link['href'].lower().endswith('.csv')]
        
        for link in csv_links:
            if 'nigeria' in link.lower() or 'afrobarometer' in link.lower():
                full_link = link if link.startswith('http') else "https://www.afrobarometer.org" + link
                filename = "afrobarometer_nigeria.csv"
                dest_path = os.path.join('data', 'raw', filename)
                
                print(f"Downloading {filename}...")
                file_resp = requests.get(full_link, headers=headers, verify=False, timeout=30)
                with open(dest_path, 'wb') as f:
                    f.write(file_resp.content)
                break
                
    except Exception as e:
        print(f"Failed to scrape Afrobarometer data: {e}")

    file_path = os.path.join('data', 'raw', 'afrobarometer_nigeria.csv')

    if not os.path.exists(file_path):
        print(f"Warning: Afrobarometer data file not found at {file_path}. Skipping processing.")
        return None

    try:
        df = pd.read_csv(file_path)
        df_ng = df[df['country'].str.lower() == 'nigeria'].copy() if 'country' in df.columns else df.copy()

        if 'region' in df_ng.columns and 'round' in df_ng.columns:
            approval_col = 'approval_rating' if 'approval_rating' in df_ng.columns else df_ng.columns[-1]
            approval_by_region = df_ng.groupby(['round', 'region']).agg({
                approval_col: 'mean'
            }).reset_index()

            output_path = os.path.join('data', 'processed', 'afrobarometer_approval.csv')
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            approval_by_region.to_csv(output_path, index=False)
            print(f"Afrobarometer data processed and saved to {output_path}")

            return approval_by_region
        else:
            print("Warning: Required 'region' column not found in Afrobarometer data. Skipping.")
            return None

    except Exception as e:
        print(f"Error processing Afrobarometer data: {e}")
        return None

if __name__ == "__main__":
    process_afrobarometer_data()