"""
Data preprocessing script for economic indicators from World Bank API.
Fetches GDP per capita, inflation, unemployment data for Nigeria.
REQUIRES: Internet connection. No API key needed.
"""

import wbgapi as wb
import pandas as pd
import os
import requests

def collect_world_bank_data():
    """Collect economic data from World Bank API."""
    try:
        # Test internet connection
        requests.get('https://api.worldbank.org/v2/', timeout=10)
    except requests.exceptions.RequestException:
        raise ConnectionError(
            "No internet connection. World Bank API requires internet access. "
            "Please check your connection and try again."
        )

    # Define indicators
    indicators = {
        'NY.GDP.PCAP.CD': 'gdp_per_capita',
        'FP.CPI.TOTL.ZG': 'inflation',
        'SL.UEM.TOTL.ZS': 'unemployment'
    }

    try:
        # Fetch data for Nigeria from 1999 to 2026
        df = wb.data.DataFrame(list(indicators.keys()),
                              economy='NGA',
                              time=range(1999, 2027))

        # Rename columns
        df.columns = [indicators.get('.'.join(col.split('.')[:3]), col) if len(col.split('.')) >= 3 else col
                      for col in df.columns]

        # Reset index and clean
        df = df.reset_index()
        df = df.rename(columns={'economy': 'country', 'time': 'year'})

        # Save to CSV
        output_path = os.path.join('data', 'raw', 'world_bank_economic_data.csv')
        df.to_csv(output_path, index=False)
        print(f"World Bank data saved to {output_path}")

        return df
    except Exception as e:
        raise ConnectionError(
            f"Failed to fetch World Bank data: {e}. "
            "This may be due to API issues or network problems. "
            "No mock data will be generated."
        )

if __name__ == "__main__":
    collect_world_bank_data()