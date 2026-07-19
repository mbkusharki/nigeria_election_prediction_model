"""
Data collection for Nigeria Watch security/conflict data.
REQUIRES: Manual download of Nigeria Watch datasets from nigeriawatch.org
Save relevant CSV files in data/raw/ directory
"""

import pandas as pd
import os

def process_nigeria_watch_data():
    """Process Nigeria Watch political violence data."""

    # Expected Nigeria Watch file
    file_path = os.path.join('data', 'raw', 'nigeria_watch_violence.csv')

    if not os.path.exists(file_path):
        print(f"Warning: Nigeria Watch data not found at {file_path}. Skipping Nigeria Watch processing.")
        return None

    try:
        # Load violence incident data
        df = pd.read_csv(file_path)

        # Validate required columns
        required_cols = ['date', 'state', 'lga', 'incident_type', 'fatalities']
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            raise ValueError(f"Required columns missing from Nigeria Watch data: {missing_cols}")

        # Process date column
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month

        # Aggregate violence by state and year
        state_violence = df.groupby(['state', 'year']).agg({
            'fatalities': 'sum',
            'incident_type': 'count'  # Total incidents
        }).reset_index()

        state_violence = state_violence.rename(columns={
            'incident_type': 'total_incidents',
            'fatalities': 'total_fatalities'
        })

        # Calculate violence intensity index (fatalities per incident)
        state_violence['violence_intensity'] = state_violence['total_fatalities'] / state_violence['total_incidents']

        # Aggregate by incident type
        incident_types = df.groupby(['state', 'year', 'incident_type']).size().reset_index(name='count')
        incident_pivot = incident_types.pivot_table(
            index=['state', 'year'],
            columns='incident_type',
            values='count',
            fill_value=0
        ).reset_index()

        # Merge with main violence data
        state_violence = state_violence.merge(incident_pivot, on=['state', 'year'], how='left')

        # Fill NaN values with 0
        state_violence = state_violence.fillna(0)

        # Save processed data
        output_path = os.path.join('data', 'processed', 'nigeria_watch_security_index.csv')
        state_violence.to_csv(output_path, index=False)
        print(f"Nigeria Watch security data processed and saved to {output_path}")

        return state_violence

    except Exception as e:
        raise ValueError(
            f"Error processing Nigeria Watch data: {e}. "
            "Please ensure the CSV file contains the expected columns and data structure."
        )

if __name__ == "__main__":
    process_nigeria_watch_data()