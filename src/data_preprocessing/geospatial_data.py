"""
Data collection for geospatial zoning data.
Attempts to download Nigeria shapefiles automatically if they are not present locally.
"""

import geopandas as gpd
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_preprocessing.data_download_utils import download_and_extract_zip

def load_geospatial_data():
    """Load geospatial data for Nigeria's states and LGAs."""

    shapefile_path = os.path.join('data', 'raw', 'gadm41_NGA_1.shp')

    if not os.path.exists(shapefile_path):
        print(f"Geospatial shapefile not found at {shapefile_path}. Attempting automatic download.")
        try:
            download_and_extract_zip(
                'https://geodata.ucdavis.edu/gadm/gadm4.1/shp/gadm41_NGA_shp.zip',
                os.path.join('data', 'raw')
            )
            print("Downloaded and extracted GADM Nigeria shapefile archive.")
        except Exception as e:
            print(f"Warning: Could not automatically download GADM shapefile: {e}")

    if not os.path.exists(shapefile_path):
        print(f"Warning: Nigeria shapefile still missing at {shapefile_path}. Skipping geospatial processing.")
        return None

    try:
        # Load shapefile
        gdf = gpd.read_file(shapefile_path)

        # Validate that it contains Nigerian states
        if 'NAME_1' not in gdf.columns and 'NAME_0' not in gdf.columns:
            raise ValueError("Shapefile does not contain expected administrative boundary columns.")

        # Filter for Nigeria if multiple countries
        if 'NAME_0' in gdf.columns:
            gdf = gdf[gdf['NAME_0'] == 'Nigeria'].copy()

        # Assuming the shapefile has state boundaries (NAME_1 column)
        if 'NAME_1' in gdf.columns:
            # Rename for consistency
            gdf = gdf.rename(columns={'NAME_1': 'state'})

        # Save as GeoJSON for easier use
        output_path = os.path.join('data', 'processed', 'nigeria_states.geojson')
        gdf.to_file(output_path, driver='GeoJSON')
        print(f"Geospatial data saved to {output_path}")

        return gdf

    except Exception as e:
        print(f"Warning: Error processing geospatial data: {e}")
        return None

if __name__ == "__main__":
    load_geospatial_data()