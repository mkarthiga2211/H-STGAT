import os
import numpy as np
import pandas as pd
from sentinelsat import SentinelAPI
from dotenv import load_dotenv
from pathlib import Path

# Load credentials
BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

def assign_synthetic_coordinates(net_buses):
    """
    Maps IEEE 118 buses to a synthetic bounding box in California's Central Valley.
    Approx Bbox: Lat [36.0, 38.0], Lon [-121.0, -119.0]
    """
    num_buses = len(net_buses)
    
    # Generate deterministic but distributed coordinates
    lats = np.linspace(36.0, 38.0, num_buses)
    lons = np.linspace(-121.0, -119.0, num_buses)
    
    # Shuffle slightly to avoid a perfect line
    np.random.seed(42)
    np.random.shuffle(lats)
    np.random.shuffle(lons)
    
    coords_df = pd.DataFrame({
        'bus_id': net_buses.index,
        'latitude': lats,
        'longitude': lons
    })
    
    print(f"Assigned geospatial coordinates to {num_buses} buses.")
    return coords_df

def fetch_sentinel_metadata(lat, lon):
    """
    Searches for Sentinel-2 tiles containing the specific coordinate.
    Returns metadata summary.
    """
    user = os.getenv("COPERNICUS_USER")
    pw = os.getenv("COPERNICUS_PW")
    
    if not user or not pw:
        # Fallback to dummy data if no credentials
        return {"product_id": "DUMMY_S2_TILE", "cloud_cover": 5.0, "status": "Mocked"}

    try:
        api = SentinelAPI(user, pw, 'https://scihub.copernicus.eu/dhus')
        point = f"POINT({lon} {lat})"
        products = api.query(point, 
                             platformname='Sentinel-2', 
                             cloudcoverpercentage=(0, 10),
                             limit=1)
        
        if products:
            p_id = list(products.keys())[0]
            return products[p_id]
        return None
    except Exception as e:
        print(f"Metadata fetch error: {e}")
        return None

def calculate_ndvi(red_band, nir_band):
    """
    Calculates Normalized Difference Vegetation Index.
    Formula: (NIR - Red) / (NIR + Red)
    """
    # Ensure float for division
    red = red_band.astype(float)
    nir = nir_band.astype(float)
    
    # Prevent division by zero
    denominator = nir + red
    denominator[denominator == 0] = 1e-10
    
    ndvi = (nir - red) / denominator
    return ndvi

if __name__ == "__main__":
    # Test script with dummy range
    test_buses = pd.DataFrame(index=range(118))
    coords = assign_synthetic_coordinates(test_buses)
    print(coords.head())
    
    # Sample calculation
    r = np.random.rand(10, 10)
    n = np.random.rand(10, 10)
    print(f"Mean NDVI: {calculate_ndvi(r, n).mean()}")
