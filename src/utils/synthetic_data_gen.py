import os
import numpy as np
import logging
from pathlib import Path
import json

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Base directory setup
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_RAW = BASE_DIR / "data" / "raw" / "sentinel_synthetic"

def generate_synthetic_sentinel_data(num_samples=5, resolution=(128, 128), num_bands=12):
    """
    Generates synthetic multispectral data mimicking Sentinel-2 bands.
    Saves them as .npy files and a metadata JSON.
    """
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Generating {num_samples} synthetic Sentinel-2 samples...")
    
    metadata = []
    
    for i in range(num_samples):
        # Generate random values [0, 10000] to mimic Reflectance values (Digital Numbers)
        # We can add some "structure" like gradients to make it look less like pure noise
        sample_data = np.random.randint(0, 4000, size=(num_bands, *resolution), dtype=np.uint16)
        
        # Add a "cloud" layer (Band 10/11 often used for cirrus/clouds)
        # Lighten a patch to simulate a cloud
        if np.random.rand() > 0.5:
            sample_data[:, 20:60, 20:60] += 2000 
        
        file_name = f"S2A_MSIL2A_20231010T0510_{i:03d}.npy"
        file_path = DATA_RAW / file_name
        
        np.save(file_path, sample_data)
        
        # Create dummy metadata
        meta_entry = {
            "product_id": f"S2A_MSIL2A_20231010T0510_{i:03d}",
            "filename": file_name,
            "bands": num_bands,
            "resolution": resolution,
            "cloud_cover": float(np.random.uniform(0, 10)),
            "crs": "EPSG:32643"
        }
        metadata.append(meta_entry)
        
    # Save metadata summary
    with open(DATA_RAW / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    logger.info(f"Success: Synthetic data saved to {DATA_RAW}")

if __name__ == "__main__":
    generate_synthetic_sentinel_data()
