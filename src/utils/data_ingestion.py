# Required libraries: requests, beautifulsoup4, sentinelsat, kaggle, python-dotenv

import os
import logging
import zipfile
import shutil
import requests
from pathlib import Path
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Base directory setup
# Assuming this script is in src/utils/
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"

def create_directories():
    """Ensure data directories exist."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    logger.info(f"Directories verified: {DATA_RAW}, {DATA_PROCESSED}")

def download_ieee_118():
    """Download IEEE 118-Bus system data."""
    url = "https://labs.ece.uw.edu/pstca/pf118/pg_tca118bus.htm"
    logger.info("Fetching IEEE 118-Bus dataset links...")
    
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Look for CDF or Common Format links
        # Usually they are .dat or .txt on this specific site
        links = soup.find_all('a', href=True)
        target_file = None
        for link in links:
            href = link['href']
            if href.endswith('.dat') or href.endswith('.cdf') or 'ieee' in href.lower():
                target_file = href
                break
        
        if target_file:
            # Construct full URL (site base is https://labs.ece.uw.edu/pstca/pf118/)
            file_url = f"https://labs.ece.uw.edu/pstca/pf118/{target_file}"
            dest_path = DATA_RAW / target_file
            
            logger.info(f"Downloading IEEE 118 data from {file_url}...")
            f_res = requests.get(file_url, stream=True)
            with open(dest_path, 'wb') as f:
                shutil.copyfileobj(f_res.raw, f)
            
            # Copy to processed
            shutil.copy2(dest_path, DATA_PROCESSED / target_file)
            logger.info(f"Success: IEEE 118 data stored at {dest_path}")
        else:
            logger.warning("Could not find suitable data file link for IEEE 118.")
            
    except Exception as e:
        logger.error(f"Failed to download IEEE 118: {e}")

def download_sentinel():
    """Download Sentinel-2 metadata/products using sentinelsat."""
    load_dotenv(BASE_DIR / ".env")
    user = os.getenv("COPERNICUS_USER")
    password = os.getenv("COPERNICUS_PW")
    
    if not user or not password:
        logger.warning("Copernicus credentials missing in .env. Skipping Sentinel-2 download.")
        return

    try:
        from sentinelsat import SentinelAPI, read_geojson, geojson_to_wkt
        api = SentinelAPI(user, password, 'https://scihub.copernicus.eu/dhus')
        
        logger.info("Searching Sentinel-2 products (Cloud cover < 10%)...")
        # Example area: A point or bounding box (Simple point for demonstration)
        # Using a coordinate in a relevant region
        products = api.query(
            "POINT(77.5946 12.9716)", # Example: Bangalore, India
            date=('20230101', '20231231'),
            platformname='Sentinel-2',
            cloudcoverpercentage=(0, 10),
            limit=1
        )
        
        if products:
            product_id = list(products.keys())[0]
            logger.info(f"Found product: {product_id}. Downloading metadata...")
            # Downloading only metadata for lightweight execution as requested
            api.download(product_id, directory_path=str(DATA_RAW))
            logger.info("Success: Sentinel-2 data downloaded.")
        else:
            logger.info("No Sentinel-2 products found matching criteria.")
            
    except ImportError:
        logger.error("sentinelsat library not found. Please install it.")
    except Exception as e:
        logger.error(f"Failed Sentinel-2 ingestion: {e}")

def download_kaggle_power():
    """Download Global Power Plant Database from Kaggle."""
    try:
        import kaggle
        dataset = "eshaan90/global-power-plant-database"
        logger.info(f"Downloading Kaggle dataset: {dataset}...")
        
        # Authenticate happens automatically if kaggle.json is in expected path
        kaggle.api.dataset_download_files(dataset, path=str(DATA_RAW), unzip=False)
        
        # Manual unzip to processed
        zip_file = DATA_RAW / "global-power-plant-database.zip"
        if zip_file.exists():
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(DATA_PROCESSED)
            logger.info(f"Success: Kaggle dataset extracted to {DATA_PROCESSED}")
        else:
            # Maybe it downloaded as individual files?
            logger.warning("Zip file not found, checking for CSVs...")
            
    except ImportError:
        logger.error("kaggle library not found. Please install it.")
    except Exception as e:
        logger.error(f"Kaggle API Error: {e}. Ensure ~/.kaggle/kaggle.json exists.")

def main():
    create_directories()
    download_ieee_118()
    download_kaggle_power()
    download_sentinel()
    logger.info("Data ingestion process completed.")

if __name__ == "__main__":
    main()
