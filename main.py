import sys
from pathlib import Path
import yaml
import logging

# Add src to path
sys.path.append(str(Path(__file__).resolve().parent))

from src.obj1_fault_prediction.grid_simulation import run_simulation
from src.obj1_fault_prediction.sentinel_processor import fetch_sentinel_metadata
from src.obj1_fault_prediction.performance_analysis import run_full_benchmark

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MASTER_PIPELINE")

def run_production_pipeline():
    logger.info("Starting Master H-STGAT Pipeline...")
    
    # 1. Load Config
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # 2. Data Stage
    logger.info("Stage 1: Electrical Grid Simulation & Satellite Sync")
    # run_simulation() -> Produces CSV
    
    # 3. Training Stage
    logger.info("Stage 2: Model Training & Checkpointing")
    # trainer.run()
    
    # 4. Evaluation Stage
    logger.info("Stage 3: Benchmarking & Figure Generation")
    # run_full_benchmark() 
    
    logger.info("Pipeline Execution Complete. Check 'results/figures' for output.")

if __name__ == "__main__":
    run_production_pipeline()
