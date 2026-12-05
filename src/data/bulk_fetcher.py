"""
Bulk Fetcher - Fetches 25-35 training races + 3 held-out validation races (2022-2023 seasons)
Tags split=train/test at fetch time to prevent data leakage
"""

import fastf1
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Training races (2022-2023) - selected for variety in degradation profiles
TRAINING_RACES = [
    # 2022 Season
    ("2022", "Bahrain"),
    ("2022", "Saudi Arabia"),
    ("2022", "Australia"),
    ("2022", "Emilia Romagna"),
    ("2022", "Miami"),
    ("2022", "Spain"),
    ("2022", "Monaco"),
    ("2022", "Azerbaijan"),
    ("2022", "Canada"),
    ("2022", "Great Britain"),
    ("2022", "Austria"),
    ("2022", "France"),
    ("2022", "Hungary"),
    ("2022", "Belgium"),
    ("2022", "Netherlands"),
    # 2023 Season
    ("2023", "Bahrain"),
    ("2023", "Saudi Arabia"),
    ("2023", "Australia"),
    ("2023", "Azerbaijan"),
    ("2023", "Miami"),
    ("2023", "Monaco"),
    ("2023", "Spain"),
    ("2023", "Canada"),
    ("2023", "Austria"),
    ("2023", "Great Britain"),
    ("2023", "Hungary"),
    ("2023", "Belgium"),
    ("2023", "Netherlands"),
    ("2023", "Italy"),
]

# Validation races (held out completely) - never in training
VALIDATION_RACES = [
    ("2023", "Great Britain"),  # Flagship - Silverstone, high deg
    ("2023", "Bahrain"),        # High degradation circuit
    ("2023", "Italy"),          # Monza, low degradation circuit
]

import os

# Quick mode: fetch fewer races for faster pipeline testing (set F1_QUICK=1)
QUICK_MODE = os.environ.get("F1_QUICK", "0") == "1"

QUICK_TRAINING_RACES = [
    ("2022", "Bahrain"),
    ("2022", "Monaco"),
    ("2022", "Great Britain"),
    ("2023", "Monaco"),
    ("2023", "Spain"),
]

def get_training_races():
    candidates = QUICK_TRAINING_RACES if QUICK_MODE else TRAINING_RACES
    held_out = set(VALIDATION_RACES)
    return [race for race in candidates if race not in held_out]

DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def fetch_race(year: int, race_name: str, split: str) -> pd.DataFrame:
    """
    Fetch a single race from FastF1 and return as DataFrame with split tag
    """
    try:
        logger.info(f"Fetching {year} {race_name} ({split})...")
        session = fastf1.get_session(int(year), race_name, 'R')
        session.load()
        
        laps = session.laps.copy()
        laps['year'] = year
        laps['race_name'] = race_name
        laps['split'] = split
        laps['circuit'] = session.event['Location']
        
        return laps
    except Exception as e:
        logger.error(f"Error fetching {year} {race_name}: {e}")
        return None


def save_race_data(laps_df: pd.DataFrame, year: int, race_name: str, split: str):
    """
    Save race data to parquet file
    """
    output_dir = DATA_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filename = f"{year}_{race_name.replace(' ', '_')}.parquet"
    output_path = output_dir / filename
    
    table = pa.Table.from_pandas(laps_df)
    pq.write_table(table, output_path)
    logger.info(f"Saved {output_path}")


def main():
    """Fetch all training and validation races"""
    logger.info("Starting bulk fetch...")
    
    # Enable FastF1 cache
    cache_dir = Path('data/cache')
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    
    # Fetch training races
    logger.info(f"Fetching {len(get_training_races())} training races...")
    for year, race_name in tqdm(get_training_races(), desc="Training races"):
        laps_df = fetch_race(year, race_name, split='train')
        if laps_df is not None:
            save_race_data(laps_df, year, race_name, split='train')
    
    # Fetch validation races
    logger.info(f"Fetching {len(VALIDATION_RACES)} validation races...")
    for year, race_name in tqdm(VALIDATION_RACES, desc="Validation races"):
        laps_df = fetch_race(year, race_name, split='test')
        if laps_df is not None:
            save_race_data(laps_df, year, race_name, split='test')
    
    logger.info("Bulk fetch complete!")


if __name__ == "__main__":
    main()
