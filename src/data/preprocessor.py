"""
Preprocessor - Cleans data, removes in/out laps and SC-affected laps, 
encodes compounds, computes fuel-corrected lap time, joins weather
"""

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Compound encoding
COMPOUND_MAP = {
    'SOFT': 0,
    'MEDIUM': 1,
    'HARD': 2,
    'INTERMEDIATE': 3,
    'WET': 4
}

COMPOUND_REVERSE_MAP = {v: k for k, v in COMPOUND_MAP.items()}


def remove_in_out_laps(laps_df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove in-laps (laps before pit) and out-laps (laps after pit)
    Also remove laps marked as 'InLap' or 'OutLap' in FastF1
    """
    # Remove FastF1 marked in/out laps
    for column in ('PitOut', 'PitIn'):
        if column in laps_df:
            laps_df = laps_df[~laps_df[column].fillna(False)]
    
    # Remove laps with pit stops (PitOutTime or PitInTime not null)
    laps_df = laps_df[laps_df['PitOutTime'].isna()]
    laps_df = laps_df[laps_df['PitInTime'].isna()]
    
    return laps_df


def remove_sc_laps(laps_df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove Safety Car affected laps
    """
    # Remove laps where 'TrackStatus' is not '1' (1 = green flag)
    if 'TrackStatus' in laps_df.columns:
        laps_df = laps_df[laps_df['TrackStatus'] == '1']
    
    return laps_df


def encode_compounds(laps_df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode compound names to integers
    """
    laps_df['compound_encoded'] = laps_df['Compound'].map(COMPOUND_MAP)
    
    # Handle unknown compounds
    laps_df['compound_encoded'] = laps_df['compound_encoded'].fillna(-1)
    
    return laps_df


def compute_fuel_corrected_lap_time(laps_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute fuel-corrected lap time
    Assumes ~0.03s per kg of fuel (F1 standard approximation)
    """
    # Estimate fuel load: starting with ~110kg, burning ~2.5kg per lap
    laps_df['fuel_load'] = (110 - (laps_df['LapNumber'] - 1) * 2.5).clip(lower=0)
    
    # Fuel correction: 0.03s per kg
    laps_df['fuel_correction'] = laps_df['fuel_load'] * 0.03
    
    # Convert LapTime to seconds if it's timedelta
    if pd.api.types.is_timedelta64_dtype(laps_df['LapTime']):
        laps_df['lap_time_seconds'] = laps_df['LapTime'].dt.total_seconds()
    else:
        laps_df['lap_time_seconds'] = laps_df['LapTime']
    
    # Fuel-corrected lap time
    laps_df['fuel_corrected_time'] = laps_df['lap_time_seconds'] - laps_df['fuel_correction']
    
    return laps_df


def join_weather(laps_df: pd.DataFrame, weather_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Join weather data to laps
    If weather_df not provided, extract from laps data if available
    """
    if weather_df is not None:
        laps_df = laps_df.merge(weather_df, on=['year', 'race_name', 'LapNumber'], how='left')
    elif 'AirTemp' in laps_df.columns:
        # Weather already in laps data
        pass
    else:
        # Fill with defaults if no weather data
        laps_df['AirTemp'] = 25.0
        laps_df['TrackTemp'] = 35.0
        laps_df['Humidity'] = 40.0
        laps_df['Rainfall'] = False
    
    return laps_df


def compute_degradation_rate(laps_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute lap time degradation rate per stint
    """
    laps_df = laps_df.sort_values(['Driver', 'LapNumber'])
    
    # Group by driver and stint (compound changes indicate new stint)
    laps_df['stint_id'] = laps_df['Stint']
    
    # Compute lap time delta within stint
    laps_df['lap_time_delta'] = laps_df.groupby(['Driver', 'stint_id'])['fuel_corrected_time'].diff()
    
    # Smooth degradation rate (rolling average of 3 laps)
    laps_df['deg_rate'] = laps_df.groupby(['Driver', 'stint_id'])['lap_time_delta'].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )
    
    return laps_df


def preprocess_race(laps_df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline for a single race
    """
    logger.info("Preprocessing race data...")
    
    # Remove problematic laps
    laps_df = remove_in_out_laps(laps_df).copy()
    laps_df = remove_sc_laps(laps_df)
    
    # Encode compounds
    laps_df = encode_compounds(laps_df)
    
    # Compute fuel-corrected lap time
    laps_df = compute_fuel_corrected_lap_time(laps_df)
    
    # Join weather
    laps_df = join_weather(laps_df)
    
    # Compute degradation rate
    laps_df = compute_degradation_rate(laps_df)
    
    # Remove rows with missing critical data
    laps_df = laps_df.dropna(subset=['lap_time_seconds', 'compound_encoded', 'TyreLife', 'Position', 'Stint'])
    laps_df = laps_df[laps_df['compound_encoded'] >= 0]
    laps_df['deg_rate'] = laps_df['deg_rate'].fillna(0.)
    
    logger.info(f"Preprocessing complete. {len(laps_df)} laps remaining.")
    
    return laps_df


def load_and_preprocess_race(year: int, race_name: str, split: str) -> pd.DataFrame:
    """
    Load raw race data and preprocess it
    """
    filename = f"{year}_{race_name.replace(' ', '_')}.parquet"
    input_path = DATA_DIR / split / filename
    
    if not input_path.exists():
        logger.warning(f"File not found: {input_path}")
        return None
    
    # Load raw data
    table = pq.read_table(input_path)
    laps_df = table.to_pandas()
    
    # Preprocess
    laps_df = preprocess_race(laps_df)
    
    return laps_df


def save_preprocessed_data(laps_df: pd.DataFrame, year: int, race_name: str, split: str):
    """
    Save preprocessed data to parquet
    """
    output_dir = PROCESSED_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filename = f"{year}_{race_name.replace(' ', '_')}_processed.parquet"
    output_path = output_dir / filename
    
    table = pa.Table.from_pandas(laps_df)
    pq.write_table(table, output_path)
    logger.info(f"Saved preprocessed data to {output_path}")


def main():
    """Preprocess all training and validation races"""
    from src.data.bulk_fetcher import get_training_races, VALIDATION_RACES
    
    logger.info("Starting preprocessing...")
    
    # Process training races
    for year, race_name in get_training_races():
        laps_df = load_and_preprocess_race(year, race_name, split='train')
        if laps_df is not None:
            save_preprocessed_data(laps_df, year, race_name, split='train')
    
    # Process validation races
    for year, race_name in VALIDATION_RACES:
        laps_df = load_and_preprocess_race(year, race_name, split='test')
        if laps_df is not None:
            save_preprocessed_data(laps_df, year, race_name, split='test')
    
    logger.info("Preprocessing complete!")


if __name__ == "__main__":
    main()
