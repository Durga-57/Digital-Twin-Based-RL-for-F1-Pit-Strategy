"""
Episode Builder - Converts processed data into RaceEpisode objects
RaceEpisode is the primary data structure used by downstream components
"""

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import pickle
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
EPISODES_DIR = Path("data/episodes")


@dataclass
class LapData:
    """Data for a single lap"""
    lap_number: int
    driver: str
    compound: str
    compound_encoded: int
    tyre_life: int
    lap_time: float
    fuel_corrected_time: float
    fuel_kg: float
    track_temp: float
    air_temp: float
    rainfall: bool
    deg_rate: float
    position: int
    stint_id: int
    
    # Derived fields
    is_pit_lap: bool = False
    pit_compound: Optional[str] = None


@dataclass
class Stint:
    """A tyre stint (continuous period on same compound)"""
    start_lap: int
    end_lap: int
    compound: str
    compound_encoded: int
    laps: List[LapData] = field(default_factory=list)
    
    @property
    def length(self) -> int:
        return self.end_lap - self.start_lap + 1


@dataclass
class RaceEpisode:
    """Complete race data for a single driver"""
    year: int
    race_name: str
    circuit: str
    driver: str
    driver_number: int
    team: str
    total_laps: int
    
    # Lap data
    laps: List[LapData] = field(default_factory=list)
    stints: List[Stint] = field(default_factory=list)
    
    # Metadata
    split: str = 'train'  # 'train' or 'test'
    
    # Derived statistics
    avg_lap_time: float = 0.0
    total_race_time: float = 0.0
    pit_stops: int = 0
    
    def __post_init__(self):
        """Compute derived statistics"""
        if self.laps:
            self.avg_lap_time = np.mean([lap.lap_time for lap in self.laps])
            self.total_race_time = sum([lap.lap_time for lap in self.laps])
            self.pit_stops = len([lap for lap in self.laps if lap.is_pit_lap])
    
    def get_lap(self, lap_number: int) -> Optional[LapData]:
        """Get lap data by lap number"""
        for lap in self.laps:
            if lap.lap_number == lap_number:
                return lap
        return None
    
    def get_stint_at_lap(self, lap_number: int) -> Optional[Stint]:
        """Get the stint that contains the given lap"""
        for stint in self.stints:
            if stint.start_lap <= lap_number <= stint.end_lap:
                return stint
        return None


def build_stints(laps: List[LapData]) -> List[Stint]:
    """
    Build stints from lap data based on compound changes
    """
    if not laps:
        return []
    
    stints = []
    current_stint_laps = []
    current_compound = laps[0].compound
    start_lap = laps[0].lap_number
    
    for lap in laps:
        if current_stint_laps and lap.stint_id != current_stint_laps[-1].stint_id:
            # End current stint
            stint = Stint(
                start_lap=start_lap,
                end_lap=lap.lap_number - 1,
                compound=current_compound,
                compound_encoded=lap.compound_encoded,
                laps=current_stint_laps.copy()
            )
            stints.append(stint)
            
            # Start new stint
            current_stint_laps = []
            current_compound = lap.compound
            start_lap = lap.lap_number
        
        current_stint_laps.append(lap)
    
    # Add final stint
    if current_stint_laps:
        stint = Stint(
            start_lap=start_lap,
            end_lap=current_stint_laps[-1].lap_number,
            compound=current_compound,
            compound_encoded=current_stint_laps[0].compound_encoded,
            laps=current_stint_laps
        )
        stints.append(stint)
    
    return stints


def laps_to_lap_data(laps_df: pd.DataFrame) -> List[LapData]:
    """
    Convert DataFrame rows to LapData objects
    """
    lap_data_list = []
    
    for _, row in laps_df.iterrows():
        lap_data = LapData(
            lap_number=int(row['LapNumber']),
            driver=row['Driver'],
            compound=row['Compound'],
            compound_encoded=int(row['compound_encoded']),
            tyre_life=int(row.get('TyreLife', 0)),
            lap_time=float(row['lap_time_seconds']),
            fuel_corrected_time=float(row['fuel_corrected_time']),
            fuel_kg=float(row.get('fuel_load', 110 - (row['LapNumber'] - 1) * 2.5)),
            track_temp=float(row.get('TrackTemp', 35.0)),
            air_temp=float(row.get('AirTemp', 25.0)),
            rainfall=bool(row.get('Rainfall', False)),
            deg_rate=float(row.get('deg_rate', 0.0)),
            position=int(row.get('Position', 0)),
            stint_id=int(row.get('stint_id', 0))
        )
        lap_data_list.append(lap_data)
    
    return lap_data_list


def build_episode_from_dataframe(laps_df: pd.DataFrame, driver: str) -> RaceEpisode:
    """
    Build a RaceEpisode from a DataFrame of laps for a single driver
    """
    # Get metadata
    year = int(laps_df['year'].iloc[0])
    race_name = laps_df['race_name'].iloc[0]
    circuit = laps_df['circuit'].iloc[0]
    split = laps_df['split'].iloc[0]
    
    # Get driver info
    driver_row = laps_df[laps_df['Driver'] == driver].iloc[0]
    driver_number = int(driver_row.get('DriverNumber', 0))
    team = driver_row.get('Team', 'Unknown')
    total_laps = int(laps_df['LapNumber'].max())
    
    # Filter laps for this driver
    driver_laps_df = laps_df[laps_df['Driver'] == driver].sort_values('LapNumber')
    
    # Convert to LapData objects
    laps = laps_to_lap_data(driver_laps_df)
    
    # Build stints
    stints = build_stints(laps)
    
    # Create episode
    episode = RaceEpisode(
        year=year,
        race_name=race_name,
        circuit=circuit,
        driver=driver,
        driver_number=driver_number,
        team=team,
        total_laps=total_laps,
        laps=laps,
        stints=stints,
        split=split
    )
    
    return episode


def load_preprocessed_race(year: int, race_name: str, split: str) -> Optional[pd.DataFrame]:
    """
    Load preprocessed race data
    """
    filename = f"{year}_{race_name.replace(' ', '_')}_processed.parquet"
    input_path = PROCESSED_DIR / split / filename
    
    if not input_path.exists():
        logger.warning(f"Preprocessed file not found: {input_path}")
        return None
    
    table = pq.read_table(input_path)
    laps_df = table.to_pandas()
    
    return laps_df


def build_episodes_for_race(year: int, race_name: str, split: str) -> List[RaceEpisode]:
    """
    Build RaceEpisode objects for all drivers in a race
    """
    laps_df = load_preprocessed_race(year, race_name, split)
    if laps_df is None:
        return []
    
    # Get unique drivers
    drivers = laps_df['Driver'].unique()
    
    episodes = []
    for driver in drivers:
        try:
            episode = build_episode_from_dataframe(laps_df, driver)
            episodes.append(episode)
        except Exception as e:
            logger.error(f"Error building episode for {driver}: {e}")
    
    logger.info(f"Built {len(episodes)} episodes for {year} {race_name}")
    return episodes


def save_episode(episode: RaceEpisode, split: str):
    """
    Save a RaceEpisode to pickle file
    """
    output_dir = EPISODES_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filename = f"{episode.year}_{episode.race_name.replace(' ', '_')}_{episode.driver}.pkl"
    output_path = output_dir / filename
    
    with open(output_path, 'wb') as f:
        pickle.dump(episode, f)
    
    logger.info(f"Saved episode to {output_path}")


def main():
    """Build episodes for all training and validation races"""
    from src.data.bulk_fetcher import get_training_races, VALIDATION_RACES
    
    logger.info("Building episodes...")
    
    # Build training episodes
    for year, race_name in get_training_races():
        episodes = build_episodes_for_race(year, race_name, split='train')
        for episode in episodes:
            save_episode(episode, split='train')
    
    # Build validation episodes
    for year, race_name in VALIDATION_RACES:
        episodes = build_episodes_for_race(year, race_name, split='test')
        for episode in episodes:
            save_episode(episode, split='test')
    
    logger.info("Episode building complete!")


if __name__ == "__main__":
    main()
