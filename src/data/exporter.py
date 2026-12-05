"""
Exporter - Exports all processed data to JSON for React frontend
Exports episodes, SHAP values, strategy briefings to JSON files in src/dashboard/public/data/
"""

import json
import pickle
import glob
from pathlib import Path
from typing import Dict, List, Optional
import logging
import numpy as np

from data.episode_builder import RaceEpisode, LapData

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EPISODES_DIR = Path("data/episodes")
EXPLANATIONS_DIR = Path("data/explanations")
DASHBOARD_DATA_DIR = Path("src/dashboard/public/data")
DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)


def export_episode_to_json(episode: RaceEpisode, driver: str) -> Dict:
    """
    Convert a RaceEpisode to JSON-serializable format
    """
    # Get laps for this driver
    driver_laps = [lap for lap in episode.laps if lap.driver == driver]
    
    laps_data = []
    for lap in driver_laps:
        lap_dict = {
            "lap": lap.lap_number,
            "actual_time": lap.lap_time,
            "predicted_time": lap.lap_time,  # Will be updated with twin prediction
            "compound": lap.compound,
            "tyre_life": lap.tyre_life,
            "fuel_kg": lap.fuel_kg,
            "track_temp": lap.track_temp,
            "air_temp": lap.air_temp,
            "rainfall": lap.rainfall,
            "deg_rate": lap.deg_rate,
            "position": lap.position
        }
        laps_data.append(lap_dict)
    
    # Get stints
    stints_data = []
    for stint in episode.stints:
        stint_dict = {
            "start_lap": stint.start_lap,
            "end_lap": stint.end_lap,
            "compound": stint.compound,
            "length": stint.length
        }
        stints_data.append(stint_dict)
    
    episode_dict = {
        "meta": {
            "circuit": episode.circuit,
            "driver": driver,
            "year": episode.year,
            "race_name": episode.race_name,
            "total_laps": episode.total_laps,
            "team": episode.team
        },
        "laps": laps_data,
        "stints": stints_data,
        "strategy_briefing": {
            "stints": stints_data,
            "risk_windows": _generate_risk_windows(stints_data, episode.total_laps),
            "competitors": _generate_competitor_data(episode, driver)
        }
    }
    
    return episode_dict


def _generate_risk_windows(stints: List[Dict], total_laps: int) -> List[Dict]:
    """Generate risk windows based on stint data"""
    risk_windows = []
    
    for stint in stints:
        stint_length = stint["end_lap"] - stint["start_lap"]
        
        # High risk in final 30% of stint
        high_risk_start = stint["start_lap"] + int(stint_length * 0.7)
        if high_risk_start < stint["end_lap"]:
            risk_windows.append({
                "lap_start": high_risk_start,
                "lap_end": stint["end_lap"],
                "level": "HIGH",
                "label": "Tyre Cliff Zone"
            })
        
        # Moderate risk in middle 30-70%
        mod_risk_start = stint["start_lap"] + int(stint_length * 0.3)
        mod_risk_end = stint["start_lap"] + int(stint_length * 0.7)
        if mod_risk_start < mod_risk_end:
            risk_windows.append({
                "lap_start": mod_risk_start,
                "lap_end": mod_risk_end,
                "level": "MODERATE",
                "label": "Degradation Increasing"
            })
    
    return risk_windows


def _generate_competitor_data(episode: RaceEpisode, focus_driver: str) -> List[Dict]:
    """Generate competitor threat analysis"""
    # Get unique drivers
    drivers = list(set([lap.driver for lap in episode.laps]))
    competitors = []
    
    for driver in drivers:
        if driver == focus_driver:
            continue
        
        # Get driver's strategy
        driver_laps = [lap for lap in episode.laps if lap.driver == driver]
        if not driver_laps:
            continue
        
        # Simple threat level based on position
        avg_position = np.mean([lap.position for lap in driver_laps])
        if avg_position <= 3:
            threat_level = "HIGH"
        elif avg_position <= 10:
            threat_level = "MEDIUM"
        else:
            threat_level = "LOW"
        
        # Get compounds used
        compounds = list(set([lap.compound for lap in driver_laps]))
        
        competitors.append({
            "driver": driver,
            "team": driver_laps[0].team if hasattr(driver_laps[0], 'team') else "Unknown",
            "predicted_strategy": f"{len(compounds)}-stop",
            "threat_level": threat_level
        })
    
    # Sort by threat level and return top 5
    threat_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    competitors.sort(key=lambda x: threat_order.get(x["threat_level"], 3))
    
    return competitors[:5]


def export_shap_values_to_json(race_key: str, driver: str) -> Optional[Dict]:
    """Load SHAP values and convert to JSON format"""
    shap_file = EXPLANATIONS_DIR / f"{race_key.replace(' ', '_')}_{driver}_shap.pkl"
    
    if not shap_file.exists():
        logger.warning(f"SHAP file not found: {shap_file}")
        return None
    
    with open(shap_file, 'rb') as f:
        shap_values_by_lap = pickle.load(f)
    
    # Convert to list format
    shap_data = []
    for lap, shap_values in shap_values_by_lap.items():
        shap_data.append({
            "lap": lap,
            "shap": shap_values.tolist()
        })
    
    return {"shap_values": shap_data}


def export_all_validation_episodes():
    """Export all validation episodes to JSON"""
    logger.info("Exporting validation episodes to JSON...")
    
    # Load validation episodes
    test_dir = EPISODES_DIR / "test"
    episode_files = list(test_dir.glob("*.pkl"))
    
    for episode_file in episode_files:
        with open(episode_file, 'rb') as f:
            episode = pickle.load(f)
        
        # Get unique drivers
        drivers = list(set([lap.driver for lap in episode.laps]))
        
        for driver in drivers:
            try:
                # Export episode data
                episode_dict = export_episode_to_json(episode, driver)
                
                # Add SHAP values if available
                race_key = f"{episode.year}_{episode.race_name}"
                shap_data = export_shap_values_to_json(race_key, driver)
                if shap_data:
                    episode_dict["shap_values"] = shap_data["shap_values"]
                
                # Save to JSON
                filename = f"{race_key.replace(' ', '_')}_{driver}.json"
                output_path = DASHBOARD_DATA_DIR / "episodes" / filename
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(output_path, 'w') as f:
                    json.dump(episode_dict, f, indent=2)
                
                logger.info(f"Exported {filename}")
            
            except Exception as e:
                logger.error(f"Error exporting {episode.race_name} {driver}: {e}")


def export_circuits_json():
    """Export circuits metadata JSON"""
    logger.info("Exporting circuits metadata...")
    
    circuits_data = {
        "silverstone": {
            "name": "Silverstone",
            "location": "United Kingdom",
            "laps": 52,
            "length": 5.891,
            "deg_profile": "HIGH",
            "sc_risk": "LOW",
            "avg_speed": 233,
            "corners": 18,
            "drs_zones": 2
        },
        "bahrain": {
            "name": "Bahrain International Circuit",
            "location": "Bahrain",
            "laps": 57,
            "length": 5.412,
            "deg_profile": "MEDIUM",
            "sc_risk": "MEDIUM",
            "avg_speed": 196,
            "corners": 15,
            "drs_zones": 3
        },
        "monza": {
            "name": "Autodromo Nazionale Monza",
            "location": "Italy",
            "laps": 53,
            "length": 5.793,
            "deg_profile": "LOW",
            "sc_risk": "LOW",
            "avg_speed": 261,
            "corners": 11,
            "drs_zones": 2
        }
    }
    
    output_path = DASHBOARD_DATA_DIR / "circuits.json"
    with open(output_path, 'w') as f:
        json.dump(circuits_data, f, indent=2)
    
    logger.info(f"Exported circuits.json")


def export_explanation_quality_results():
    """Export explanation quality evaluation results"""
    logger.info("Exporting explanation quality results...")
    
    results_file = Path("data/explanation_evaluation/explanation_quality_results.json")
    if results_file.exists():
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        output_path = DASHBOARD_DATA_DIR / "explanation_quality.json"
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Exported explanation_quality.json")
    else:
        logger.warning("Explanation quality results not found")


def main():
    """Main export pipeline"""
    logger.info("Starting data export for dashboard...")
    
    # Export validation episodes
    export_all_validation_episodes()
    
    # Export circuits metadata
    export_circuits_json()
    
    # Export explanation quality results
    export_explanation_quality_results()
    
    logger.info("Data export complete!")


if __name__ == "__main__":
    main()
