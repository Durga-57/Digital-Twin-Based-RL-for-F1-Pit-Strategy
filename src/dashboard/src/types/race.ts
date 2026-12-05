export interface RaceConfig {
  circuit: string
  driver: string
  startingPosition: number
  startingCompound: string
  weather: string
  trackTemp: number
  scProbability: number
  objective: string
}

export interface LapData {
  lap: number
  actual_time: number
  predicted_time: number
  compound: string
  tyre_life: number
  fuel_kg: number
  track_temp: number
  air_temp: number
  rainfall: boolean
  deg_rate: number
  position: number
}

export interface Stint {
  start_lap: number
  end_lap: number
  compound: string
  length: number
}

export interface RiskWindow {
  lap_start: number
  lap_end: number
  level: string
  label: string
}

export interface Competitor {
  driver: string
  team: string
  predicted_strategy: string
  threat_level: string
}

export interface StrategyBriefing {
  stints: Stint[]
  risk_windows: RiskWindow[]
  competitors: Competitor[]
}

export interface EpisodeData {
  meta: {
    circuit: string
    driver: string
    year: number
    race_name: string
    total_laps: number
    team: string
  }
  laps: LapData[]
  stints: Stint[]
  strategy_briefing: StrategyBriefing
  shap_values?: Array<{
    lap: number
    shap: number[]
  }>
}
