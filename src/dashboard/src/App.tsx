import { useState } from 'react'
import Configurator from './components/screens/Configurator'
import Briefing from './components/screens/Briefing'
import LiveRace from './components/screens/StrategistConsole'
import ResearchConsole from './components/screens/ResearchConsole'
import DigitalTwinInspector from './components/screens/DigitalTwinInspector'

type Screen = 'configurator' | 'briefing' | 'live-race'

interface RaceConfig {
  circuit: string
  driver: string
  startingPosition: number
  startingCompound: string
  weather: string
  trackTemp: number
  scProbability: number
  objective: string
}

function App() {
  const [currentScreen, setCurrentScreen] = useState<Screen>('live-race')
  const [raceConfig, setRaceConfig] = useState<RaceConfig | null>({ circuit: 'Silverstone', driver: 'NOR', startingPosition: 2, startingCompound: 'MEDIUM', weather: 'dry', trackTemp: 30, scProbability: 0, objective: 'race-time' })

  const handleConfigSubmit = (config: RaceConfig) => {
    setRaceConfig(config)
    setCurrentScreen('briefing')
  }

  const handleBriefingComplete = () => {
    setCurrentScreen('live-race')
  }

  const handleBackToConfig = () => {
    setCurrentScreen('configurator')
    setRaceConfig(null)
  }

  return (
    <div className="min-h-screen bg-f1-dark text-f1-light">
      {currentScreen === 'configurator' && (
        <Configurator onSubmit={handleConfigSubmit} />
      )}
      {currentScreen === 'briefing' && raceConfig && (
        <Briefing
          config={raceConfig}
          onProceed={handleBriefingComplete}
          onBack={handleBackToConfig}
        />
      )}
      {currentScreen === 'live-race' && raceConfig && (
        <LiveRace
          config={raceConfig}
          onBack={handleBackToConfig}
        />
      )}
    </div>
  )
}

// Preserve the earlier prototype for reference; research is the primary product.
export { App as PrototypeApp, ResearchConsole }
export default DigitalTwinInspector
