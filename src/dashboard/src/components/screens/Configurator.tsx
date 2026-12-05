import { useState } from 'react'
import { Play, Settings } from 'lucide-react'
import type { RaceConfig } from '../../types/race'

interface ConfiguratorProps {
  onSubmit: (config: RaceConfig) => void
}

const circuits = [
  { id: 'silverstone', name: 'Silverstone', laps: 52, deg: 'HIGH', scRisk: 'LOW', avgSpeed: 233 },
  { id: 'bahrain', name: 'Bahrain', laps: 57, deg: 'MEDIUM', scRisk: 'MEDIUM', avgSpeed: 196 },
  { id: 'monza', name: 'Monza', laps: 53, deg: 'LOW', scRisk: 'LOW', avgSpeed: 261 }
]

const drivers = ['VER', 'HAM', 'LEC', 'NOR', 'RUS', 'SAI', 'ALO', 'PIA', 'GAS', 'OCO', 'MAG', 'HUL', 'ZHO', 'BOT', 'TSU', 'ALB', 'RIC', 'STR', 'SAR', 'LOG']

export default function Configurator({ onSubmit }: ConfiguratorProps) {
  const [selectedCircuit, setSelectedCircuit] = useState('silverstone')
  const [selectedDriver, setSelectedDriver] = useState('VER')
  const [startingPosition, setStartingPosition] = useState(1)
  const [startingCompound, setStartingCompound] = useState('MEDIUM')
  const [weather, setWeather] = useState('DRY')
  const [trackTemp, setTrackTemp] = useState(35)
  const [scProbability, setScProbability] = useState(20)
  const [objective, setObjective] = useState('PODIUM')

  const handleSubmit = () => {
    onSubmit({
      circuit: selectedCircuit,
      driver: selectedDriver,
      startingPosition,
      startingCompound,
      weather,
      trackTemp,
      scProbability,
      objective
    })
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-f1-dark to-black p-8">
      <div className="max-w-7xl mx-auto">
        <header className="mb-12 text-center">
          <h1 className="text-5xl font-bold text-white mb-2">F1 STRATEGY SIMULATOR</h1>
          <p className="text-f1-gray text-lg">Explainable Digital Twin for Pit Stop Optimization</p>
        </header>

        <div className="grid grid-cols-2 gap-8 mb-8">
          {/* Circuit Selection */}
          <div className="bg-f1-gray/20 rounded-lg p-6 border border-f1-gray/30">
            <h2 className="text-xl font-semibold text-white mb-4 flex items-center gap-2">
              <Settings className="w-5 h-5" />
              Select Circuit
            </h2>
            <div className="grid grid-cols-3 gap-4">
              {circuits.map((circuit) => (
                <button
                  key={circuit.id}
                  onClick={() => setSelectedCircuit(circuit.id)}
                  className={`p-4 rounded-lg border-2 transition-all ${
                    selectedCircuit === circuit.id
                      ? 'border-f1-red bg-f1-red/10 scale-105'
                      : 'border-f1-gray/30 hover:border-f1-gray/50'
                  }`}
                >
                  <div className="text-white font-bold mb-2">{circuit.name}</div>
                  <div className="text-xs text-f1-gray space-y-1">
                    <div>{circuit.laps} LAPS</div>
                    <div>{circuit.deg} DEG</div>
                    <div>{circuit.scRisk} SC RISK</div>
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Team & Grid */}
          <div className="bg-f1-gray/20 rounded-lg p-6 border border-f1-gray/30">
            <h2 className="text-xl font-semibold text-white mb-4">Team & Grid</h2>
            <div className="space-y-4">
              <div>
                <label className="text-sm text-f1-gray mb-2 block">Driver</label>
                <select
                  value={selectedDriver}
                  onChange={(e) => setSelectedDriver(e.target.value)}
                  className="w-full bg-f1-dark border border-f1-gray/30 rounded p-2 text-white"
                >
                  {drivers.map((driver) => (
                    <option key={driver} value={driver}>{driver}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-sm text-f1-gray mb-2 block">Starting Position</label>
                <div className="grid grid-cols-10 gap-1">
                  {Array.from({ length: 20 }, (_, i) => i + 1).map((pos) => (
                    <button
                      key={pos}
                      onClick={() => setStartingPosition(pos)}
                      className={`p-2 rounded text-sm ${
                        startingPosition === pos
                          ? 'bg-f1-red text-white'
                          : 'bg-f1-gray/20 text-f1-gray hover:bg-f1-gray/30'
                      }`}
                    >
                      P{pos}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label className="text-sm text-f1-gray mb-2 block">Starting Compound</label>
                <div className="flex gap-2">
                  {['SOFT', 'MEDIUM', 'HARD'].map((compound) => (
                    <button
                      key={compound}
                      onClick={() => setStartingCompound(compound)}
                      className={`flex-1 p-3 rounded ${
                        startingCompound === compound
                          ? 'bg-f1-red text-white'
                          : 'bg-f1-gray/20 text-f1-gray hover:bg-f1-gray/30'
                      }`}
                    >
                      {compound}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Conditions */}
          <div className="bg-f1-gray/20 rounded-lg p-6 border border-f1-gray/30">
            <h2 className="text-xl font-semibold text-white mb-4">Conditions</h2>
            <div className="space-y-4">
              <div>
                <label className="text-sm text-f1-gray mb-2 block">Weather</label>
                <div className="grid grid-cols-3 gap-2">
                  {['DRY', 'RAIN', 'HEAT'].map((w) => (
                    <button
                      key={w}
                      onClick={() => setWeather(w)}
                      className={`p-3 rounded ${
                        weather === w
                          ? 'bg-f1-red text-white'
                          : 'bg-f1-gray/20 text-f1-gray hover:bg-f1-gray/30'
                      }`}
                    >
                      {w === 'DRY' ? '☀ DRY' : w === 'RAIN' ? '🌧 RAIN' : '🌡 HEAT'}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label className="text-sm text-f1-gray mb-2 block">
                  Track Temperature: {trackTemp}°C
                </label>
                <input
                  type="range"
                  min="20"
                  max="55"
                  value={trackTemp}
                  onChange={(e) => setTrackTemp(Number(e.target.value))}
                  className="w-full"
                />
              </div>
              <div>
                <label className="text-sm text-f1-gray mb-2 block">
                  Safety Car Probability: {scProbability}%
                </label>
                <input
                  type="range"
                  min="0"
                  max="50"
                  value={scProbability}
                  onChange={(e) => setScProbability(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            </div>
          </div>

          {/* Strategy Objective */}
          <div className="bg-f1-gray/20 rounded-lg p-6 border border-f1-gray/30">
            <h2 className="text-xl font-semibold text-white mb-4">Strategy Objective</h2>
            <div className="space-y-4">
              <button
                onClick={() => setObjective('PODIUM')}
                className={`w-full p-6 rounded-lg text-left ${
                  objective === 'PODIUM'
                    ? 'bg-f1-red text-white border-2 border-f1-red'
                    : 'bg-f1-gray/20 text-f1-gray border-2 border-f1-gray/30 hover:border-f1-gray/50'
                }`}
              >
                <div className="font-bold text-lg">MAXIMIZE PODIUM CHANCE</div>
                <div className="text-sm opacity-80">Aggressive timing for optimal result</div>
              </button>
              <button
                onClick={() => setObjective('POINTS')}
                className={`w-full p-6 rounded-lg text-left ${
                  objective === 'POINTS'
                    ? 'bg-f1-red text-white border-2 border-f1-red'
                    : 'bg-f1-gray/20 text-f1-gray border-2 border-f1-gray/30 hover:border-f1-gray/50'
                }`}
              >
                <div className="font-bold text-lg">SAFEGUARD CHAMPIONSHIP POINTS</div>
                <div className="text-sm opacity-80">Conservative approach, minimize risk</div>
              </button>
            </div>
          </div>
        </div>

        <button
          onClick={handleSubmit}
          className="w-full py-4 bg-gradient-to-r from-f1-red to-red-600 text-white font-bold text-xl rounded-lg hover:from-red-600 hover:to-red-700 transition-all flex items-center justify-center gap-3"
        >
          <Play className="w-6 h-6" />
          LAUNCH RACE SIMULATION →
        </button>
      </div>
    </div>
  )
}
