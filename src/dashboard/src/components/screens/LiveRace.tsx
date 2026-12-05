import { useState } from 'react'
import { ArrowLeft, Play, Pause, SkipForward, RotateCcw } from 'lucide-react'
import type { RaceConfig } from '../../types/race'

interface LiveRaceProps {
  config: RaceConfig
  onBack: () => void
}

export default function LiveRace({ config, onBack }: LiveRaceProps) {
  const [currentLap, setCurrentLap] = useState(1)
  const [isPlaying, setIsPlaying] = useState(false)
  const [playbackSpeed, setPlaybackSpeed] = useState(1)
  const totalLaps = 52

  const handlePlayPause = () => {
    setIsPlaying(!isPlaying)
  }

  const handleStepForward = () => {
    setCurrentLap(Math.min(currentLap + 1, totalLaps))
  }

  const handleStepBack = () => {
    setCurrentLap(Math.max(currentLap - 1, 1))
  }

  const handleReset = () => {
    setCurrentLap(1)
    setIsPlaying(false)
  }

  const handleSkipToCritical = () => {
    setCurrentLap(19) // Example critical lap
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-f1-dark to-black p-4">
      <div className="max-w-7xl mx-auto">
        {/* Top Control Bar */}
        <div className="bg-f1-gray/20 rounded-lg p-4 mb-6 border border-f1-gray/30 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <button onClick={onBack} className="text-f1-gray hover:text-white">
              <ArrowLeft className="w-5 h-5" />
            </button>
            <div className="text-white">
              <span className="font-bold">{config.circuit.toUpperCase()}</span>
              <span className="mx-2">•</span>
              <span>{config.driver}</span>
              <span className="mx-2">•</span>
              <span>LAP {currentLap}/{totalLaps}</span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button onClick={handleReset} className="p-2 text-f1-gray hover:text-white">
              <RotateCcw className="w-5 h-5" />
            </button>
            <button onClick={handleStepBack} className="p-2 text-f1-gray hover:text-white">
              ⏮
            </button>
            <button onClick={handlePlayPause} className="p-3 bg-f1-red text-white rounded-full">
              {isPlaying ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5" />}
            </button>
            <button onClick={handleStepForward} className="p-2 text-f1-gray hover:text-white">
              ⏭
            </button>
            <button onClick={handleSkipToCritical} className="p-2 text-f1-gray hover:text-white flex items-center gap-1">
              <SkipForward className="w-5 h-5" />
              <span className="text-sm">SKIP TO CRITICAL</span>
            </button>
            <div className="flex gap-1 ml-4">
              {[1, 5, 10].map((speed) => (
                <button
                  key={speed}
                  onClick={() => setPlaybackSpeed(speed)}
                  className={`px-3 py-1 rounded text-sm ${
                    playbackSpeed === speed
                      ? 'bg-f1-red text-white'
                      : 'bg-f1-gray/30 text-f1-gray hover:bg-f1-gray/50'
                  }`}
                >
                  {speed}×
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* 3 Panels */}
        <div className="grid grid-cols-3 gap-6 mb-6">
          {/* Panel 1: Digital Twin */}
          <div className="bg-f1-gray/20 rounded-lg p-6 border border-f1-gray/30 cursor-pointer hover:border-f1-red/50 transition-colors">
            <div className="flex justify-between items-start mb-4">
              <h3 className="text-lg font-semibold text-white">Digital Twin</h3>
              <button className="text-f1-gray hover:text-white">⤢</button>
            </div>
            <div className="space-y-3">
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Compound</span>
                <span className="text-white">MEDIUM</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Tyre Life</span>
                <span className="text-white">{currentLap} laps</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Fuel</span>
                <span className="text-white">{(110 - currentLap * 2.5).toFixed(1)} kg</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Deg Rate</span>
                <span className="text-white">0.09 s/lap</span>
              </div>
            </div>
          </div>

          {/* Panel 2: Strategy Engine */}
          <div className="bg-f1-gray/20 rounded-lg p-6 border border-f1-gray/30 cursor-pointer hover:border-f1-red/50 transition-colors">
            <div className="flex justify-between items-start mb-4">
              <h3 className="text-lg font-semibold text-white">Strategy Engine</h3>
              <button className="text-f1-gray hover:text-white">⤢</button>
            </div>
            <div className="space-y-3">
              <div className="bg-green-500/20 border border-green-500 rounded p-3 text-center">
                <div className="text-green-500 font-bold">STAY OUT</div>
                <div className="text-f1-gray text-xs">Recommended</div>
              </div>
              <div className="space-y-2">
                <div className="flex justify-between text-sm">
                  <span className="text-f1-gray">Q-Value</span>
                  <span className="text-white">2.84</span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-f1-gray">Confidence</span>
                  <span className="text-white">87%</span>
                </div>
              </div>
            </div>
          </div>

          {/* Panel 3: XAI Explainability */}
          <div className="bg-f1-gray/20 rounded-lg p-6 border border-f1-gray/30 cursor-pointer hover:border-f1-red/50 transition-colors">
            <div className="flex justify-between items-start mb-4">
              <h3 className="text-lg font-semibold text-white">Explainability</h3>
              <button className="text-f1-gray hover:text-white">⤢</button>
            </div>
            <div className="space-y-3">
              <div className="text-sm text-white">
                Tyre has 4 laps before cliff. Degradation rate is low. Stay out recommended.
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-f1-gray">Tyre Life</span>
                  <span className="text-f1-red">+0.32</span>
                </div>
                <div className="flex justify-between text-xs">
                  <span className="text-f1-gray">Deg Rate</span>
                  <span className="text-green-500">-0.18</span>
                </div>
                <div className="flex justify-between text-xs">
                  <span className="text-f1-gray">Fuel</span>
                  <span className="text-f1-gray">+0.05</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Lap Timeline Scrubber */}
        <div className="bg-f1-gray/20 rounded-lg p-4 border border-f1-gray/30">
          <input
            type="range"
            min="1"
            max={totalLaps}
            value={currentLap}
            onChange={(e) => setCurrentLap(Number(e.target.value))}
            className="w-full"
          />
          <div className="flex justify-between text-sm text-f1-gray mt-2">
            <span>Lap 1</span>
            <span>Lap {totalLaps}</span>
          </div>
        </div>
      </div>
    </div>
  )
}
