import { ArrowLeft, Play } from 'lucide-react'
import type { RaceConfig } from '../../types/race'

interface BriefingProps {
  config: RaceConfig
  onProceed: () => void
  onBack: () => void
}

export default function Briefing({ config, onProceed, onBack }: BriefingProps) {
  return (
    <div className="min-h-screen bg-gradient-to-br from-f1-dark to-black p-8">
      <div className="max-w-7xl mx-auto">
        <header className="mb-8 flex items-center justify-between">
          <button
            onClick={onBack}
            className="flex items-center gap-2 text-f1-gray hover:text-white transition-colors"
          >
            <ArrowLeft className="w-5 h-5" />
            BACK
          </button>
          <div className="text-center">
            <h1 className="text-3xl font-bold text-white">STRATEGY BRIEFING</h1>
            <p className="text-f1-cyan font-mono text-sm uppercase">{config.circuit} • Driver: {config.driver}</p>
          </div>
          <div className="w-20" />
        </header>

        <div className="space-y-8">
          {/* Optimal Baseline Strategy */}
          <div className="bg-f1-gray/20 rounded-lg p-8 border border-f1-gray/30">
            <h2 className="text-2xl font-semibold text-white mb-6">Optimal Baseline Strategy</h2>
            <div className="flex items-center gap-4">
              <div className="flex-1 bg-yellow-500/20 border-2 border-yellow-500 rounded p-4 text-center">
                <div className="text-yellow-500 font-bold">MEDIUM</div>
                <div className="text-white text-sm">Laps 1–19</div>
                <div className="text-f1-gray text-xs">~1:29.8/lap</div>
              </div>
              <div className="text-f1-red text-2xl">→</div>
              <div className="flex-1 bg-yellow-500/20 border-2 border-yellow-500 rounded p-4 text-center">
                <div className="text-yellow-500 font-bold">MEDIUM</div>
                <div className="text-white text-sm">Laps 19–52</div>
                <div className="text-f1-gray text-xs">~1:28.4/lap</div>
              </div>
            </div>
            <div className="mt-4 text-center text-white font-bold">
              ● PROJECTED TOTAL RACE TIME: 1:27:34
            </div>
          </div>

          {/* Risk Window Timeline */}
          <div className="bg-f1-gray/20 rounded-lg p-8 border border-f1-gray/30">
            <h2 className="text-2xl font-semibold text-white mb-6">Risk Window Timeline</h2>
            <div className="relative h-16 bg-f1-gray/30 rounded overflow-hidden">
              <div className="absolute left-0 top-0 bottom-0 w-1/3 bg-green-500/30" />
              <div className="absolute left-1/3 top-0 bottom-0 w-1/3 bg-yellow-500/30" />
              <div className="absolute left-2/3 top-0 bottom-0 w-1/3 bg-red-500/30" />
              <div className="absolute inset-0 flex items-center justify-center text-white font-bold">
                Risk Timeline Visualization
              </div>
            </div>
            <div className="mt-4 flex justify-between text-sm text-f1-gray">
              <span>Lap 1</span>
              <span>Lap 26</span>
              <span>Lap 52</span>
            </div>
          </div>

          {/* Competitor Threat Analysis */}
          <div className="bg-f1-gray/20 rounded-lg p-8 border border-f1-gray/30">
            <h2 className="text-2xl font-semibold text-white mb-6">Competitor Threat Analysis</h2>
            <div className="space-y-2">
              {['HAM', 'NOR', 'LEC'].map((driver, i) => (
                <div key={driver} className="flex items-center justify-between p-3 bg-f1-gray/10 rounded">
                  <div className="flex items-center gap-4">
                    <span className="text-white font-bold w-12">{driver}</span>
                    <span className="text-f1-gray">Mercedes</span>
                    <span className="text-f1-gray">2-stop</span>
                  </div>
                  <div className={`px-3 py-1 rounded text-sm font-bold ${
                    i === 0 ? 'bg-red-500/20 text-red-500' : 
                    i === 1 ? 'bg-yellow-500/20 text-yellow-500' : 
                    'bg-green-500/20 text-green-500'
                  }`}>
                    {i === 0 ? 'HIGH' : i === 1 ? 'MEDIUM' : 'LOW'}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <button
            onClick={onProceed}
            className="w-full py-4 bg-cyan-500 text-white font-bold text-xl rounded-lg hover:bg-cyan-600 transition-all flex items-center justify-center gap-3"
          >
            <Play className="w-6 h-6" />
            PROCEED TO RACE ▶
          </button>
        </div>
      </div>
    </div>
  )
}
