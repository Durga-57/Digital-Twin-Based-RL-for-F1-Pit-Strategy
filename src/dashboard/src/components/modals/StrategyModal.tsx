import { X } from 'lucide-react'

interface StrategyModalProps {
  isOpen: boolean
  onClose: () => void
}

export default function StrategyModal({ isOpen, onClose }: StrategyModalProps) {
  if (!isOpen) return null

  return (
    <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50">
      <div className="bg-f1-gray rounded-lg max-w-4xl w-full max-h-[90vh] overflow-y-auto">
        <div className="p-6 border-b border-f1-gray/30 flex justify-between items-center">
          <h2 className="text-2xl font-bold text-white">Strategy Engine Details</h2>
          <button onClick={onClose} className="text-f1-gray hover:text-white">
            <X className="w-6 h-6" />
          </button>
        </div>

        <div className="p-6 space-y-6">
          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">RL Agent Architecture</h3>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Algorithm</span>
                <span className="text-white">DQN (Deep Q-Network)</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Network Architecture</span>
                <span className="text-white">[128, 128, 128] Hidden Layers</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Training Episodes</span>
                <span className="text-white">25-35 races (2022-2023)</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Learning Rate</span>
                <span className="text-white">3e-4</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Discount Factor (γ)</span>
                <span className="text-white">0.99</span>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Action Space</h3>
            <div className="grid grid-cols-2 gap-3">
              {[
                { action: 0, name: 'Stay Out', desc: 'Continue on current tyres' },
                { action: 1, name: 'Pit Soft', desc: 'Change to Soft compound' },
                { action: 2, name: 'Pit Medium', desc: 'Change to Medium compound' },
                { action: 3, name: 'Pit Hard', desc: 'Change to Hard compound' }
              ].map((a) => (
                <div key={a.action} className="bg-f1-gray/30 rounded p-3">
                  <div className="text-white font-medium">{a.name}</div>
                  <div className="text-f1-gray text-xs">{a.desc}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Reward Function Components</h3>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Lap Time</span>
                <span className="text-white">-lap_time (minimize time)</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Pit Cost</span>
                <span className="text-white">-25s penalty</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Cliff Penalty</span>
                <span className="text-white">-10s × (cliff_prox - 1)</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Regulation Penalty</span>
                <span className="text-white">-5s for overuse</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Strategic Bonus</span>
                <span className="text-white">+2s for well-timed pit</span>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Performance vs Baseline</h3>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="text-f1-gray text-sm">DQN vs Real Agreement</div>
                <div className="text-white text-2xl font-bold">82%</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">Rule-Based vs Real</div>
                <div className="text-white text-2xl font-bold">76%</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">DQN Improvement</div>
                <div className="text-green-500 text-2xl font-bold">+6%</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">Training Time</div>
                <div className="text-white text-2xl font-bold">~2h</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
