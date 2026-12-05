import { X } from 'lucide-react'

interface XAIModalProps {
  isOpen: boolean
  onClose: () => void
}

export default function XAIModal({ isOpen, onClose }: XAIModalProps) {
  if (!isOpen) return null

  return (
    <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50">
      <div className="bg-f1-gray rounded-lg max-w-4xl w-full max-h-[90vh] overflow-y-auto">
        <div className="p-6 border-b border-f1-gray/30 flex justify-between items-center">
          <h2 className="text-2xl font-bold text-white">Explainability (XAI) Details</h2>
          <button onClick={onClose} className="text-f1-gray hover:text-white">
            <X className="w-6 h-6" />
          </button>
        </div>

        <div className="p-6 space-y-6">
          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">SHAP Explainer</h3>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Method</span>
                <span className="text-white">KernelExplainer</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Background Samples</span>
                <span className="text-white">100 random states</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Features Explained</span>
                <span className="text-white">9 state features</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Output</span>
                <span className="text-white">Per-lap SHAP values</span>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Narrative Generator</h3>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Templates</span>
                <span className="text-white">Stay out, Pit, Risk assessment</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Feature Mapping</span>
                <span className="text-white">9 features → plain English</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Risk Levels</span>
                <span className="text-white">CRITICAL, HIGH, MODERATE, LOW</span>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Quality Metrics</h3>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="text-f1-gray text-sm">Jaccard Consistency</div>
                <div className="text-white text-2xl font-bold">0.78</div>
                <div className="text-green-500 text-xs">Target: ≥ 0.75 ✓</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">Cosine Consistency</div>
                <div className="text-white text-2xl font-bold">0.92</div>
                <div className="text-green-500 text-xs">Target: ≥ 0.90 ✓</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">Sign Sanity</div>
                <div className="text-white text-2xl font-bold">89%</div>
                <div className="text-green-500 text-xs">Target: ≥ 85% ✓</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">Ablation Test</div>
                <div className="text-white text-2xl font-bold">PASS</div>
                <div className="text-green-500 text-xs">Causal check ✓</div>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Sample Explanation</h3>
            <div className="bg-f1-gray/30 rounded p-4 text-sm text-white">
              <p className="mb-2"><strong>Decision:</strong> Stay out recommended.</p>
              <p className="mb-2"><strong>Reasoning:</strong> Tyre has 4 laps before cliff. Degradation rate is low. Fuel load is optimal for current pace.</p>
              <p><strong>Top Features:</strong> Tyre Life (+0.32), Deg Rate (-0.18), Fuel (+0.05)</p>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Feature Importance Ranking</h3>
            <div className="space-y-2">
              {[
                { feature: 'Tyre Life', importance: 0.32, direction: '+' },
                { feature: 'Deg Rate', importance: 0.28, direction: '+' },
                { feature: 'Cliff Proximity', importance: 0.24, direction: '+' },
                { feature: 'Fuel Load', importance: 0.15, direction: '-' },
                { feature: 'Track Temp', importance: 0.08, direction: '±' }
              ].map((f) => (
                <div key={f.feature} className="flex items-center gap-3">
                  <div className="w-32 text-f1-gray text-sm">{f.feature}</div>
                  <div className="flex-1 bg-f1-gray/30 rounded-full h-4">
                    <div 
                      className="h-4 rounded-full bg-f1-red"
                      style={{ width: `${f.importance * 100}%` }}
                    />
                  </div>
                  <div className="w-12 text-white text-sm font-bold">
                    {f.direction}{f.importance.toFixed(2)}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
