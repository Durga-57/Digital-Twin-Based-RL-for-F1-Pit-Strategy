import { X } from 'lucide-react'

interface DigitalTwinModalProps {
  isOpen: boolean
  onClose: () => void
}

export default function DigitalTwinModal({ isOpen, onClose }: DigitalTwinModalProps) {
  if (!isOpen) return null

  return (
    <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50">
      <div className="bg-f1-gray rounded-lg max-w-4xl w-full max-h-[90vh] overflow-y-auto">
        <div className="p-6 border-b border-f1-gray/30 flex justify-between items-center">
          <h2 className="text-2xl font-bold text-white">Digital Twin Details</h2>
          <button onClick={onClose} className="text-f1-gray hover:text-white">
            <X className="w-6 h-6" />
          </button>
        </div>

        <div className="p-6 space-y-6">
          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">State Vector Features</h3>
            <div className="grid grid-cols-3 gap-3">
              {[
                { name: 'Lap Fraction', desc: 'Race progress (0-1)' },
                { name: 'Tyre Life', desc: 'Normalized tyre wear' },
                { name: 'Compound', desc: 'Encoded compound (0-4)' },
                { name: 'Tyre Temp', desc: 'Normalized temperature' },
                { name: 'Track Temp', desc: 'Track temperature' },
                { name: 'Fuel Load', desc: 'Normalized fuel (kg)' },
                { name: 'Deg Rate', desc: 'Degradation rate (s/lap)' },
                { name: 'Cliff Prox', desc: 'Proximity to cliff (0-1)' },
                { name: 'Position', desc: 'Race position (P1-P20)' }
              ].map((feature) => (
                <div key={feature.name} className="bg-f1-gray/30 rounded p-3">
                  <div className="text-white font-medium text-sm">{feature.name}</div>
                  <div className="text-f1-gray text-xs">{feature.desc}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Degradation Model</h3>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Model Type</span>
                <span className="text-white">Linear/Exponential Fit</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Cliff Detection</span>
                <span className="text-white">2× Median Delta Method</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Compounds Modeled</span>
                <span className="text-white">SOFT, MEDIUM, HARD</span>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Fuel Model</h3>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Model Type</span>
                <span className="text-white">Linear Burn</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Burn Rate</span>
                <span className="text-white">~2.5 kg/lap</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-f1-gray">Time Correction</span>
                <span className="text-white">~0.03 s/kg</span>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Validation Metrics</h3>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="text-f1-gray text-sm">MAE</div>
                <div className="text-white text-2xl font-bold">0.52s</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">RMSE</div>
                <div className="text-white text-2xl font-bold">0.71s</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">Within 0.5s</div>
                <div className="text-white text-2xl font-bold">87%</div>
              </div>
              <div>
                <div className="text-f1-gray text-sm">Within 1.0s</div>
                <div className="text-white text-2xl font-bold">94%</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
