import { X } from 'lucide-react'

interface CircuitModalProps {
  isOpen: boolean
  onClose: () => void
  circuit?: string
}

export default function CircuitModal({ isOpen, onClose, circuit = 'silverstone' }: CircuitModalProps) {
  if (!isOpen) return null

  const circuitData = {
    silverstone: {
      name: 'Silverstone Circuit',
      location: 'United Kingdom',
      laps: 52,
      length: 5.891,
      deg_profile: 'HIGH',
      sc_risk: 'LOW',
      avg_speed: 233,
      corners: 18,
      drs_zones: 2,
      characteristics: ['High speed', 'Technical corners', 'Elevation changes']
    },
    bahrain: {
      name: 'Bahrain International Circuit',
      location: 'Bahrain',
      laps: 57,
      length: 5.412,
      deg_profile: 'MEDIUM',
      sc_risk: 'MEDIUM',
      avg_speed: 196,
      corners: 15,
      drs_zones: 3,
      characteristics: ['Night race', 'High grip', 'Overtaking opportunities']
    },
    monza: {
      name: 'Autodromo Nazionale Monza',
      location: 'Italy',
      laps: 53,
      length: 5.793,
      deg_profile: 'LOW',
      sc_risk: 'LOW',
      avg_speed: 261,
      corners: 11,
      drs_zones: 2,
      characteristics: ['Temple of speed', 'Low downforce', 'Braking zones']
    }
  }

  const data = circuitData[circuit as keyof typeof circuitData] || circuitData.silverstone

  return (
    <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50">
      <div className="bg-f1-gray rounded-lg max-w-4xl w-full max-h-[90vh] overflow-y-auto">
        <div className="p-6 border-b border-f1-gray/30 flex justify-between items-center">
          <h2 className="text-2xl font-bold text-white">{data.name}</h2>
          <button onClick={onClose} className="text-f1-gray hover:text-white">
            <X className="w-6 h-6" />
          </button>
        </div>

        <div className="p-6 space-y-6">
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-f1-dark/50 rounded-lg p-4">
              <div className="text-f1-gray text-sm">Location</div>
              <div className="text-white text-xl font-bold">{data.location}</div>
            </div>
            <div className="bg-f1-dark/50 rounded-lg p-4">
              <div className="text-f1-gray text-sm">Total Laps</div>
              <div className="text-white text-xl font-bold">{data.laps}</div>
            </div>
            <div className="bg-f1-dark/50 rounded-lg p-4">
              <div className="text-f1-gray text-sm">Circuit Length</div>
              <div className="text-white text-xl font-bold">{data.length} km</div>
            </div>
            <div className="bg-f1-dark/50 rounded-lg p-4">
              <div className="text-f1-gray text-sm">Avg Speed</div>
              <div className="text-white text-xl font-bold">{data.avg_speed} km/h</div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Circuit Characteristics</h3>
            <div className="flex flex-wrap gap-2">
              {data.characteristics.map((char) => (
                <span key={char} className="bg-f1-gray/30 text-white px-3 py-1 rounded-full text-sm">
                  {char}
                </span>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-4">
            <div className="bg-f1-dark/50 rounded-lg p-4">
              <div className="text-f1-gray text-sm">Degradation Profile</div>
              <div className={`text-xl font-bold ${data.deg_profile === 'HIGH' ? 'text-red-500' : data.deg_profile === 'MEDIUM' ? 'text-yellow-500' : 'text-green-500'}`}>
                {data.deg_profile}
              </div>
            </div>
            <div className="bg-f1-dark/50 rounded-lg p-4">
              <div className="text-f1-gray text-sm">Safety Car Risk</div>
              <div className={`text-xl font-bold ${data.sc_risk === 'HIGH' ? 'text-red-500' : data.sc_risk === 'MEDIUM' ? 'text-yellow-500' : 'text-green-500'}`}>
                {data.sc_risk}
              </div>
            </div>
            <div className="bg-f1-dark/50 rounded-lg p-4">
              <div className="text-f1-gray text-sm">Corners</div>
              <div className="text-white text-xl font-bold">{data.corners}</div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Strategic Considerations</h3>
            <div className="space-y-2 text-sm">
              <div className="flex justify-between">
                <span className="text-f1-gray">Pit Window</span>
                <span className="text-white">Laps 15-25, 35-45</span>
              </div>
              <div className="flex justify-between">
                <span className="text-f1-gray">Optimal Strategy</span>
                <span className="text-white">2-stop (Medium-Medium)</span>
              </div>
              <div className="flex justify-between">
                <span className="text-f1-gray">DRS Zones</span>
                <span className="text-white">{data.drs_zones}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-f1-gray">Overtaking Difficulty</span>
                <span className="text-white">{data.avg_speed > 250 ? 'Medium' : 'High'}</span>
              </div>
            </div>
          </div>

          <div className="bg-f1-dark/50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-white mb-3">Historical Performance</h3>
            <div className="space-y-2 text-sm">
              <div className="flex justify-between">
                <span className="text-f1-gray">Avg Pit Stops</span>
                <span className="text-white">2.1</span>
              </div>
              <div className="flex justify-between">
                <span className="text-f1-gray">Safety Car Probability</span>
                <span className="text-white">{data.sc_risk === 'HIGH' ? '35%' : data.sc_risk === 'MEDIUM' ? '20%' : '10%'}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-f1-gray">Most Used Compound</span>
                <span className="text-white">Medium</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
