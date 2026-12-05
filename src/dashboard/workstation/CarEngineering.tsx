import { useState } from 'react'
import { CarAssembly } from './CarAssembly'
import type { ComponentId } from './RaceCar'
import { TyreScenario } from './TyreScenario'
import { ReplayScope } from './ReplayScope'
import { fmt, lapTime, tyreColor, type Lap, type Run, type Report } from './types'

interface CarEngineeringProps {
  row: Lap
  run: Run
  model: Report['calibration']['models'][string]
  onLap: (lap: number) => void
  onBack: () => void
}

export function CarEngineering({
  row,
  run,
  model,
  onLap,
  onBack,
}: CarEngineeringProps) {
  const [section, setSection] = useState('telemetry')
  const [channel, setChannel] = useState(0)
  const [selectedPart, setSelectedPart] = useState<ComponentId | null>(null)
  const [wireframe, setWireframe] = useState(false)

  const compound =
    ['SOFT', 'MEDIUM', 'HARD'][row.state.slice(2, 5).findIndex((v) => v === 1)] ?? 'UNKNOWN'
  const age = Math.round(row.state[1] * run.laps.length)
  const position = Math.round(row.state[11] * 19 + 1)
  const gapAhead = fmt(row.state[12] * 60)
  const gapBehind = fmt(row.state[13] * 60)

  const traces = [
    {
      name: 'Lap pace',
      value: lapTime(row.lapTime),
      series: [
        {
          name: 'SIMULATED PACE',
          color: '#00e5a0',
          values: run.laps.map((l) => l.lapTime),
        },
      ],
    },
    {
      name: 'Tyre age',
      value: `${age} laps`,
      series: [
        {
          name: 'SET AGE',
          color: '#ffd700',
          values: run.laps.map((l) => Math.round(l.state[1] * run.laps.length)),
        },
      ],
    },
    {
      name: 'Traffic gaps',
      value: `${gapAhead} / ${gapBehind} s`,
      series: [
        {
          name: 'AHEAD',
          color: '#00e5a0',
          values: run.laps.map((l) => l.state[12] * 60),
        },
        {
          name: 'BEHIND',
          color: '#ae8fff',
          values: run.laps.map((l) => l.state[13] * 60),
        },
      ],
    },
  ]

  const trace = traces[channel]

  return (
    <div className="car-workspace-clean">
      <div className="car-section-nav car-lap-controls">
        <span>
          DIGITAL TWIN · {run.driver} · {run.circuit.toUpperCase()}
        </span>
        <button onClick={onBack}>Back to Race Workstation · Lap {row.lap}</button>
        <label>
          Model lap <output>{row.lap} / {run.laps.length}</output>
          <input
            type="range"
            min={1}
            max={run.laps.length}
            value={row.lap}
            onChange={(event) => onLap(Number(event.target.value))}
          />
        </label>
      </div>

      <section className="summary-strip" aria-label="Model state before the selected decision">
        <div className="metric"><span>DECISION LAP</span><strong>{row.lap}</strong></div>
        <div className="metric"><span>POSITION BEFORE</span><strong>P{position}</strong></div>
        <div className="metric"><span>COMPOUND BEFORE</span><strong>{compound}</strong></div>
        <div className="metric"><span>TYRE AGE BEFORE</span><strong>{age} laps</strong></div>
        <div className="metric"><span>MODEL ACTION</span><strong>{row.actionName}</strong></div>
        <div className="metric"><span>SET AFTER LAP</span><strong>{row.compound} · {row.age}L</strong></div>
      </section>

      <CarAssembly
        compound={row.compound}
        compoundColor={tyreColor(row.compound)}
        lap={row.lap}
        pitAction={row.action > 0 ? row.actionName : undefined}
        selected={selectedPart}
        onSelect={setSelectedPart}
        wireframe={wireframe}
        onWireframeChange={setWireframe}
      />

      <nav className="car-section-nav" aria-label="Car engineering data">
        <button aria-pressed={section === 'telemetry'} onClick={() => setSection('telemetry')}>
          Model Lap Data
        </button>
        <button aria-pressed={section === 'scenario'} onClick={() => setSection('scenario')}>
          Tyre Pace Comparison
        </button>
      </nav>

      {section === 'telemetry' && (
        <section className="clean-telemetry">
          <div className="car-section-nav" style={{ padding: 0, border: 'none', background: 'none' }}>
            {traces.map((t, i) => (
              <button
                key={t.name}
                aria-pressed={channel === i}
                onClick={() => setChannel(i)}
              >
                {t.name}
              </button>
            ))}
          </div>
          <header>
            <h2>{trace.name}</h2>
            <strong>{trace.value}</strong>
          </header>
          <ReplayScope
            series={trace.series}
            cursor={row.lap}
            onSelect={onLap}
            height={280}
          />
          <p>
            Saved lap-level simulation. Scrub through laps or click on the chart trace to synchronize state.
          </p>
        </section>
      )}

      {section === 'scenario' && (
        <TyreScenario compound={compound} age={age} model={model} policySet={row.action>0?{compound:row.compound,age:row.age}:undefined} />
      )}
    </div>
  )
}
