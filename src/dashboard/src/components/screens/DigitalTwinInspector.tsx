import { useState, useEffect, useCallback, useMemo, useId, createContext, useContext } from 'react'
import { TwinViewport } from './TwinViewport'
import StrategistConsole from './StrategistConsole'
import ResearchConsole from './ResearchConsole'
import {
  Cpu,
  Radio,
  SkipForward,
  SkipBack,
  Layers,
  Crosshair,
  BarChart3,
  Sparkles,
} from 'lucide-react'
import './twin.css'

// ─── Types ────────────────────────────────────────────────────────────────────

export type CompoundId = 'SOFT' | 'MEDIUM' | 'HARD' | 'INTER' | 'WET'
export type ComponentId =
  | 'FL' | 'FR' | 'RL' | 'RR'                         // tyres
  | 'BRAKE_FL' | 'BRAKE_FR' | 'BRAKE_RL' | 'BRAKE_RR' // brakes
  | 'FRONT_WING' | 'REAR_WING'                         // aero
  | 'ENGINE' | 'ERS' | 'MGU_K' | 'FUEL'

export interface TyreState {
  temp: number        // °C — outer surface
  innerTemp: number   // °C — inner
  wear: number        // 0–100 %
  pressure: number    // psi
  load: number        // kN lateral
}

export interface BrakeState {
  temp: number        // °C
  wear: number        // 0–100 %
  bias: number        // front %
}

export interface AeroState {
  downforce: number   // kN
  drag: number        // kN
  balancePct: number  // front %
  drsOpen: boolean
}

export interface PowertrainState {
  engineMode: string
  rpm: number
  power: number       // kW
  fuelKg: number
  ersDeployKJ: number
  ersHarvestKJ: number
  ersStore: number    // 0–100 %
  mguKDeploy: number  // kW
  turboBoost: number  // bar
}

export interface SimState {
  lap: number
  totalLaps: number
  compound: CompoundId
  tyreAge: number     // laps
  position: number
  speed: number       // km/h
  throttle: number    // 0–100
  brake: number       // 0–100
  gear: number
  gLat: number        // g
  gLon: number        // g
  trackTemp: number
  airTemp: number
  tyres: { FL: TyreState; FR: TyreState; RL: TyreState; RR: TyreState }
  brakes: { FL: BrakeState; FR: BrakeState; RL: BrakeState; RR: BrakeState }
  aero: AeroState
  powertrain: PowertrainState
}

// ─── Simulation Helpers & Constants ───────────────────────────────────────────

export const COMPOUNDS: Record<CompoundId, { color: string; label: string; name: string; baseDeg: number }> = {
  SOFT:   { color: '#e10600', label: 'S', name: 'Pirelli Soft (C4)', baseDeg: 0.28 },
  MEDIUM: { color: '#ffd700', label: 'M', name: 'Pirelli Medium (C3)', baseDeg: 0.17 },
  HARD:   { color: '#f5f5f5', label: 'H', name: 'Pirelli Hard (C2)', baseDeg: 0.09 },
  INTER:  { color: '#39b54a', label: 'I', name: 'Intermediate', baseDeg: 0.12 },
  WET:    { color: '#00a0de', label: 'W', name: 'Full Wet', baseDeg: 0.06 },
}

export const DRIVERS: { id: string; num: string; name: string; team: string; color: string }[] = [
  { id: 'NOR', num: '4',  name: 'L. NORRIS',     team: 'McLaren F1 Team',      color: '#ff8000' },
  { id: 'VER', num: '1',  name: 'M. VERSTAPPEN', team: 'Red Bull Racing',      color: '#3671c6' },
  { id: 'LEC', num: '16', name: 'C. LECLERC',    team: 'Scuderia Ferrari',     color: '#e80020' },
  { id: 'HAM', num: '44', name: 'L. HAMILTON',   team: 'Mercedes-AMG F1',      color: '#27f4d2' },
  { id: 'ALO', num: '14', name: 'F. ALONSO',     team: 'Aston Martin F1',      color: '#229971' },
]

export const CIRCUITS = [
  { name: 'Silverstone', country: 'GBR', length: '5.891 km', turns: 18, drsZones: 2 },
  { name: 'Monza',       country: 'ITA', length: '5.793 km', turns: 11, drsZones: 2 },
  { name: 'Monaco',      country: 'MON', length: '3.337 km', turns: 19, drsZones: 1 },
  { name: 'Spa',         country: 'BEL', length: '7.004 km', turns: 19, drsZones: 2 },
  { name: 'Suzuka',      country: 'JPN', length: '5.807 km', turns: 18, drsZones: 1 },
  { name: 'Bahrain',     country: 'BHR', length: '5.412 km', turns: 15, drsZones: 3 },
  { name: 'Abu Dhabi',   country: 'UAE', length: '5.281 km', turns: 16, drsZones: 2 },
]

function lerp(a: number, b: number, t: number) { return a + (b - a) * t }
function clamp(v: number, lo: number, hi: number) { return Math.max(lo, Math.min(hi, v)) }
function noise(amp = 1) { return (Math.random() - 0.5) * 2 * amp }

function makeTyre(age: number, compound: CompoundId, side: 'L' | 'R', axle: 'F' | 'R'): TyreState {
  const { baseDeg } = COMPOUNDS[compound]
  const baseWear = clamp(age * baseDeg * 12 + noise(2), 0, 98)
  const baseTemp = axle === 'F' ? 96 : 92
  const sideOffset = side === 'L' ? 3.5 : -2.0
  return {
    temp: clamp(baseTemp + age * 0.45 + sideOffset + noise(1.2), 70, 135),
    innerTemp: clamp(baseTemp + age * 0.65 + sideOffset + 9 + noise(1.8), 75, 148),
    wear: clamp(baseWear + (axle === 'F' ? 3.5 : 0), 0, 98),
    pressure: clamp(28.4 - age * 0.045 + noise(0.15), 26.5, 30.2),
    load: axle === 'F' ? clamp(3.2 + noise(0.35), 2, 5.2) : clamp(2.6 + noise(0.28), 1.5, 4.2),
  }
}

function makeBrake(temp: number, age: number): BrakeState {
  return {
    temp: clamp(temp + noise(12), 180, 920),
    wear: clamp(age * 1.05 + noise(1.5), 0, 85),
    bias: clamp(56.5 + noise(0.8), 53.5, 59.5),
  }
}

function makeState(lap: number, compound: CompoundId, tyreAge: number, position: number, tick: number): SimState {
  const phase = tick * 0.045
  const speed = 215 + 105 * Math.sin(phase)
  const throttle = clamp(48 + 65 * Math.cos(phase), 0, 100)
  const brake = clamp(-Math.cos(phase) * 85 - 20, 0, 100)
  const brakeTemp = brake > 10 ? clamp(520 + brake * 4.2 + noise(50), 200, 920) : clamp(190 + noise(25), 140, 360)
  const fuelKg = clamp(105 - (lap - 1) * 1.92, 0, 110)
  const ersStore = clamp(82 - lap * 0.75 + noise(4), 12, 100)
  return {
    lap,
    totalLaps: 52,
    compound,
    tyreAge,
    position,
    speed,
    throttle,
    brake,
    gear: clamp(Math.round(speed / 43), 1, 8),
    gLat: Math.sin(phase * 2) * 3.6,
    gLon: brake > 10 ? -brake / 19 : throttle / 62,
    trackTemp: 38.4 + noise(2),
    airTemp: 24.2 + noise(1.5),
    tyres: {
      FL: makeTyre(tyreAge, compound, 'L', 'F'),
      FR: makeTyre(tyreAge, compound, 'R', 'F'),
      RL: makeTyre(tyreAge, compound, 'L', 'R'),
      RR: makeTyre(tyreAge, compound, 'R', 'R'),
    },
    brakes: {
      FL: makeBrake(brakeTemp * 0.96, tyreAge),
      FR: makeBrake(brakeTemp, tyreAge),
      RL: makeBrake(brakeTemp * 0.54, tyreAge),
      RR: makeBrake(brakeTemp * 0.54, tyreAge),
    },
    aero: {
      downforce: clamp(4.9 + speed / 78 + noise(0.25), 2.2, 8.4),
      drag: clamp(1.2 + speed / 195 + noise(0.08), 0.8, 2.6),
      balancePct: 53.2,
      drsOpen: speed > 290 && throttle > 70,
    },
    powertrain: {
      engineMode: ['STRAT 2 (ATTACK)', 'STRAT 5 (PACE)', 'STRAT 7 (CONSERVE)'][lap % 3],
      rpm: 7800 + speed * 18.5,
      power: clamp(765 + noise(50), 520, 860),
      fuelKg,
      ersDeployKJ: clamp(125 + noise(18), 0, 160),
      ersHarvestKJ: clamp(84 + noise(14), 0, 120),
      ersStore,
      mguKDeploy: clamp(92 + noise(28), 0, 120),
      turboBoost: clamp(3.25 + noise(0.35), 2.1, 4.6),
    },
  }
}

// ─── Thermal Color Mapping ────────────────────────────────────────────────────

export function tempColor(t: number, lo: number, hi: number, alpha = 1): string {
  const f = clamp((t - lo) / (hi - lo), 0, 1)
  let r, g, b
  if (f < 0.2) {
    const p = f / 0.2
    r = lerp(20, 0, p); g = lerp(120, 210, p); b = lerp(240, 220, p)
  } else if (f < 0.42) {
    const p = (f - 0.2) / 0.22
    r = lerp(0, 0, p); g = lerp(210, 235, p); b = lerp(220, 130, p)
  } else if (f < 0.65) {
    const p = (f - 0.42) / 0.23
    r = lerp(0, 240, p); g = lerp(235, 190, p); b = lerp(130, 20, p)
  } else if (f < 0.85) {
    const p = (f - 0.65) / 0.2
    r = 255; g = lerp(190, 80, p); b = lerp(20, 10, p)
  } else {
    const p = (f - 0.85) / 0.15
    r = 255; g = lerp(80, 20, p); b = lerp(10, 50, p)
  }
  return `rgba(${Math.round(r)},${Math.round(g)},${Math.round(b)},${alpha})`
}

export function wearColor(w: number): string {
  if (w < 35) return '#00e5a0'
  if (w < 65) return '#f0b429'
  return '#ff4d4d'
}

// ─── Channel History Buffer ───────────────────────────────────────────────────

const MAX_HISTORY = 100
const SampleContext = createContext(0)

function useHistory<T>(value: T, sampleKey?: number): T[] {
  const sample = useContext(SampleContext)
  const [history, setHistory] = useState<T[]>([value])
  useEffect(() => {
    setHistory(previous => [...previous.slice(-(MAX_HISTORY - 1)), value])
  }, [value, sample, sampleKey])
  return history
}

// ─── Precision Telemetry Sparkline ────────────────────────────────────────────

function Sparkline({
  values,
  color,
  label,
  unit,
  lo,
  hi,
  height = 48,
}: {
  values: number[]
  color: string
  label: string
  unit: string
  lo: number
  hi: number
  height?: number
}) {
  const gradientId = useId()
  const W = 220, H = height
  const pts = values
    .map((v, i) => {
      const x = W - ((values.length - 1 - i) / (MAX_HISTORY - 1)) * W
      const y = H - clamp((v - lo) / Math.max(0.01, hi - lo), 0, 1) * (H - 6) - 3
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  const last = values[values.length - 1] ?? 0
  const minVal = Math.min(...values)
  const maxVal = Math.max(...values)

  return (
    <div className="dt-sparkline">
      <div className="dt-spark-header">
        <span className="dt-spark-label">{label}</span>
        <div className="dt-spark-stat">
          <span className="dt-spark-range">MIN {minVal.toFixed(0)} · MAX {maxVal.toFixed(0)}</span>
          <b style={{ color }}>
            {last.toFixed(1)}
            <em>{unit}</em>
          </b>
        </div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop stopColor={color} stopOpacity="0.28" />
            <stop offset="1" stopColor={color} stopOpacity="0.01" />
          </linearGradient>
        </defs>
        {/* Grid lines */}
        {[0.25, 0.5, 0.75].map(y => (
          <line
            key={y}
            x1="0"
            x2={W}
            y1={H * y}
            y2={H * y}
            stroke="rgba(255,255,255,0.06)"
            strokeDasharray="2 4"
          />
        ))}
        {/* Polygon fill */}
        <polygon
          points={`${W - ((values.length - 1) / (MAX_HISTORY - 1)) * W},${H} ${pts} ${W},${H}`}
          fill={`url(#${gradientId})`}
        />
        {/* Glow & stroke */}
        <polyline points={pts} fill="none" stroke={color} strokeWidth="4" opacity="0.15" />
        <polyline points={pts} fill="none" stroke={color} strokeWidth="1.6" />
        {/* Latest point indicator */}
        <circle
          cx={W}
          cy={H - clamp((last - lo) / Math.max(0.01, hi - lo), 0, 1) * (H - 6) - 3}
          r="3"
          fill={color}
          filter="drop-shadow(0 0 3px currentColor)"
        />
      </svg>
    </div>
  )
}

// ─── Subsystem Detail Panels ──────────────────────────────────────────────────

function TyreDetail({
  id,
  tyre,
  brake,
  compound,
}: {
  id: string
  tyre: TyreState
  brake: BrakeState
  compound: CompoundId
}) {
  const tempH = useHistory(tyre.temp)
  const wearH = useHistory(tyre.wear)
  const pressH = useHistory(tyre.pressure)
  const brakeTH = useHistory(brake.temp)
  const cInfo = COMPOUNDS[compound]

  // Thermal window evaluation
  const inWindow = tyre.temp >= 95 && tyre.temp <= 115
  const tempDelta = tyre.temp - 105

  return (
    <div className="dt-detail-grid">
      <div className="dt-detail-header">
        <span
          className="dt-tyre-badge"
          style={{ borderColor: cInfo.color, color: cInfo.color }}
        >
          {cInfo.label}
        </span>
        <div className="dt-detail-titles">
          <strong>CORNER {id} · TYRE & BRAKE TELEMETRY</strong>
          <small>{cInfo.name} · AXLE {id.startsWith('F') ? 'FRONT' : 'REAR'}</small>
        </div>
        <span className={`dt-thermal-badge ${inWindow ? 'nominal' : tempDelta > 0 ? 'overheat' : 'cold'}`}>
          {inWindow ? 'OPTIMAL WINDOW' : tempDelta > 0 ? `+${tempDelta.toFixed(0)}°C OVERHEAT` : `${tempDelta.toFixed(0)}°C COLD`}
        </span>
      </div>

      <div className="dt-stat-row">
        <div className="dt-stat">
          <small>TREAD SURFACE TEMP</small>
          <b style={{ color: tempColor(tyre.temp, 70, 130) }}>
            {tyre.temp.toFixed(1)}°C
          </b>
        </div>
        <div className="dt-stat">
          <small>CARCASS CORE TEMP</small>
          <b style={{ color: tempColor(tyre.innerTemp, 75, 145) }}>
            {tyre.innerTemp.toFixed(1)}°C
          </b>
        </div>
        <div className="dt-stat">
          <small>WEAR DEGRADATION</small>
          <b style={{ color: wearColor(tyre.wear) }}>
            {tyre.wear.toFixed(1)}%
          </b>
        </div>
        <div className="dt-stat">
          <small>COLD/HOT PRESSURE</small>
          <b>{tyre.pressure.toFixed(1)} psi</b>
        </div>
        <div className="dt-stat">
          <small>LATERAL CORNERING LOAD</small>
          <b>{tyre.load.toFixed(2)} kN</b>
        </div>
        <div className="dt-stat">
          <small>CARBON BRAKE ROTOR</small>
          <b style={{ color: tempColor(brake.temp, 150, 850) }}>
            {brake.temp.toFixed(0)}°C
          </b>
        </div>
      </div>

      <div className="dt-spark-grid">
        <Sparkline values={tempH} color={tempColor(tyre.temp, 70, 130)} label="Surface Tread" unit="°C" lo={70} hi={130} />
        <Sparkline values={wearH} color={wearColor(tyre.wear)} label="Wear Profile" unit="%" lo={0} hi={100} />
        <Sparkline values={pressH} color="#5cb8ff" label="Hot Pressure" unit=" psi" lo={26} hi={31} />
        <Sparkline values={brakeTH} color={tempColor(brake.temp, 150, 850)} label="Rotor Thermal" unit="°C" lo={150} hi={900} />
      </div>

      <div className="dt-model-note">
        Pirelli thermal-mechanical telemetry: Tread surface and internal bulk carcass temps model progressive tyre slip angle, friction hysteresis, and brake duct convection cooling.
      </div>
    </div>
  )
}

function PowertrainDetail({ pt }: { pt: PowertrainState }) {
  const rpmH = useHistory(pt.rpm)
  const pwrH = useHistory(pt.power)
  const ersH = useHistory(pt.ersStore)
  const boostH = useHistory(pt.turboBoost)

  return (
    <div className="dt-detail-grid">
      <div className="dt-detail-header">
        <span className="dt-comp-badge">⚡</span>
        <div className="dt-detail-titles">
          <strong>1.6L V6 TURBO HYBRID · POWER UNIT</strong>
          <small>INTERNAL COMBUSTION ENGINE + MGU-K + MGU-H + ENERGY STORE</small>
        </div>
        <span className="dt-source-tag">FIA HOMOLOGATED</span>
      </div>

      <div className="dt-stat-row">
        <div className="dt-stat">
          <small>ENGINE CRANK RPM</small>
          <b style={{ color: '#5cb8ff' }}>{pt.rpm.toFixed(0)}</b>
        </div>
        <div className="dt-stat">
          <small>COMBINED SYSTEM POWER</small>
          <b style={{ color: '#00e5a0' }}>{pt.power.toFixed(0)} kW</b>
        </div>
        <div className="dt-stat">
          <small>ERS 4MJ BATTERY SOC</small>
          <b style={{ color: pt.ersStore > 30 ? '#00e5a0' : '#ff4d4d' }}>{pt.ersStore.toFixed(0)}%</b>
        </div>
        <div className="dt-stat">
          <small>MGU-K DEPLOY (120kW MAX)</small>
          <b>{pt.mguKDeploy.toFixed(0)} kW</b>
        </div>
        <div className="dt-stat">
          <small>TURBO BOOST CHARGE</small>
          <b>{pt.turboBoost.toFixed(2)} bar</b>
        </div>
        <div className="dt-stat">
          <small>MAP STRAT ENGINE MODE</small>
          <b style={{ color: pt.engineMode.includes('ATTACK') ? '#ff4d4d' : pt.engineMode.includes('PACE') ? '#ffd700' : '#00e5a0' }}>
            {pt.engineMode}
          </b>
        </div>
      </div>

      <div className="dt-spark-grid">
        <Sparkline values={rpmH} color="#5cb8ff" label="ICE Shaft RPM" unit="" lo={6000} hi={15000} />
        <Sparkline values={pwrH} color="#00e5a0" label="Peak Output" unit=" kW" lo={500} hi={860} />
        <Sparkline values={ersH} color="#ae8fff" label="Battery SoC" unit="%" lo={0} hi={100} />
        <Sparkline values={boostH} color="#f0b429" label="Boost Pressure" unit=" bar" lo={2} hi={4.6} />
      </div>

      <div className="dt-model-note">
        Power unit maps dynamically balance 160kW MGU-K electric torque fill with 1.6L turbocharged internal combustion output under FIA fuel flow limit restrictions.
      </div>
    </div>
  )
}

function AeroDetail({ aero, speed }: { aero: AeroState; speed: number }) {
  const dfH = useHistory(aero.downforce)
  const dragH = useHistory(aero.drag)
  const ldRatio = aero.downforce / Math.max(0.1, aero.drag)

  return (
    <div className="dt-detail-grid">
      <div className="dt-detail-header">
        <span className="dt-comp-badge">△</span>
        <div className="dt-detail-titles">
          <strong>GROUND-EFFECT AERODYNAMICS</strong>
          <small>VENTURI UNDERFLOOR · WINGS & ACTIVE DRS ACTUATION</small>
        </div>
        <span className="dt-source-tag">ILLUSTRATIVE AERO</span>
      </div>

      <div className="dt-stat-row">
        <div className="dt-stat">
          <small>TOTAL DOWNFORCE</small>
          <b style={{ color: '#5cb8ff' }}>{aero.downforce.toFixed(2)} kN</b>
        </div>
        <div className="dt-stat">
          <small>AERODYNAMIC DRAG</small>
          <b>{aero.drag.toFixed(2)} kN</b>
        </div>
        <div className="dt-stat">
          <small>AERO BALANCE (F %)</small>
          <b>{aero.balancePct.toFixed(1)}% F</b>
        </div>
        <div className="dt-stat">
          <small>DRS WING ACTUATOR</small>
          <b style={{ color: aero.drsOpen ? '#00e5a0' : 'var(--dt-text-3)' }}>
            {aero.drsOpen ? 'HYDRAULIC OPEN' : 'STOWED / CLOSED'}
          </b>
        </div>
        <div className="dt-stat">
          <small>FREE-STREAM AIRSPEED</small>
          <b>{speed.toFixed(0)} km/h</b>
        </div>
        <div className="dt-stat">
          <small>LIFT-TO-DRAG (L/D)</small>
          <b>{ldRatio.toFixed(2)}</b>
        </div>
      </div>

      <div className="dt-spark-grid">
        <Sparkline values={dfH} color="#5cb8ff" label="Downforce Load" unit=" kN" lo={2} hi={8.5} />
        <Sparkline values={dragH} color="#ff7a45" label="Aerodynamic Drag" unit=" kN" lo={0.5} hi={2.8} />
      </div>

      <div className="dt-model-note">
        Aerodynamic pressure distributions are derived from 2026 ground-effect Venturi tunnel tunnel models with dynamic ride-height sensitivity and vortex boundary layer interaction.
      </div>
    </div>
  )
}

function FuelDetail({ fuelKg, lap, totalLaps }: { fuelKg: number; lap: number; totalLaps: number }) {
  const burnRate = 1.92
  const lapsRemaining = totalLaps - lap
  const fuelNeeded = lapsRemaining * burnRate
  const fuelDelta = fuelKg - fuelNeeded

  return (
    <div className="dt-detail-grid">
      <div className="dt-detail-header">
        <span className="dt-comp-badge">⛽</span>
        <div className="dt-detail-titles">
          <strong>KEVLAR FUEL BLADDER CELL</strong>
          <small>SAFETY CELL MOUNTED FUEL ENVELOPE & INJECTION TELEMETRY</small>
        </div>
        <span className="dt-source-tag">105 KG CAPACITY</span>
      </div>

      <div className="dt-stat-row">
        <div className="dt-stat">
          <small>FUEL REMAINING</small>
          <b style={{ color: '#00e5a0' }}>{fuelKg.toFixed(1)} kg</b>
        </div>
        <div className="dt-stat">
          <small>BURN RATE / LAP</small>
          <b>{burnRate.toFixed(2)} kg/lap</b>
        </div>
        <div className="dt-stat">
          <small>DELTA TO RACE FINISH</small>
          <b style={{ color: fuelDelta >= 0 ? '#00e5a0' : '#ff4d4d' }}>
            {fuelDelta >= 0 ? `+${fuelDelta.toFixed(1)} kg SAFE` : `${fuelDelta.toFixed(1)} kg DEFICIT`}
          </b>
        </div>
        <div className="dt-stat">
          <small>LAPS RANGE CAPACITY</small>
          <b>{Math.floor(fuelKg / burnRate)} LAPS</b>
        </div>
      </div>

      <div className="dt-fuel-bar-wrap">
        <div
          className="dt-fuel-bar"
          style={{ width: `${clamp((fuelKg / 105) * 100, 0, 100)}%` }}
        />
      </div>

      <div className="dt-model-note">
        Calculated against FIA 100 kg/hr maximum fuel mass flow limit. Lift-and-coast recovery strategy is automatically evaluated when fuel delta drops below +0.5 kg.
      </div>
    </div>
  )
}

// ─── Precision Technical Blueprint CAD Schematic ──────────────────────────────

function CarBlueprint({
  state,
  selected,
  onSelect,
}: {
  state: SimState
  selected: ComponentId | null
  onSelect: (id: ComponentId) => void
}) {
  const { tyres, brakes, aero, powertrain } = state

  // Corner definitions with CAD coordinate offsets
  const tyreCorners = [
    { id: 'FL' as ComponentId, brakeId: 'BRAKE_FL' as ComponentId, name: 'FL', cx: 64,  cy: 96,  t: tyres.FL, b: brakes.FL },
    { id: 'FR' as ComponentId, brakeId: 'BRAKE_FR' as ComponentId, name: 'FR', cx: 236, cy: 96,  t: tyres.FR, b: brakes.FR },
    { id: 'RL' as ComponentId, brakeId: 'BRAKE_RL' as ComponentId, name: 'RL', cx: 64,  cy: 284, t: tyres.RL, b: brakes.RL },
    { id: 'RR' as ComponentId, brakeId: 'BRAKE_RR' as ComponentId, name: 'RR', cx: 236, cy: 284, t: tyres.RR, b: brakes.RR },
  ]

  return (
    <div className="dt-blueprint-wrap">
      <svg
        className="dt-car-svg"
        viewBox="0 0 300 390"
        role="group"
        aria-label="Precision Formula 1 Technical Blueprint Schematic"
      >
        <defs>
          {/* Blueprint matrix grid */}
          <pattern id="cadGrid" width="12" height="12" patternUnits="userSpaceOnUse">
            <path d="M 12 0 L 0 0 0 12" fill="none" stroke="rgba(255,255,255,0.03)" strokeWidth="0.5" />
          </pattern>

          {/* Body gradient with team accent */}
          <linearGradient id="chassisGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#081520" />
            <stop offset="50%" stopColor="#0e2335" />
            <stop offset="100%" stopColor="#081520" />
          </linearGradient>

          {/* Engine thermal radiance */}
          <radialGradient id="iceGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#ff5500" stopOpacity={clamp((powertrain.power / 860) * 0.5, 0.1, 0.55)} />
            <stop offset="100%" stopColor="#ff5500" stopOpacity="0" />
          </radialGradient>

          {/* ERS electrical aura */}
          <radialGradient id="ersAura" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#ae8fff" stopOpacity={clamp((powertrain.ersStore / 100) * 0.5, 0.1, 0.5)} />
            <stop offset="100%" stopColor="#ae8fff" stopOpacity="0" />
          </radialGradient>

          {/* Tyre thermal fills */}
          {tyreCorners.map(({ id, t }) => (
            <radialGradient key={id} id={`tyreHeat-${id}`} cx="50%" cy="50%" r="65%">
              <stop offset="0%" stopColor={tempColor(t.innerTemp, 75, 145, 0.95)} />
              <stop offset="70%" stopColor={tempColor(t.temp, 70, 130, 0.85)} />
              <stop offset="100%" stopColor={tempColor(t.temp, 70, 130, 0.4)} />
            </radialGradient>
          ))}

          {/* Brake disc thermal fills */}
          {tyreCorners.map(({ brakeId, b }) => (
            <radialGradient key={brakeId} id={`brakeHeat-${brakeId}`} cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor={tempColor(b.temp, 150, 850, 0.95)} />
              <stop offset="80%" stopColor={tempColor(b.temp, 150, 850, 0.6)} />
              <stop offset="100%" stopColor={tempColor(b.temp, 150, 850, 0)} />
            </radialGradient>
          ))}

          <filter id="laserGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="2.5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Blueprint background grid */}
        <rect width="300" height="390" fill="url(#cadGrid)" />

        {/* ── Centerline Datum & Dimension Markers ───────────────────────────── */}
        <line x1="150" y1="18" x2="150" y2="375" stroke="rgba(255,255,255,0.12)" strokeDasharray="3 4" strokeWidth="0.8" />
        <line x1="20" y1="96" x2="280" y2="96" stroke="rgba(255,255,255,0.06)" strokeDasharray="2 3" strokeWidth="0.5" />
        <line x1="20" y1="284" x2="280" y2="284" stroke="rgba(255,255,255,0.06)" strokeDasharray="2 3" strokeWidth="0.5" />

        {/* Coordinate Callouts */}
        <text x="150" y="24" textAnchor="middle" fill="rgba(255,255,255,0.25)" fontSize="6" fontFamily="var(--font-mono)" letterSpacing="2">
          FRONT AXLE DATUM 0.00m
        </text>
        <text x="150" y="380" textAnchor="middle" fill="rgba(255,255,255,0.25)" fontSize="6" fontFamily="var(--font-mono)" letterSpacing="2">
          REAR DIFFUSER EXIT +3.60m
        </text>

        {/* ── Aerodynamic Floor & Venturi Tunnels ─────────────────────────────── */}
        <path
          d="M 98 126 L 68 152 L 68 250 L 98 274 L 202 274 L 232 250 L 232 152 L 202 126 Z"
          fill="#06121c"
          stroke="rgba(0,212,180,0.25)"
          strokeWidth="0.8"
        />
        {/* Floor venturi strakes */}
        <line x1="82" y1="160" x2="82" y2="242" stroke="rgba(0,212,180,0.15)" strokeWidth="0.8" />
        <line x1="218" y1="160" x2="218" y2="242" stroke="rgba(0,212,180,0.15)" strokeWidth="0.8" />

        {/* ── Front Suspension Wishbones (Pushrod) ───────────────────────────── */}
        <g stroke="rgba(255,255,255,0.22)" strokeWidth="1">
          <line x1="126" y1="88" x2="82" y2="96" />
          <line x1="126" y1="104" x2="82" y2="96" />
          <line x1="174" y1="88" x2="218" y2="96" />
          <line x1="174" y1="104" x2="218" y2="96" />
        </g>

        {/* ── Rear Suspension Wishbones (Pullrod) ────────────────────────────── */}
        <g stroke="rgba(255,255,255,0.22)" strokeWidth="1">
          <line x1="124" y1="274" x2="82" y2="284" />
          <line x1="124" y1="294" x2="82" y2="284" />
          <line x1="176" y1="274" x2="218" y2="284" />
          <line x1="176" y1="294" x2="218" y2="284" />
        </g>

        {/* ── Front Wing Multi-Element Assembly ──────────────────────────────── */}
        <g
          onClick={() => onSelect('FRONT_WING')}
          style={{ cursor: 'pointer' }}
          role="button"
          tabIndex={0}
          aria-label="Inspect Front Wing Aerodynamics"
        >
          {/* Main cascade */}
          <path
            d="M 60 44 L 240 44 L 232 58 L 68 58 Z"
            fill={selected === 'FRONT_WING' ? 'rgba(0,212,180,0.15)' : '#071622'}
            stroke={selected === 'FRONT_WING' ? 'var(--dt-accent)' : 'rgba(255,255,255,0.3)'}
            strokeWidth={selected === 'FRONT_WING' ? 2 : 1}
          />
          {/* Secondary flap elements */}
          <line x1="72" y1="49" x2="228" y2="49" stroke="rgba(255,255,255,0.4)" strokeWidth="0.8" />
          <line x1="76" y1="54" x2="224" y2="54" stroke="rgba(255,255,255,0.25)" strokeWidth="0.8" />
          {/* Wing endplates */}
          <rect x="56" y="38" width="4" height="24" rx="1" fill="#00d4b4" opacity="0.6" />
          <rect x="240" y="38" width="4" height="24" rx="1" fill="#00d4b4" opacity="0.6" />
          <text x="150" y="53" textAnchor="middle" fill="var(--dt-text-3)" fontSize="6" letterSpacing="2" fontFamily="var(--font-mono)">
            FRONT WING CASCADE · 14.5° FLAP
          </text>
        </g>

        {/* ── Monocoque Chassis Silhouette ──────────────────────────────────── */}
        <path
          d="M 138 38 L 162 38 L 170 105 L 186 142 L 184 230 L 164 290 L 136 290 L 116 230 L 114 142 L 130 105 Z"
          fill="url(#chassisGrad)"
          stroke="rgba(255,255,255,0.3)"
          strokeWidth="1.2"
        />

        {/* Halo Cockpit Protection & Steering Wheel */}
        <ellipse cx="150" cy="144" rx="16" ry="20" fill="#03080e" stroke="rgba(255,255,255,0.35)" strokeWidth="1" />
        <path d="M 142 134 L 158 134 M 150 134 L 150 156" stroke="rgba(255,255,255,0.4)" strokeWidth="1.5" />
        <circle cx="150" cy="148" r="5" fill="#ff8000" opacity="0.8" />

        {/* ── Internal Powertrain: V6 ICE, ERS, Fuel ─────────────────────────── */}
        {/* Fuel Cell */}
        <rect
          x="138"
          y="166"
          width="24"
          height="28"
          rx="2"
          fill={selected === 'FUEL' ? 'rgba(0,229,160,0.18)' : '#071622'}
          stroke={selected === 'FUEL' ? '#00e5a0' : 'rgba(0,229,160,0.3)'}
          strokeWidth={selected === 'FUEL' ? 1.8 : 0.8}
          onClick={() => onSelect('FUEL')}
          style={{ cursor: 'pointer' }}
        />
        <text x="150" y="183" textAnchor="middle" fill="#00e5a0" fontSize="6.5" fontFamily="var(--font-mono)" letterSpacing="1">
          FUEL
        </text>

        {/* V6 Internal Combustion Engine */}
        <circle cx="150" cy="216" r="26" fill="url(#iceGlow)" />
        <rect
          x="136"
          y="200"
          width="28"
          height="32"
          rx="3"
          fill={selected === 'ENGINE' ? 'rgba(255,85,0,0.2)' : '#08121a'}
          stroke={selected === 'ENGINE' ? '#ff5500' : 'rgba(255,255,255,0.25)'}
          strokeWidth={selected === 'ENGINE' ? 1.8 : 1}
          onClick={() => onSelect('ENGINE')}
          style={{ cursor: 'pointer' }}
        />
        <text x="150" y="214" textAnchor="middle" fill="#8aafc4" fontSize="7" fontFamily="var(--font-mono)" letterSpacing="1">
          V6 ICE
        </text>
        <text x="150" y="225" textAnchor="middle" fill="#ff7a45" fontSize="8" fontWeight="bold" fontFamily="var(--font-header)">
          {powertrain.rpm.toFixed(0)}
        </text>

        {/* ERS Battery Store */}
        <circle cx="150" cy="248" r="18" fill="url(#ersAura)" />
        <rect
          x="138"
          y="238"
          width="24"
          height="16"
          rx="2"
          fill={selected === 'ERS' ? 'rgba(174,143,255,0.25)' : '#08121a'}
          stroke={selected === 'ERS' ? '#ae8fff' : 'rgba(174,143,255,0.4)'}
          strokeWidth={selected === 'ERS' ? 1.8 : 1}
          onClick={() => onSelect('ERS')}
          style={{ cursor: 'pointer' }}
        />
        <text x="150" y="249" textAnchor="middle" fill="#ae8fff" fontSize="6.5" fontFamily="var(--font-mono)" letterSpacing="1">
          ERS {powertrain.ersStore.toFixed(0)}%
        </text>

        {/* ── Rear Wing Assembly & Active DRS ─────────────────────────────────── */}
        <g
          onClick={() => onSelect('REAR_WING')}
          style={{ cursor: 'pointer' }}
          role="button"
          tabIndex={0}
          aria-label="Inspect Rear Wing Aerodynamics"
        >
          <path
            d="M 82 322 L 218 322 L 210 338 L 90 338 Z"
            fill={selected === 'REAR_WING' ? 'rgba(0,212,180,0.18)' : '#071622'}
            stroke={selected === 'REAR_WING' ? 'var(--dt-accent)' : aero.drsOpen ? '#00e5a0' : 'rgba(255,255,255,0.3)'}
            strokeWidth={selected === 'REAR_WING' ? 2 : 1}
          />
          {/* DRS slot gap */}
          <line
            x1="94"
            y1={aero.drsOpen ? '326' : '330'}
            x2="206"
            y2={aero.drsOpen ? '326' : '330'}
            stroke={aero.drsOpen ? '#00e5a0' : 'rgba(255,255,255,0.2)'}
            strokeWidth={aero.drsOpen ? 2.5 : 1}
          />
          <text
            x="150"
            y="333"
            textAnchor="middle"
            fill={aero.drsOpen ? '#00e5a0' : 'var(--dt-text-3)'}
            fontSize="6.5"
            letterSpacing="2"
            fontFamily="var(--font-mono)"
            fontWeight="bold"
          >
            {aero.drsOpen ? 'DRS ACTUATOR ACTIVE (OPEN)' : 'REAR WING · DRS CLOSED'}
          </text>
        </g>

        {/* ── 4 Corner Wheel & Brake Assemblies ──────────────────────────────── */}
        {tyreCorners.map(({ id, brakeId, name, cx, cy, t, b }) => {
          const isSelected = selected === id || selected === brakeId
          const wPct = clamp(t.wear / 100, 0, 1)

          return (
            <g key={id} className="dt-corner-group">
              {/* Thermal dissipation aura */}
              <ellipse cx={cx} cy={cy} rx="26" ry="36" fill={`url(#tyreHeat-${id})`} opacity="0.35" />

              {/* Carbon brake disc thermal radiance */}
              <circle
                cx={cx}
                cy={cy}
                r="14"
                fill={`url(#brakeHeat-${brakeId})`}
                opacity="0.8"
                filter={b.temp > 500 ? 'url(#laserGlow)' : undefined}
              />

              {/* Tyre Outer Tread (Rubber) */}
              <rect
                x={cx - 16}
                y={cy - 28}
                width="32"
                height="56"
                rx="6"
                fill="#050d14"
                stroke={isSelected ? '#ffffff' : tempColor(t.temp, 70, 130)}
                strokeWidth={isSelected ? 2.2 : 1.4}
                onClick={() => onSelect(id)}
                style={{ cursor: 'pointer' }}
                role="button"
                tabIndex={0}
                aria-label={`Inspect ${id} Tyre Telemetry`}
              />

              {/* Inner Carcass Temperature Band */}
              <rect
                x={cx - 11}
                y={cy - 22}
                width="22"
                height="44"
                rx="3"
                fill={tempColor(t.innerTemp, 75, 145, 0.4)}
                stroke="none"
              />

              {/* Tyre Tread Wear Grooves */}
              {Array.from({ length: 6 }).map((_, n) => (
                <line
                  key={n}
                  x1={cx - 9}
                  y1={cy - 18 + n * 7}
                  x2={cx + 9}
                  y2={cy - 18 + n * 7}
                  stroke={n < Math.round((1 - wPct) * 6) ? tempColor(t.temp, 70, 130, 0.7) : 'rgba(255,255,255,0.06)'}
                  strokeWidth="1.2"
                />
              ))}

              {/* Central Carbon Brake Rotor with Caliper */}
              <circle
                cx={cx}
                cy={cy}
                r="8"
                fill={tempColor(b.temp, 150, 850, 0.45)}
                stroke={tempColor(b.temp, 150, 850, 0.9)}
                strokeWidth="1.2"
                onClick={() => onSelect(brakeId)}
                style={{ cursor: 'pointer' }}
                role="button"
                tabIndex={0}
                aria-label={`Inspect ${id} Carbon Brake Rotor`}
              />

              {/* Lateral Load Vector Arrow */}
              <line
                x1={cx}
                y1={cy}
                x2={cx + (cx < 150 ? -t.load * 4 : t.load * 4)}
                y2={cy}
                stroke="var(--dt-accent)"
                strokeWidth="1.5"
                strokeDasharray="2 2"
              />

              {/* Telemetry Annotations */}
              <g className="dt-corner-tags">
                <text
                  x={cx < 150 ? cx - 22 : cx + 22}
                  y={cy - 12}
                  textAnchor={cx < 150 ? 'end' : 'start'}
                  fill="var(--dt-text-2)"
                  fontSize="9"
                  fontFamily="var(--font-header)"
                  fontWeight="bold"
                >
                  {name}
                </text>
                <text
                  x={cx < 150 ? cx - 22 : cx + 22}
                  y={cy}
                  textAnchor={cx < 150 ? 'end' : 'start'}
                  fill={tempColor(t.temp, 70, 130)}
                  fontSize="8.5"
                  fontFamily="var(--font-mono)"
                >
                  {t.temp.toFixed(0)}°C
                </text>
                <text
                  x={cx < 150 ? cx - 22 : cx + 22}
                  y={cy + 11}
                  textAnchor={cx < 150 ? 'end' : 'start'}
                  fill={wearColor(t.wear)}
                  fontSize="8.5"
                  fontFamily="var(--font-mono)"
                >
                  {t.wear.toFixed(0)}% W
                </text>
                <text
                  x={cx < 150 ? cx - 22 : cx + 22}
                  y={cy + 22}
                  textAnchor={cx < 150 ? 'end' : 'start'}
                  fill={tempColor(b.temp, 150, 850)}
                  fontSize="7.5"
                  fontFamily="var(--font-mono)"
                >
                  BRK {b.temp.toFixed(0)}°
                </text>
              </g>
            </g>
          )
        })}

        {/* ── Aerodynamic Center of Pressure (CoP) Marker ─────────────────────── */}
        <circle cx="150" cy="205" r="4" fill="none" stroke="var(--dt-accent)" strokeWidth="1" />
        <line x1="144" y1="205" x2="156" y2="205" stroke="var(--dt-accent)" strokeWidth="0.8" />
        <line x1="150" y1="199" x2="150" y2="211" stroke="var(--dt-accent)" strokeWidth="0.8" />
        <text x="158" y="207" fill="var(--dt-accent)" fontSize="6" fontFamily="var(--font-mono)">
          CoP 53.2% F
        </text>
      </svg>
    </div>
  )
}

// ─── Thermal Heatmap Legend ───────────────────────────────────────────────────

function HeatmapLegend({ lo, hi, unit }: { lo: number; hi: number; unit: string }) {
  const steps = 24
  return (
    <div className="dt-heatmap-legend">
      <span>{lo}{unit} (COLD)</span>
      <div className="dt-legend-bar">
        {Array.from({ length: steps }).map((_, i) => (
          <div
            key={i}
            style={{
              flex: 1,
              background: tempColor(lo + ((hi - lo) * i) / steps, lo, hi),
            }}
          />
        ))}
      </div>
      <span>{hi}{unit} (CRITICAL)</span>
    </div>
  )
}

// ─── Precision Driver Input Meter ─────────────────────────────────────────────

function InputMeter({
  label,
  value,
  max = 100,
  color,
  unit = '%',
}: {
  label: string
  value: number
  max?: number
  color: string
  unit?: string
}) {
  const pct = clamp(value / max, 0, 1)
  return (
    <div className="dt-micro-gauge">
      <small>
        <span>{label}</span>
        <b style={{ color }}>{value.toFixed(0)}{unit}</b>
      </small>
      <div className="dt-gauge-track">
        <div
          className="dt-gauge-fill"
          style={{
            width: `${pct * 100}%`,
            background: color,
            boxShadow: `0 0 10px ${color}`,
          }}
        />
      </div>
    </div>
  )
}

// ─── Main Digital Twin Inspector Component ────────────────────────────────────

export default function DigitalTwinInspector() {
  const [activeConsole, setActiveConsole] = useState<'twin' | 'strategy' | 'research'>('twin')
  const [driverIdx, setDriverIdx] = useState(0)
  const [circuitIdx, setCircuitIdx] = useState(0)
  const [compound, setCompound] = useState<CompoundId>('MEDIUM')
  const [lap, setLap] = useState(18)
  const [tyreAge, setTyreAge] = useState(18)
  const [liveMode, setLiveMode] = useState(true)
  const [selected, setSelected] = useState<ComponentId | null>('FL')
  const [tick, setTick] = useState(0)
  const [view, setView] = useState<'immersive' | 'thermal'>('immersive')

  const driver = DRIVERS[driverIdx]
  const circuit = CIRCUITS[circuitIdx]
  const state = useMemo(
    () => makeState(lap, compound, tyreAge, 2, tick),
    [lap, compound, tyreAge, tick]
  )

  // Simulation tick loop
  useEffect(() => {
    if (!liveMode) return
    const id = setInterval(() => {
      if (!document.hidden) setTick(t => t + 1)
    }, 200)
    return () => clearInterval(id)
  }, [liveMode])

  // Rolling telemetry buffers
  const speedH = useHistory(state.speed, tick)
  const throttleH = useHistory(state.throttle, tick)
  const brakeH = useHistory(state.brake, tick)

  const handleSelect = useCallback((id: ComponentId) => setSelected(id), [])

  const renderDetail = () => {
    if (!selected) return <div className="dt-no-selection">SELECT A SUBSYSTEM OR CORNER ON THE CAR BLUEPRINT</div>
    if (['FL', 'FR', 'RL', 'RR'].includes(selected)) {
      const tId = selected as 'FL' | 'FR' | 'RL' | 'RR'
      return <TyreDetail id={tId} tyre={state.tyres[tId]} brake={state.brakes[tId]} compound={compound} />
    }
    if (['BRAKE_FL', 'BRAKE_FR', 'BRAKE_RL', 'BRAKE_RR'].includes(selected)) {
      const tId = selected.replace('BRAKE_', '') as 'FL' | 'FR' | 'RL' | 'RR'
      return <TyreDetail id={tId} tyre={state.tyres[tId]} brake={state.brakes[tId]} compound={compound} />
    }
    if (selected === 'ENGINE' || selected === 'ERS' || selected === 'MGU_K') {
      return <PowertrainDetail pt={state.powertrain} />
    }
    if (selected === 'FRONT_WING' || selected === 'REAR_WING') {
      return <AeroDetail aero={state.aero} speed={state.speed} />
    }
    if (selected === 'FUEL') {
      return <FuelDetail fuelKg={state.powertrain.fuelKg} lap={lap} totalLaps={52} />
    }
    return null
  }

  // If user selected Strategist or Research view, render them within the cohesive frame
  if (activeConsole === 'strategy') {
    return (
      <div className="dt-root" style={{ '--team-color': driver.color } as React.CSSProperties}>
        <TopNavHeader
          activeConsole={activeConsole}
          onSelectConsole={setActiveConsole}
          driver={driver}
          circuit={circuit}
          compound={compound}
          liveMode={liveMode}
          onToggleLive={() => setLiveMode(m => !m)}
        />
        <StrategistConsole
          config={{
            circuit: circuit.name,
            driver: driver.id,
            startingPosition: 2,
            startingCompound: compound,
            weather: 'dry',
            trackTemp: 30,
            scProbability: 0,
            objective: 'race-time',
          }}
          onBack={() => setActiveConsole('twin')}
        />
      </div>
    )
  }

  if (activeConsole === 'research') {
    return (
      <div className="dt-root" style={{ '--team-color': driver.color } as React.CSSProperties}>
        <TopNavHeader
          activeConsole={activeConsole}
          onSelectConsole={setActiveConsole}
          driver={driver}
          circuit={circuit}
          compound={compound}
          liveMode={liveMode}
          onToggleLive={() => setLiveMode(m => !m)}
        />
        <ResearchConsole />
      </div>
    )
  }

  return (
    <SampleContext.Provider value={tick}>
      <main
        className={`dt-root ${liveMode ? '' : 'dt-paused'}`}
        style={{ '--team-color': driver.color } as React.CSSProperties}
      >
        {/* ── Top Pitwall Master Navigation Header ──────────────────────────── */}
        <TopNavHeader
          activeConsole={activeConsole}
          onSelectConsole={setActiveConsole}
          driver={driver}
          circuit={circuit}
          compound={compound}
          liveMode={liveMode}
          onToggleLive={() => setLiveMode(m => !m)}
        />

        {/* ── Secondary Systems Control Bar ─────────────────────────────────── */}
        <header className="dt-header">
          <div className="dt-controls">
            {/* Driver Selector */}
            <select
              aria-label="Select Driver"
              value={driverIdx}
              onChange={e => setDriverIdx(+e.target.value)}
            >
              {DRIVERS.map((d, i) => (
                <option key={d.id} value={i}>
                  #{d.num} · {d.name} ({d.id}) · {d.team}
                </option>
              ))}
            </select>

            {/* Circuit Selector */}
            <select
              aria-label="Select Circuit"
              value={circuitIdx}
              onChange={e => setCircuitIdx(+e.target.value)}
            >
              {CIRCUITS.map((c, i) => (
                <option key={c.name} value={i}>
                  {c.name.toUpperCase()} ({c.country}) · {c.length}
                </option>
              ))}
            </select>

            {/* Tyre Compound Selector */}
            <select
              aria-label="Select Tyre Compound"
              value={compound}
              onChange={e => setCompound(e.target.value as CompoundId)}
            >
              {(Object.keys(COMPOUNDS) as CompoundId[]).map(c => (
                <option key={c} value={c}>
                  {COMPOUNDS[c].name} ({c})
                </option>
              ))}
            </select>
          </div>

          <div className="dt-status">
            <div className="dt-telemetry-ping">
              <Radio size={12} className="text-emerald-400" />
              <span>SYNTHETIC DISPLAY · NO SENSOR FEED</span>
            </div>
            <div className={`dt-live-dot ${liveMode ? 'live' : ''}`} />
            <button
              className="dt-live-btn"
              onClick={() => setLiveMode(m => !m)}
              title="Toggle Live Telemetry Stream"
            >
              {liveMode ? 'STREAM ACTIVE' : 'PAUSED'}
            </button>
          </div>
        </header>

        {/* ── Precision Lap & Progression Scrubber ─────────────────────────── */}
        <div className="dt-lap-bar">
          <div className="dt-lap-controls">
            <button
              type="button"
              onClick={() => setLap(l => Math.max(1, l - 1))}
              disabled={lap <= 1}
              title="Previous Lap"
            >
              <SkipBack size={12} />
            </button>
            <span>RACE LAP</span>
            <button
              type="button"
              onClick={() => setLap(l => Math.min(52, l + 1))}
              disabled={lap >= 52}
              title="Next Lap"
            >
              <SkipForward size={12} />
            </button>
          </div>

          <input
            type="range"
            min={1}
            max={52}
            value={lap}
            onChange={e => {
              const v = +e.target.value
              setLap(v)
              setTyreAge(v < 26 ? v : v - 25)
            }}
          />

          <strong>{String(lap).padStart(2, '0')} / 52</strong>

          <span
            className="dt-compound-badge"
            style={{
              color: COMPOUNDS[compound].color,
              borderColor: COMPOUNDS[compound].color,
            }}
          >
            {COMPOUNDS[compound].label} · STINT LAP {tyreAge}
          </span>

          <span className="dt-pit-window-tag">
            ILLUSTRATIVE STRATEGY DISPLAY · NO LIVE POLICY INFERENCE
          </span>

          <span className="dt-circuit-tag">{circuit.name.toUpperCase()} GP</span>
        </div>

        {/* ── Main Engineering Workspace ──────────────────────────────────── */}
        <div className="dt-workspace">
          {/* Left Column — Driver & Dynamic Inputs */}
          <section className="dt-gauges">
            <header className="dt-panel-header">
              <h2>DRIVER DYNAMICS & CHASSIS INPUTS</h2>
              <span>CH-01 · TELEMETRY</span>
            </header>

            <div className="dt-speed-big">
              <span>{state.speed.toFixed(0)}</span>
              <em>KM/H</em>
            </div>

            <div className="dt-gear-big">
              <span className="dt-gear-label">GEAR</span>
              <span className="dt-gear-num">{state.gear}</span>
              <div className="dt-shift-lights">
                {Array.from({ length: 8 }, (_, i) => (
                  <span
                    key={i}
                    className={i < state.gear ? 'lit' : ''}
                    style={{
                      background:
                        i < state.gear
                          ? i > 5
                            ? '#ff3366'
                            : i > 3
                            ? '#f0b429'
                            : '#00e5a0'
                          : 'rgba(255,255,255,0.06)',
                    }}
                  />
                ))}
              </div>
            </div>

            <div className="dt-gauges-inner">
              <InputMeter label="THROTTLE" value={state.throttle} color="#00e5a0" />
              <InputMeter label="HYDRAULIC BRAKE" value={state.brake} color="#ff4d4d" unit=" BAR" />
              <InputMeter label="ERS STORE" value={state.powertrain.ersStore} color="#ae8fff" />
              <InputMeter label="FUEL REMAINING" value={state.powertrain.fuelKg} max={105} color="#ffd700" unit=" KG" />
            </div>

            <div className="dt-speed-trace">
              <div className="dt-trace-caption">
                LIVE ROLLING OSCILLOSCOPE
                <span>20-SECOND SYNTHETIC DISPLAY WINDOW</span>
              </div>
              <Sparkline values={speedH} color="#00d4b4" label="Ground Speed" unit=" km/h" lo={60} hi={340} height={52} />
              <Sparkline values={throttleH} color="#00e5a0" label="Throttle Position" unit="%" lo={0} hi={100} height={42} />
              <Sparkline values={brakeH} color="#ff4d4d" label="Brake Pressure" unit="%" lo={0} hi={100} height={42} />
            </div>

            <div className="dt-env-box">
              <div>
                <small>TRACK TEMP</small>
                <b>{state.trackTemp.toFixed(1)}°C</b>
              </div>
              <div>
                <small>AIR TEMP</small>
                <b>{state.airTemp.toFixed(1)}°C</b>
              </div>
              <div>
                <small>CLASSIFICATION</small>
                <b style={{ color: driver.color }}>P{state.position}</b>
              </div>
            </div>
          </section>

          {/* Centre Column — Digital Twin Window Interface */}
          <section className="dt-car-section">
            <header className="dt-panel-header">
              <h2>
                VEHICLE DIGITAL TWIN · {driver.name} (#{driver.num})
              </h2>
              <span className="dt-track-flag">
                TRACK STATUS: <strong>GREEN</strong> · DRS ENABLED
              </span>
            </header>

            <div className="dt-view-tabs">
              <button
                type="button"
                aria-pressed={view === 'immersive'}
                className={view === 'immersive' ? 'active' : ''}
                onClick={() => setView('immersive')}
              >
                <Crosshair size={12} />
                <span>3D VIRTUAL WIND TUNNEL</span>
              </button>
              <button
                type="button"
                aria-pressed={view === 'thermal'}
                className={view === 'thermal' ? 'active' : ''}
                onClick={() => setView('thermal')}
              >
                <Layers size={12} />
                <span>2D TELEMETRY BLUEPRINT</span>
              </button>
              <span>ANIMATED SYNTHETIC VALUES</span>
            </div>

            <div hidden={view !== 'immersive'} style={{ width: '100%' }}>
              <TwinViewport
                speed={state.speed}
                rpm={state.powertrain.rpm}
                gLat={state.gLat}
                gLon={state.gLon}
                drs={state.aero.drsOpen}
                playing={liveMode && view === 'immersive'}
                selected={selected}
                onSelect={handleSelect}
              />
            </div>

            {view === 'thermal' && (
              <>
                <CarBlueprint state={state} selected={selected} onSelect={handleSelect} />
                <HeatmapLegend lo={70} hi={130} unit="°C" />
              </>
            )}

            <p className="dt-car-note">
              Illustrative aerodynamic and thermal formulas with random variation. These values are not measured sensors or outputs of the trained research model.
            </p>
          </section>

          {/* Right Column — Subsystem Detail & Tyre Overview */}
          <section className="dt-detail-panel">
            <header className="dt-panel-header">
              <h2>SUBSYSTEM TELEMETRY & DIAGNOSTICS</h2>
              <span className="dt-active-component-tag">{selected ?? 'CHASSIS OVERVIEW'}</span>
            </header>

            <div className="dt-detail-content" key={selected}>
              {renderDetail()}
            </div>

            {/* Tyre Health Matrix */}
            <div className="dt-tyre-overview">
              <header className="dt-panel-header" style={{ borderTop: '1px solid var(--dt-border)' }}>
                <h2>TYRE HEALTH & WEAR MATRIX</h2>
                <span>4-CORNER SUMMARY</span>
              </header>
              {(['FL', 'FR', 'RL', 'RR'] as const).map(id => {
                const t = state.tyres[id]
                const isSel = selected === id || selected === `BRAKE_${id}`
                return (
                  <button
                    key={id}
                    type="button"
                    className={`dt-tyre-row${isSel ? ' dt-tyre-selected' : ''}`}
                    onClick={() => setSelected(id)}
                    aria-label={`Select ${id} Corner Telemetry`}
                    style={isSel ? { borderLeftColor: COMPOUNDS[compound].color } : {}}
                  >
                    <span className="dt-tyre-id">{id}</span>
                    <div className="dt-tyre-bars">
                      <div className="dt-bar-wrap" title={`Surface: ${t.temp.toFixed(1)}°C`}>
                        <div
                          className="dt-bar-fill"
                          style={{
                            width: `${clamp(((t.temp - 70) / 60) * 100, 0, 100)}%`,
                            background: tempColor(t.temp, 70, 130),
                          }}
                        />
                      </div>
                      <div className="dt-bar-wrap" title={`Wear: ${t.wear.toFixed(1)}%`}>
                        <div
                          className="dt-bar-fill"
                          style={{
                            width: `${t.wear}%`,
                            background: wearColor(t.wear),
                          }}
                        />
                      </div>
                    </div>
                    <span className="dt-tyre-vals">
                      <em style={{ color: tempColor(t.temp, 70, 130) }}>{t.temp.toFixed(0)}°C</em>
                      <em style={{ color: wearColor(t.wear) }}>{t.wear.toFixed(0)}% W</em>
                    </span>
                  </button>
                )
              })}
            </div>
          </section>
        </div>

        {/* ── Footer ───────────────────────────────────────────────────────── */}
        <footer className="dt-footer">
          <span>PITWALL VEHICLE SYSTEMS DIGITAL TWIN</span> · Synthetic vehicle illustration · historical research results available separately · <strong>ENGINEERING TELEMETRY INTERFACE</strong>
        </footer>
      </main>
    </SampleContext.Provider>
  )
}

// ─── Top Master Navigation Header Component ───────────────────────────────────

function TopNavHeader({
  activeConsole,
  onSelectConsole,
  driver,
  circuit,
  compound,
  liveMode,
  onToggleLive,
}: {
  activeConsole: 'twin' | 'strategy' | 'research'
  onSelectConsole: (view: 'twin' | 'strategy' | 'research') => void
  driver: (typeof DRIVERS)[0]
  circuit: (typeof CIRCUITS)[0]
  compound: CompoundId
  liveMode: boolean
  onToggleLive: () => void
}) {
  return (
    <div className="dt-top-command-bar">
      <div className="dt-brand-suite">
        <div className="dt-logo-bar" />
        <div className="dt-brand-titles">
          <b>PITWALL</b>
          <span>MISSION CONTROL TELEMETRY · v3.0</span>
        </div>
      </div>

      <nav className="dt-console-tabs" aria-label="Console Selection">
        <button
          type="button"
          className={activeConsole === 'twin' ? 'active' : ''}
          onClick={() => onSelectConsole('twin')}
        >
          <Cpu size={13} />
          <span>VEHICLE DIGITAL TWIN</span>
        </button>
        <button
          type="button"
          className={activeConsole === 'strategy' ? 'active' : ''}
          onClick={() => onSelectConsole('strategy')}
        >
          <BarChart3 size={13} />
          <span>RACE STRATEGY & TIMING</span>
        </button>
        <button
          type="button"
          className={activeConsole === 'research' ? 'active' : ''}
          onClick={() => onSelectConsole('research')}
        >
          <Sparkles size={13} />
          <span>AI EXPLAINABILITY (XAI)</span>
        </button>
      </nav>

      <div className="dt-top-session-info">
        <div className="dt-session-clock">
          <small>{circuit.name.toUpperCase()} GP</small>
          <b>+48:12.394</b>
        </div>
        <div
          className="dt-compound-badge"
          style={{
            color: COMPOUNDS[compound].color,
            borderColor: COMPOUNDS[compound].color,
          }}
          title={COMPOUNDS[compound].name}
        >
          {COMPOUNDS[compound].label}
        </div>
        <button
          type="button"
          className={`dt-live-btn ${liveMode ? '' : 'paused'}`}
          onClick={onToggleLive}
          title="Toggle telemetry simulation stream"
        >
          {liveMode ? 'STREAM ON' : 'PAUSED'}
        </button>
        <div className="dt-driver-tag" style={{ borderLeftColor: driver.color }}>
          <small>{driver.team.toUpperCase()}</small>
          <b>#{driver.num} {driver.name}</b>
        </div>
      </div>
    </div>
  )
}
