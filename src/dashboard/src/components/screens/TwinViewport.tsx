import { useEffect, useRef, useState } from 'react'
import type { W17Scene, ViewState } from '../../../workstation/W17Scene'
import type { ComponentId } from '../../../workstation/RaceCar'
import { Wind, Box, Eye, Layers, Compass, RotateCcw, Activity } from 'lucide-react'

const parts = {
  fl: 'FL',
  fr: 'FR',
  rl: 'RL',
  rr: 'RR',
  'front-wing': 'FRONT_WING',
  'rear-wing': 'REAR_WING',
  'power-unit': 'ENGINE',
} as const

type Selection = typeof parts[keyof typeof parts]

export function TwinViewport({
  speed,
  rpm,
  gLat,
  gLon,
  drs,
  playing,
  selected,
  onSelect,
}: {
  speed: number
  rpm: number
  gLat: number
  gLon: number
  drs: boolean
  playing: boolean
  selected: string | null
  onSelect: (id: Selection) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const scene = useRef<W17Scene>()
  const select = useRef(onSelect)
  select.current = onSelect

  const [status, setStatus] = useState('LOADING 3D VISUALIZATION…')
  const [flow, setFlow] = useState(true)
  const [wireframe, setWireframe] = useState(false)
  const [xray, setXray] = useState(false)
  const [exploded, setExploded] = useState(false)
  const [reduced, setReduced] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia('(prefers-reduced-motion: reduce)').matches : false
  )

  const part = (Object.entries(parts).find(([, id]) => id === selected)?.[0] ?? null) as ComponentId | null

  const view = useRef<ViewState>(null!)
  view.current = {
    selected: part,
    wireframe,
    xray,
    isolate: false,
    explode: exploded ? 1 : 0,
    rotate: false,
    wheelMotion: { speed, paused: !playing || reduced },
    aero: {
      enabled: flow,
      speed,
      yaw: 0,
      density: 36,
      paused: !playing || reduced,
      mode: 'combined',
    },
  }

  useEffect(() => {
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)')
    const change = () => setReduced(preference.matches)
    preference.addEventListener('change', change)
    return () => preference.removeEventListener('change', change)
  }, [])

  useEffect(() => {
    let active = true
    import('../../../workstation/W17Scene')
      .then(({ W17Scene }) => {
        if (!active || !host.current) return
        try {
          scene.current = new W17Scene(
            host.current,
            view.current,
            key => {
              if (key in parts) select.current(parts[key as keyof typeof parts])
            },
            message => {
              if (active) setStatus(message)
            }
          )
          scene.current.setState(view.current)
        } catch {
          setStatus('3D hardware acceleration unavailable. Switch to Telemetry Blueprint.')
        }
      })
      .catch(() => {
        if (active) setStatus('3D CAD renderer offline. Telemetry Blueprint active.')
      })
    return () => {
      active = false
      scene.current?.dispose()
      scene.current = undefined
    }
  }, [])

  useEffect(() => {
    scene.current?.setState(view.current)
  }, [speed, playing, part, flow, wireframe, xray, exploded, reduced])

  // Total G magnitude
  const gTotal = Math.hypot(gLat, gLon)

  return (
    <div className="dt-immersive">
      {/* ── Precision Scene Toolbar ────────────────────────────────────────── */}
      <div className="dt-scene-tools" aria-label="3D Viewport Controls">
        <div className="dt-tool-group">
          <button
            type="button"
            className={flow ? 'active' : ''}
            aria-pressed={flow}
            onClick={() => setFlow(v => !v)}
            title="Toggle Aerodynamic Streamlines"
          >
            <Wind size={12} />
            <span>AERO FLOW</span>
          </button>
          <button
            type="button"
            className={wireframe ? 'active' : ''}
            aria-pressed={wireframe}
            onClick={() => setWireframe(v => !v)}
            title="Toggle Structural Wireframe Mesh"
          >
            <Box size={12} />
            <span>CAD MESH</span>
          </button>
          <button
            type="button"
            className={xray ? 'active' : ''}
            aria-pressed={xray}
            onClick={() => setXray(v => !v)}
            title="Toggle Internal Component X-Ray"
          >
            <Eye size={12} />
            <span>X-RAY</span>
          </button>
          <button
            type="button"
            className={exploded ? 'active' : ''}
            aria-pressed={exploded}
            onClick={() => setExploded(v => !v)}
            title="Toggle Exploded Assembly View"
          >
            <Layers size={12} />
            <span>EXPLODE</span>
          </button>
        </div>

        <div className="dt-tool-divider" />

        <div className="dt-tool-group">
          <button
            type="button"
            onClick={() => scene.current?.preset('top')}
            title="Top-down Aerodynamic Plan View"
          >
            <Compass size={12} />
            <span>PLAN (AERO)</span>
          </button>
          <button
            type="button"
            onClick={() => scene.current?.preset('side')}
            title="Side Profile View"
          >
            <span>PROFILE</span>
          </button>
          <button
            type="button"
            onClick={() => scene.current?.home()}
            title="Reset to Isometric Orbit"
          >
            <RotateCcw size={12} />
            <span>RESET</span>
          </button>
        </div>

        <div className="dt-viewport-meta">
          <span className="dt-telemetry-badge">
            <span className={`dt-telemetry-dot ${playing ? 'live' : ''}`} />
            {playing ? 'SYNTHETIC ANIMATION' : 'PAUSED FRAME'}
          </span>
        </div>
      </div>

      {/* ── 3D Viewport Canvas Stage ───────────────────────────────────────── */}
      <div className="dt-scene-stage">
        {/* Aerospace HUD Overlays */}
        <div className="dt-hud-bracket top-left" />
        <div className="dt-hud-bracket top-right" />
        <div className="dt-hud-bracket bottom-left" />
        <div className="dt-hud-bracket bottom-right" />

        <div className="dt-scene-heading">
          <div className="dt-sys-indicator">
            <span className="dt-sys-ch">CH-08</span>
            <span className="dt-sys-tag">AERODYNAMIC DIGITAL TWIN</span>
          </div>
          <strong>VIRTUAL WIND TUNNEL</strong>
          <small>ILLUSTRATIVE FLOW & SYNTHETIC CHASSIS VALUES</small>
        </div>

        <div className="dt-three-host" ref={host} />

        {status !== 'ready' && (
          <div className="dt-scene-status" role="status">
            <Activity className="animate-spin" size={16} />
            <span>{status}</span>
          </div>
        )}

        {/* Tactical G-Force Vector HUD */}
        <div className="dt-force-hud">
          <div className="dt-hud-title">G-ACCELERATION</div>
          <svg
            viewBox="0 0 100 100"
            role="img"
            aria-label={`Lateral force ${gLat.toFixed(1)}g, Longitudinal force ${gLon.toFixed(1)}g`}
          >
            <circle cx="50" cy="50" r="14" fill="none" stroke="rgba(255,255,255,0.08)" strokeDasharray="2 3" />
            <circle cx="50" cy="50" r="28" fill="none" stroke="rgba(255,255,255,0.12)" strokeDasharray="2 3" />
            <circle cx="50" cy="50" r="42" fill="none" stroke="rgba(0,212,180,0.25)" />
            <line x1="8" y1="50" x2="92" y2="50" stroke="rgba(255,255,255,0.08)" />
            <line x1="50" y1="8" x2="50" y2="92" stroke="rgba(255,255,255,0.08)" />
            {/* Vector arrow */}
            <line
              x1="50"
              y1="50"
              x2={50 + gLat * 9.5}
              y2={50 - gLon * 9.5}
              stroke="var(--dt-accent)"
              strokeWidth="2"
              strokeLinecap="round"
            />
            <circle
              className="dt-force-dot"
              cx={50 + gLat * 9.5}
              cy={50 - gLon * 9.5}
              r="4.5"
              fill="var(--dt-accent)"
            />
          </svg>
          <div className="dt-g-readout">
            <b>{gTotal.toFixed(2)}</b>
            <span>PEAK G</span>
          </div>
        </div>

        {/* Bottom Viewport Status Bar */}
        <div className="dt-scene-bottom">
          <div className="dt-nav-hint">
            <span>LEFT-CLICK: ORBIT</span>
            <span>RIGHT-CLICK: PAN</span>
            <span>SCROLL: ZOOM</span>
          </div>
          <div className="dt-aero-status">
            <span className={`dt-drs-tag ${drs ? 'open' : ''}`}>
              DRS {drs ? 'ACTIVE' : 'STOWED'}
            </span>
            <span className="dt-airspeed-tag">
              STREAM V: {(speed * 0.2777).toFixed(1)} m/s
            </span>
          </div>
        </div>
      </div>

      {/* ── Formula 1 Engine Shift-Light Array & Rev Counter ────────────────── */}
      <div className="dt-rpm-strip">
        <div className="dt-rpm-meta">
          <span>POWER UNIT REV ARRAY</span>
          <div className="dt-rpm-digits">
            <b>{Math.round(rpm).toLocaleString()}</b>
            <small>RPM</small>
          </div>
        </div>
        <div className="dt-rev-lights" role="progressbar" aria-valuenow={rpm} aria-valuemin={0} aria-valuemax={15000}>
          {Array.from({ length: 32 }, (_, i) => {
            const lit = i / 32 < rpm / 15000
            let color = 'rgba(255,255,255,0.06)'
            if (lit) {
              if (i > 27) color = '#ff3366' // Redline shift point
              else if (i > 20) color = '#f0b429' // Upper powerband
              else if (i > 12) color = '#00e5a0' // Nominal torque
              else color = '#00d4b4' // Base rpm
            }
            return (
              <i
                key={i}
                style={{
                  background: color,
                  boxShadow: lit ? `0 0 8px ${color}` : 'none',
                }}
              />
            )
          })}
        </div>
      </div>

      {/* ── Subsystem Quick-Select Bar ──────────────────────────────────────── */}
      <div className="dt-component-pills" aria-label="Direct component telemetry selector">
        <span className="dt-pills-label">INSPECT SUBSYSTEM:</span>
        {Object.entries(parts).map(([key, id]) => (
          <button
            key={key}
            type="button"
            aria-pressed={selected === id}
            className={selected === id ? 'selected' : ''}
            onClick={() => onSelect(id)}
          >
            {id.replace('_', ' ')}
          </button>
        ))}
      </div>

      <div className="dt-model-credit">
        <span>AERODYNAMIC GEOMETRY:</span> Mercedes-AMG F1 W17 Reference Digital Model · Visualization asset; no live telemetry calibration.
      </div>
    </div>
  )
}
