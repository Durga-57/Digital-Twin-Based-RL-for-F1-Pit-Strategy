import { useEffect, useRef, useState } from 'react'
import { COMPONENTS, type ComponentId } from './RaceCar'
import { defaultAero, type AeroSettings } from './AeroFlow'
import type { W17Scene, ViewState } from './W17Scene'

interface CarAssemblyProps {
  compound: string
  compoundColor: string
  lap: number
  pitAction?: string
  selected: ComponentId | null
  onSelect: (part: ComponentId | null) => void
  wireframe: boolean
  onWireframeChange?: (enabled: boolean) => void
}

const SUBSYSTEM_GROUPS = [
  {
    name: '01 Aero Surfaces',
    items: ['front-wing', 'floor', 'rear-wing'] as ComponentId[],
  },
  {
    name: '02 Corners & Running Gear',
    items: ['fl', 'fr', 'rl', 'rr'] as ComponentId[],
  },
  {
    name: '03 Chassis & Powertrain',
    items: ['cockpit', 'power-unit'] as ComponentId[],
  },
]

export function CarAssembly({
  compound,
  compoundColor,
  lap,
  pitAction,
  selected,
  onSelect,
  wireframe,
  onWireframeChange,
}: CarAssemblyProps) {
  const [immersive, setImmersive] = useState(false)
  const [panel, setPanel] = useState<'inspect' | 'airflow' | null>('inspect')
  const [aero, setAero] = useState<AeroSettings>(() => ({
    ...defaultAero,
    enabled: false,
    paused: window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  }))
  const [wireColor, setWireColor] = useState('#00d4b4')
  const [wireOpacity, setWireOpacity] = useState(0.35)
  const [wireOnly, setWireOnly] = useState(false)

  useEffect(() => {
    const close = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setImmersive(false)
        onSelect(null)
        setIsolate(false)
      }
    }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [onSelect])

  const [explode, setExplode] = useState(0)
  const [xray, setXray] = useState(false)
  const [isolate, setIsolate] = useState(false)
  const [rotate, setRotate] = useState(false)
  const [status, setStatus] = useState('Loading Mercedes W17 digital twin…')
  const [exportStatus, setExportStatus] = useState('')
  const bodyRef = useRef<HTMLDivElement>(null)
  const [bodyHeight, setBodyHeight] = useState(480)
  const host = useRef<HTMLDivElement>(null)
  const scene = useRef<W17Scene>()
  const selection = useRef(onSelect)
  const view = useRef<ViewState>({
    selected,
    wireframe,
    xray,
    isolate: isolate && selected !== null,
    explode,
    rotate,
    aero,
    wireColor,
    wireOpacity,
    wireOnly,
    surfaceWear: 0,
    compoundColor,
  })

  selection.current = onSelect
  view.current = {
    selected,
    wireframe,
    xray,
    isolate: isolate && selected !== null,
    explode,
    rotate,
    aero,
    wireColor,
    wireOpacity,
    wireOnly,
    surfaceWear: 0,
    compoundColor,
  }

  useEffect(() => {
    let active = true
    import('./W17Scene')
      .then(({ W17Scene }) => {
        if (!active || !host.current) return
        try {
          scene.current = new W17Scene(
            host.current,
            view.current,
            (part) => selection.current(part),
            (message) => {
              if (active) setStatus(message)
            },
            () => selection.current(null)
          )
        } catch {
          setStatus('WebGL unavailable. Enable 3D hardware acceleration to inspect the Mercedes W17.')
        }
      })
      .catch(() => {
        if (active) setStatus('3D renderer initialization error. Reload page to retry.')
      })
    return () => {
      active = false
      scene.current?.dispose()
      scene.current = undefined
    }
  }, [])

  useEffect(() => {
    scene.current?.setState(view.current)
  }, [selected, wireframe, xray, isolate, explode, rotate, aero, wireColor, wireOpacity, wireOnly, compoundColor])

  useEffect(() => {
    if (!selected) setIsolate(false)
  }, [selected])

  useEffect(() => {
    const body = bodyRef.current
    if (!body) return
    const resize = () => {
      const top = body.getBoundingClientRect().top + (immersive ? 0 : window.scrollY)
      const transport = immersive
        ? 0
        : (document.querySelector('.transport')?.getBoundingClientRect().height ?? 60)
      setBodyHeight(
        Math.max(380, Math.min(immersive ? 1200 : 780, window.innerHeight - top - transport - 30))
      )
    }
    resize()
    const observer = new ResizeObserver(resize)
    const viewer = body.parentElement
    if (viewer) {
      for (const child of Array.from(viewer.children)) {
        if (child !== body) observer.observe(child)
      }
    }
    window.addEventListener('resize', resize)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', resize)
    }
  }, [immersive, wireframe, panel])

  const patchAero = (patch: Partial<AeroSettings>) =>
    setAero((current) => ({ ...current, ...patch }))

  const toggleAero = () => {
    if (!aero.enabled) {
      setExplode(0)
      setIsolate(false)
      setXray(false)
    }
    patchAero({ enabled: !aero.enabled })
  }

  const exportImage = async (height: 1080 | 2160) => {
    if (!scene.current || status !== 'ready') return
    setExportStatus('')
    try {
      const { url } = await scene.current.exportImage(height)
      const link = document.createElement('a')
      link.href = url
      link.download = `pitwall-w17-${height}p.png`
      link.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch {
      setExportStatus('Could not export the current 3D view.')
    }
  }

  const reset = () => {
    setExplode(0)
    setIsolate(false)
    setXray(false)
    setRotate(false)
    patchAero({ enabled: false })
    onSelect(null)
    onWireframeChange?.(false)
    scene.current?.home()
  }

  const preset = (p: 'top' | 'front' | 'side') => {
    setRotate(false)
    scene.current?.preset(p)
  }

  const getLabel = (id: ComponentId) => {
    if (id === 'power-unit') return 'Engine Cover / PU'
    if (id === 'cockpit') return 'Cockpit & Monocoque'
    return COMPONENTS.find((c) => c[0] === id)?.[1] ?? id
  }

  return (
    <div className={`twin-viewer ${immersive ? 'twin-expanded' : ''}`}>
      <header className="twin-toolbar">
        <div className="twin-title">
          <strong>Mercedes-AMG F1 W17</strong>
          <span style={{ color: compoundColor }}>
            MODEL LAP {lap} · {compound} FITTED{pitAction ? ` · ${pitAction.toUpperCase()}` : ''}
          </span>
        </div>
        <div className="twin-button-group" aria-label="Render style">
          <button aria-pressed={!wireframe} onClick={() => onWireframeChange?.(false)}>
            Studio
          </button>
          <button aria-pressed={wireframe} onClick={() => onWireframeChange?.(true)}>
            Wireframe
          </button>
        </div>
        <button
          aria-pressed={immersive}
          onClick={() => setImmersive((v) => !v)}
          title="Toggle Fullscreen"
        >
          {immersive ? 'Exit Fullscreen' : 'Fullscreen'}
        </button>
      </header>

      <div className="twin-control-dock">
        <div className="twin-button-group" aria-label="Camera views">
          <button
            onClick={() => {
              setRotate(false)
              scene.current?.home()
            }}
          >
            Perspective
          </button>
          {(['top', 'front', 'side'] as const).map((p) => (
            <button key={p} onClick={() => preset(p)}>
              {p[0].toUpperCase() + p.slice(1)}
            </button>
          ))}
          <button
            aria-label="Zoom out"
            title="Zoom out"
            onClick={() => scene.current?.zoom(1.15)}
          >
            −
          </button>
          <button
            aria-label="Zoom in"
            title="Zoom in"
            onClick={() => scene.current?.zoom(0.87)}
          >
            +
          </button>
          <button aria-pressed={rotate} onClick={() => setRotate((v) => !v)}>
            {rotate ? 'Stop Orbit' : 'Auto Orbit'}
          </button>
        </div>

        <div className="twin-button-group">
          <button
            aria-pressed={panel === 'inspect'}
            onClick={() => setPanel((current) => current === 'inspect' ? null : 'inspect')}
          >
            Subsystems
          </button>
          <button
            aria-pressed={panel === 'airflow'}
            onClick={() => setPanel((current) => current === 'airflow' ? null : 'airflow')}
          >
            CFD Flow
          </button>
          <button disabled={!selected} onClick={() => { onSelect(null); setIsolate(false) }}>
            Deselect
          </button>
          <button onClick={reset}>Reset View</button>
        </div>
      </div>

      {wireframe && (
        <div className="twin-wire-controls">
          <span>Wire Color</span>
          {[
            ['#00d4b4', 'Cyan'],
            ['#d9e8ed', 'Silver'],
            ['#ffd700', 'Gold'],
            ['#080b10', 'Onyx'],
          ].map(([color, label]) => (
            <button
              key={color}
              aria-pressed={wireColor === color}
              onClick={() => setWireColor(color)}
            >
              {label}
            </button>
          ))}
          <label>
            Intensity
            <input
              aria-label="Wireframe intensity"
              type="range"
              min="0.1"
              max="1"
              step="0.05"
              value={wireOpacity}
              onChange={(e) => setWireOpacity(Number(e.target.value))}
            />
          </label>
          <button aria-pressed={wireOnly} onClick={() => setWireOnly((v) => !v)}>
            Dark Surface
          </button>
        </div>
      )}

      <div
        ref={bodyRef}
        style={immersive ? undefined : { minHeight: bodyHeight }}
        className={`twin-body ${panel ? 'has-tools' : ''}`}
      >
        <div className="twin-stage" style={immersive ? undefined : { height: bodyHeight }}>
          <div
            ref={host}
            className="twin-canvas"
            data-model-status={status === 'ready' ? 'ready' : 'loading'}
          />
          {status !== 'ready' && (
            <div className="twin-loading" role="status">
              {status}
            </div>
          )}
        </div>

        {panel && (
          <aside className="twin-tool-panel" aria-label={panel === 'inspect' ? 'Component inspector' : 'Airflow controls'}>
            <nav className="twin-panel-tabs" aria-label="3D tools">
              <button aria-pressed={panel === 'inspect'} onClick={() => setPanel('inspect')}>
                Subsystems
              </button>
              <button aria-pressed={panel === 'airflow'} onClick={() => setPanel('airflow')}>
                CFD Airflow
              </button>
            </nav>
            <header>
              <strong>{panel === 'inspect' ? 'Subsystem Inspector' : 'Aerodynamic Streamlines'}</strong>
              <button onClick={() => setPanel(null)} aria-label="Close tools">
                ✕
              </button>
            </header>

            {panel === 'inspect' ? (
              <>
                <p>
                  {selected
                    ? `Active: ${getLabel(selected)}`
                    : 'Assembled Car · Select component below'}
                </p>

                {SUBSYSTEM_GROUPS.map((group) => (
                  <div key={group.name}>
                    <div className="twin-subsystem-head">{group.name}</div>
                    <div className="twin-part-grid">
                      {group.items.map((id) => (
                        <button
                          key={id}
                          aria-pressed={selected === id}
                          onClick={() => onSelect(selected === id ? null : id)}
                        >
                          {getLabel(id)}
                        </button>
                      ))}
                    </div>
                  </div>
                ))}

                <div className="twin-button-group" style={{ marginTop: '8px' }}>
                  <button
                    disabled={!selected || aero.enabled}
                    aria-pressed={isolate && !!selected}
                    onClick={() => setIsolate((v) => !v)}
                  >
                    Isolate
                  </button>
                  <button
                    disabled={aero.enabled}
                    aria-pressed={xray}
                    onClick={() => setXray((v) => !v)}
                  >
                    X-Ray
                  </button>
                  <button
                    disabled={!selected}
                    onClick={() => { onSelect(null); setIsolate(false) }}
                  >
                    Clear
                  </button>
                </div>

                <label>
                  Explode Assembly <output>{Math.round(explode * 100)}%</output>
                  <input
                    aria-label="Explode assembly"
                    disabled={aero.enabled}
                    type="range"
                    min="0"
                    max="1"
                    step="0.01"
                    value={explode}
                    onChange={(e) => setExplode(Number(e.target.value))}
                  />
                </label>
                <div className="twin-preset-strip">
                  <button disabled={aero.enabled} onClick={() => setExplode(0)}>0% (Locked)</button>
                  <button disabled={aero.enabled} onClick={() => setExplode(0.25)}>25%</button>
                  <button disabled={aero.enabled} onClick={() => setExplode(0.5)}>50%</button>
                  <button disabled={aero.enabled} onClick={() => setExplode(1)}>100%</button>
                </div>
              </>
            ) : (
              <>
                <p>Illustrative wind tunnel flow around the reference geometry.</p>
                <button aria-pressed={aero.enabled} onClick={toggleAero}>
                  {aero.enabled ? '■ Stop Airflow' : '▶ Start Airflow Simulation'}
                </button>
                <label>
                  Tunnel Velocity <output>{aero.speed} km/h</output>
                  <input aria-label="Airflow speed" type="range" min={40} max={360} step={10}
                    value={aero.speed} onChange={(event) => patchAero({ speed: Number(event.target.value) })} />
                </label>
                <label>
                  Yaw Angle <output>{aero.yaw}°</output>
                  <input aria-label="Wind yaw" type="range" min={-15} max={15}
                    value={aero.yaw} onChange={(event) => patchAero({ yaw: Number(event.target.value) })} />
                </label>
                <label>
                  Particle Density <output>{aero.density}</output>
                  <input aria-label="Particle density" type="range" min={24} max={72} step={12}
                    value={aero.density} onChange={(event) => patchAero({ density: Number(event.target.value) })} />
                </label>
                <div className="twin-part-grid">
                  {([
                    ['combined', 'Combined'],
                    ['streamlines', 'Streamlines'],
                    ['wake', 'Wake Turbulence'],
                  ] as const).map(([mode, label]) => (
                    <button key={mode} aria-pressed={aero.mode === mode} onClick={() => patchAero({ mode })}>
                      {label}
                    </button>
                  ))}
                </div>
                <button disabled={!aero.enabled} onClick={() => patchAero({ paused: !aero.paused })}>
                  {aero.paused ? 'Resume Flow' : 'Pause Flow'}
                </button>
              </>
            )}
          </aside>
        )}
      </div>

      <div className="twin-credit">
        <a
          href="https://sketchfab.com/3d-models/2026-mercedes-w17-b806f1e70aa343219e7158169549b97b"
          target="_blank"
          rel="noreferrer"
        >
          Mercedes W17 Model by Dave Love (Sketchfab)
        </a>{' '}
        · CC BY 4.0 · Strategy Workstation Digital Twin Interface
        <div className="twin-button-group" aria-label="Export 3D view">
          <button disabled={status !== 'ready'} onClick={() => void exportImage(1080)}>1080p PNG</button>
          <button disabled={status !== 'ready'} onClick={() => void exportImage(2160)}>4K PNG</button>
        </div>
        {exportStatus && <span role="status">{exportStatus}</span>}
      </div>
    </div>
  )
}
