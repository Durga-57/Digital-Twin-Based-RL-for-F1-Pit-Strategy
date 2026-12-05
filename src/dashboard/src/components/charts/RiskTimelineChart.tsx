import Plot from 'react-plotly.js'

interface RiskWindow {
  lap_start: number
  lap_end: number
  level: string
  label: string
}

interface RiskTimelineChartProps {
  riskWindows: RiskWindow[]
  totalLaps: number
}

export default function RiskTimelineChart({ riskWindows, totalLaps }: RiskTimelineChartProps) {
  const levelColors: Record<string, string> = {
    HIGH: '#FF3B30',
    MODERATE: '#FFCC00',
    LOW: '#34C759'
  }

  const shapes = riskWindows.map((window) => ({
    type: 'rect' as const,
    x0: window.lap_start,
    x1: window.lap_end,
    y0: 0,
    y1: 1,
    fillcolor: levelColors[window.level] || '#888888',
    opacity: 0.4,
    line: { width: 0 }
  }))

  const annotations = riskWindows.map((window) => ({
    x: (window.lap_start + window.lap_end) / 2,
    y: 0.5,
    text: window.label,
    showarrow: false,
    font: { color: '#000000', size: 10, family: 'Arial, sans-serif' }
  }))

  return (
    <Plot
      data={[
        {
          x: [0, totalLaps],
          y: [0, 1],
          type: 'scatter',
          mode: 'lines',
          line: { color: 'transparent' },
          showlegend: false
        }
      ]}
      layout={{
        title: {
          text: 'Risk Timeline',
          font: { color: '#F1F1F1', size: 16 }
        },
        xaxis: {
          title: 'Lap Number',
          range: [0, totalLaps],
          gridcolor: '#38383F',
          tickfont: { color: '#F1F1F1' },
          titlefont: { color: '#F1F1F1' }
        },
        yaxis: {
          visible: false,
          range: [0, 1]
        },
        shapes,
        annotations,
        paper_bgcolor: '#15151E',
        plot_bgcolor: '#15151E',
        margin: { t: 40, r: 20, b: 40, l: 40 },
        height: 120
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%' }}
    />
  )
}
