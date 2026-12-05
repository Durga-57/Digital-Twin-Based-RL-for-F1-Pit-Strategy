import Plot from 'react-plotly.js'

interface StintChartProps {
  stints: Array<{
    start_lap: number
    end_lap: number
    compound: string
  }>
  totalLaps: number
}

export default function StintChart({ stints, totalLaps }: StintChartProps) {
  const compoundColors: Record<string, string> = {
    SOFT: '#FF3B30',
    MEDIUM: '#FFCC00',
    HARD: '#FFFFFF'
  }

  const shapes = stints.map((stint) => ({
    type: 'rect' as const,
    x0: stint.start_lap - 0.5,
    x1: stint.end_lap + 0.5,
    y0: 0,
    y1: 1,
    fillcolor: compoundColors[stint.compound] || '#888888',
    opacity: 0.3,
    line: { width: 0 }
  }))

  const annotations = stints.map((stint) => ({
    x: (stint.start_lap + stint.end_lap) / 2,
    y: 0.5,
    text: stint.compound,
    showarrow: false,
    font: { color: '#000000', size: 12, family: 'Arial, sans-serif' }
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
          text: 'Stint Strategy',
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
        height: 150
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%' }}
    />
  )
}
