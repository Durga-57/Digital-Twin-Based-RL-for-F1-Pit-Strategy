import Plot from 'react-plotly.js'

interface DegradationChartProps {
  laps: number[]
  lapTimes: number[]
  compound: string
}

export default function DegradationChart({ laps, lapTimes, compound }: DegradationChartProps) {
  const compoundColors: Record<string, string> = {
    SOFT: '#FF3B30',
    MEDIUM: '#FFCC00',
    HARD: '#FFFFFF'
  }

  return (
    <Plot
      data={[
        {
          x: laps,
          y: lapTimes,
          type: 'scatter',
          mode: 'lines+markers',
          line: { color: compoundColors[compound] || '#888888', width: 2 },
          marker: { color: compoundColors[compound] || '#888888', size: 4 },
          name: `${compound} Lap Times`
        }
      ]}
      layout={{
        title: {
          text: 'Tyre Degradation',
          font: { color: '#F1F1F1', size: 16 }
        },
        xaxis: {
          title: 'Lap Number',
          gridcolor: '#38383F',
          tickfont: { color: '#F1F1F1' },
          titlefont: { color: '#F1F1F1' }
        },
        yaxis: {
          title: 'Lap Time (s)',
          gridcolor: '#38383F',
          tickfont: { color: '#F1F1F1' },
          titlefont: { color: '#F1F1F1' }
        },
        paper_bgcolor: '#15151E',
        plot_bgcolor: '#15151E',
        margin: { t: 40, r: 20, b: 40, l: 50 },
        height: 200,
        legend: {
          font: { color: '#F1F1F1' }
        }
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%' }}
    />
  )
}
