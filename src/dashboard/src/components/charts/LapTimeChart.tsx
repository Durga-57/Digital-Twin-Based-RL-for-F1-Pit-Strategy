import Plot from 'react-plotly.js'

interface LapTimeChartProps {
  laps: number[]
  actualTimes: number[]
  predictedTimes: number[]
}

export default function LapTimeChart({ laps, actualTimes, predictedTimes }: LapTimeChartProps) {
  return (
    <Plot
      data={[
        {
          x: laps,
          y: actualTimes,
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Actual',
          line: { color: '#34C759', width: 2 },
          marker: { color: '#34C759', size: 4 }
        },
        {
          x: laps,
          y: predictedTimes,
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Predicted',
          line: { color: '#FF3B30', width: 2, dash: 'dash' },
          marker: { color: '#FF3B30', size: 4 }
        }
      ]}
      layout={{
        title: {
          text: 'Lap Time Comparison',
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
