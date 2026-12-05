import Plot from 'react-plotly.js'

interface SHAPChartProps {
  features: string[]
  shapValues: number[]
}

export default function SHAPChart({ features, shapValues }: SHAPChartProps) {
  const colors = shapValues.map((v) => v > 0 ? '#FF3B30' : '#34C759')

  return (
    <Plot
      data={[
        {
          x: shapValues,
          y: features,
          type: 'bar',
          orientation: 'h',
          marker: { color: colors },
          text: shapValues.map((v) => v.toFixed(3)),
          textposition: 'auto',
          textfont: { color: '#F1F1F1' }
        }
      ]}
      layout={{
        title: {
          text: 'SHAP Feature Importance',
          font: { color: '#F1F1F1', size: 16 }
        },
        xaxis: {
          title: 'SHAP Value',
          gridcolor: '#38383F',
          tickfont: { color: '#F1F1F1' },
          titlefont: { color: '#F1F1F1' },
          zerolinecolor: '#F1F1F1'
        },
        yaxis: {
          gridcolor: '#38383F',
          tickfont: { color: '#F1F1F1' },
          titlefont: { color: '#F1F1F1' }
        },
        paper_bgcolor: '#15151E',
        plot_bgcolor: '#15151E',
        margin: { t: 40, r: 40, b: 40, l: 120 },
        height: 250
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%' }}
    />
  )
}
