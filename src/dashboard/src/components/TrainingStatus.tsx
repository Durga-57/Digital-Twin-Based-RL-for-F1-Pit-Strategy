import { useEffect, useState } from 'react'

interface Status {
  state: string; ready: boolean; stage: string; runId?: string; origin?: string
  elapsedSeconds?: number; episode?: number; episodes?: number; gradientUpdates?: number
}
const labels: Record<string,string> = {
  queued: 'Queued', training: 'Training in progress', evaluating: 'Evaluating',
  completed: 'Completed', failed: 'Failed', not_trained: 'Not trained',
}

export default function TrainingStatus() {
  const [status,setStatus] = useState<Status|null>(null)
  const [error,setError] = useState('')
  const [submitting,setSubmitting] = useState(false)
  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      try {
        const response = await fetch('/api/training/status',{cache:'no-store'})
        if (!response.ok) throw new Error('Training backend unavailable')
        const data: Status = await response.json()
        if (!data.state) throw new Error('Training backend unavailable')
        if (active) { setStatus(data); setError('') }
      } catch {
        if (active) { setStatus(null); setError('Training backend offline. No model readiness verified.') }
      }
      if (active) timer = setTimeout(poll,2000)
    }
    void poll()
    return () => { active=false; clearTimeout(timer) }
  },[])
  async function start() {
    setSubmitting(true)
    try {
      const response = await fetch('/api/training/start',{
        method:'POST',headers:{'Content-Type':'application/json'},body:'{}',
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.error ?? 'Training request failed')
      setStatus(data); setError('')
    } catch (e) { setError(e instanceof Error ? e.message : 'Training request failed') }
    finally { setSubmitting(false) }
  }
  const busy = submitting || ['queued','training','evaluating'].includes(status?.state ?? '')
  return <section aria-label="Verified model training" style={{padding:'12px 20px',background:'#101d24',color:'#d6e5e9',fontSize:13,borderBottom:'1px solid #34454c'}}>
    <strong>MODEL TRAINING · {error ? 'Unavailable' : labels[status?.state ?? ''] ?? 'Checking backend'}</strong>
    {status?.ready && !error && <span> · Ready for experimental simulation · {status.origin}</span>}
    <p role="status">{error || status?.stage} {status?.elapsedSeconds !== undefined && ` · ${status.elapsedSeconds.toFixed(1)} s recorded elapsed`}
      {status?.state==='training' && status.episode !== undefined && ` · ${status.episode}/${status.episodes} episodes in current arm · ${status.gradientUpdates} gradient updates`}</p>
    <p>All nine research races: 2022 calibration → 2023 validation → 2024 pace test. New training uses 600 episodes × 3 seeds × 2 arms. Saved displays remain separate from this run.</p>
    <button disabled={!status || busy} onClick={() => void start()} style={{border:'1px solid #79cabc',padding:'6px 12px',opacity:(!status||busy) ? .5 : 1}}>Train and verify new research model</button>
    {status?.runId && <span> · {status.runId}</span>}
    <details><summary>Training service and scope</summary><code>python -m src.research.training_server</code><p>Run from the project directory. Completed means fitting, evaluation and reload checks passed; it does not mean the policy beats its baselines. Car-system animations are illustrative formulas, not this trained model.</p></details>
  </section>
}
