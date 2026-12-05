import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Activity, ArrowDownRight, ArrowRight, ChevronLeft, ChevronRight, CircleHelp, Database, Download, Flag, FlaskConical, Layers3, Network, Pause, Play, Radio, RotateCcw, ScanLine, ShieldCheck, SkipForward, X } from 'lucide-react'
import { CarEngineering } from './CarEngineering'
import HistoricalOperations from './HistoricalOperations'
import { viewFromSearch, urlForView } from './navigation'
import { clock, modelLapAt, progressAt, raceReplaySpeeds, validateProduct, type Product } from '../src/historical/replay'
import { Circuit, Car, Plot } from './Visuals'
import { ACTIONS, COLORS, METHOD, driverColor, fmt, lapTime, tyreColor, type Context, type Explanations, type Explanation, type Report, type Run, type Lap } from './types'


const TABS=['Race workstation','Decision lab','Experiments','Twin validation','Car engineering']
const ICONS=[Radio,Network,FlaskConical,Layers3,ScanLine]
const firstPitLap=(run?:Run)=>run?.laps.find(row=>row.action>0)?.lap??1
function Panel({title,tag,children,className='',tools}:{title:string;tag?:string;children:ReactNode;className?:string;tools?:ReactNode}){return <section className={`panel ${className}`}><header className="panel-head"><h2>{title}</h2><span>{tag}</span>{tools}</header>{children}</section>}
function Metric({label,value,unit,tone}:{label:string;value:ReactNode;unit?:string;tone?:string}){return <div className="metric"><span>{label}</span><strong className={tone}>{value}<small>{unit}</small></strong></div>}
function Note({children}:{children:ReactNode}){return <p className="note">{children}</p>}
interface TimingSummary { position:number; seconds:number; seed_sd?:number }
interface WorkstationBundle {
  schemaVersion:number; report:Report; context:Context; explanations:Explanations; historical:Product;
  timingStudy:{scenarioCount:number;trainingSeeds:number[];circuits:{circuit:string;summary:{original:TimingSummary;corrected:TimingSummary;planner:TimingSummary}}[]}
}
function checkReplay(bundle:WorkstationBundle, historical:Product){
 validateProduct(historical)
 const provenance=historical.provenance
 const run=bundle.report.decisions.find(row=>row.circuit===historical.race.circuit)
 if(!run||bundle.report.runId!==provenance.runId||bundle.explanations.checkpointSha256!==provenance.checkpointSha256||
    run.seed!==provenance.scenarioSeed||run.trainingSeed!==provenance.trainingSeed||run.laps.length!==historical.predicted.length||
    run.laps.some((row,i)=>row.action!==historical.predicted[i].action||row.totalTime!==historical.predicted[i].totalTime||
      row.qValues.some((value,a)=>value!==historical.predicted[i].qValues[a]))) throw new Error('Replay and explanation artifacts refer to different runs.')
}


function ActionValues({row,decision}:{row:Pick<Lap,'action'|'qValues'>;decision?:Pick<Explanation,'legalActions'>}){
 const lo=Math.min(...row.qValues),hi=Math.max(...row.qValues)
 return <div className="action-values">{ACTIONS.map((name,i)=><div key={name} className={`${row.action===i?'is-action':''} ${decision&&!decision.legalActions[i]?'unavailable':''}`}><div><span><i style={{background:COLORS[i]}}/>{name}</span><strong>{fmt(row.qValues[i],4)}</strong></div><div className="q-track"><i style={{width:`${12+(row.qValues[i]-lo)/Math.max(.00001,hi-lo)*88}%`,background:COLORS[i]}}/></div><small>{decision&&!decision.legalActions[i]?'MASKED':row.action===i?'EXECUTED ACTION':'AVAILABLE'}</small></div>)}</div>
}

function Branches({decision}:{decision?:Pick<Explanation,'alternatives'|'action'>}){
 if(!decision)return <Note>Counterfactual artifact unavailable for this decision.</Note>
 const chosen=decision.alternatives.find(a=>a.action===decision.action)
 return <><table className="data-table branch-table"><thead><tr><th>ACTION</th><th>FINISH</th><th>Δ RACE TIME</th><th>LEGAL</th></tr></thead><tbody>{decision.alternatives.map(a=><tr key={a.action} className={a.action===decision.action?'selected-row':''}><td><i className="action-dot" style={{background:COLORS[a.action]}}/>{a.actionName}{a.action===decision.action&&<span className="tiny"> POLICY</span>}</td><td>P{a.position}</td><td className={chosen&&a.totalTime<chosen.totalTime?'mint':''}>{a.action===decision.action?'REFERENCE':`${a.totalTime-(chosen?.totalTime??0)>0?'+':''}${fmt(a.totalTime-(chosen?.totalTime??0))} s`}</td><td>{a.legal?'YES':'NO'}</td></tr>)}</tbody></table><Note>Same state and random scenario; each branch then follows the agent. Δ relative to the executed action. Unavailable actions are omitted.</Note></>
}

function Attribution({decision,onInspect,available,lap}:{decision?:Pick<Explanation,'timeSHAP'>;onInspect?:()=>void;available?:boolean;lap:number}){
 const [mode,setMode]=useState<'features'|'history'>('features')
 const shap=decision?.timeSHAP
 const values=(mode==='features'?shap?.featureContributions:shap?.eventContributions)?.slice().sort((a,b)=>Math.abs(b['Shapley Value'])-Math.abs(a['Shapley Value'])).slice(0,8)??[]
 const max=Math.max(.000001,...values.map(v=>Math.abs(v['Shapley Value'])))
 return <><div className="segmented"><button className={mode==='features'?'active':''} onClick={()=>setMode('features')}>FEATURES</button><button className={mode==='history'?'active':''} onClick={()=>setMode('history')}>RECURRENT HISTORY</button></div>{shap?<><div className="attribution-bars">{values.map((v,i)=><div key={i}><span title={v.Feature}>{v.Feature}</span><div><i style={{width:`${Math.abs(v['Shapley Value'])/max*48}%`,left:v['Shapley Value']>=0?'50%':undefined,right:v['Shapley Value']<0?'50%':undefined,background:v['Shapley Value']>=0?COLORS[0]:'#ae96df'}}/></div><b>{fmt(v['Shapley Value'],4)}</b></div>)}</div><Note>Signed contribution to Q({ACTIONS[shap.action]}) − Q({ACTIONS[shap.comparison]}), not probability. Reconstruction error {fmt(mode==='features'?shap.featureAdditivityError:shap.eventAdditivityError,7)}.</Note></>:<div className="empty-analysis"><Network size={28}/><strong>No attribution computed for lap {lap}</strong><p>TimeSHAP artifacts are available at selected decision boundaries.</p><button className="outline-button" disabled={!available} onClick={onInspect}>INSPECT EXPLAINED LAP <ArrowRight size={13}/></button></div>}</>
}

function Timeline({run,lap,onSelect}:{run:Run;lap:number;onSelect:(n:number)=>void}){
 return <><div className="stint-label"><span><i className="legend-square" style={{background:'#e8d071'}}/> AGENT TYRE SEQUENCE</span><span>{run.laps.filter(l=>l.action>0).length} STOP / SAVED ROLLOUT</span></div><div className="stint-strip">{run.laps.map(l=><button key={l.lap} className={l.lap===lap?'current':''} style={{background:tyreColor(l.compound)}} onClick={()=>onSelect(l.lap)} title={`Lap ${l.lap}: ${l.actionName}, ${l.compound}`} aria-label={`Inspect strategy lap ${l.lap}`}>{l.action>0?'↓':''}</button>)}</div><div className="stint-ticks"><span>L01</span>{run.laps.filter(l=>l.action>0).map(l=><button key={l.lap} onClick={()=>onSelect(l.lap)}>PIT L{l.lap} · {l.compound}</button>)}<span>L{run.laps.length}</span></div></>
}

interface PitReviewEvidence {
 runId:string; checkpointSha256:string; trainingSeed:number; episodes:number; scenarioSeed:number;
 position:number; totalTime:number; stops:{lap:number; actionName:string}[];
 decision:Pick<Explanation,'lap'|'action'|'legalActions'|'alternatives'|'timeSHAP'> & {
  position:number; tyreAge:number; compound:string; qValues:number[];
 };
}

function PitReview({bundle,onClose}:{bundle:WorkstationBundle;onClose:()=>void}){
 const [review,setReview]=useState<PitReviewEvidence>()
 const [error,setError]=useState(''),[running,setRunning]=useState(false),[fresh,setFresh]=useState(false)
 const verified=useRef<HTMLElement>(null)
 useEffect(()=>{verified.current?.scrollIntoView({block:'start'})},[])
 async function load(signal?:AbortSignal){
  const live=!signal
  if(live){setRunning(true);setError('')}
  try{
   const response=await fetch(live?'/api/training/workstation/pit-review':'/data/pit-review.json',
    live?{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}:{signal})
   if(!response.ok)throw new Error(`Request returned ${response.status}`)
   const data:PitReviewEvidence=await response.json()
   if(data.runId!==bundle.report.runId||data.scenarioSeed!==bundle.historical.provenance.scenarioSeed||
      !bundle.report.training.some(t=>t.shaping&&t.seed===data.trainingSeed&&t.sha256===data.checkpointSha256))
    throw new Error('Review checkpoint or scenario does not match the audit')
   if(!signal?.aborted){setReview(data);setFresh(live)}
  }catch(e){if(!signal?.aborted)setError(live?`Live inference unavailable. Start the local training server to run again. ${String(e)}`:String(e))}
  finally{if(live)setRunning(false)}
 }
 useEffect(()=>{const controller=new AbortController();void load(controller.signal);return ()=>controller.abort()},[bundle])
 const d=review?.decision
 const h=bundle.historical
 const original=h.predicted[h.predicted.length-1]
 return <section className="panel branches-panel" ref={verified} aria-label="Silverstone mid-race pit demo">
  <header className="panel-head"><h2>Silverstone mid-race pit demo</h2><span>SELECTED AUDIT EXAMPLE</span><button className="outline-button" onClick={onClose}>CLOSE</button></header>
  <div className="workflow-bar"><p role="status">{running?'Running checkpoint inference and alternative branches…':fresh?'Fresh run matched the saved evidence':review?'Showing the saved verified run':'Loading saved run…'}</p>
   <button className="outline-button" disabled={running||!review} onClick={()=>void load()}>{running?'RUNNING…':'RUN SEED-22 POLICY'}</button></div>
  {error&&<p className="note" role="alert">{error}</p>}
  {review&&d&&<>
   <div className="decision-record"><h3>Before lap {d.lap}: {ACTIONS[d.action]}</h3>
    <p>P{d.position} on {d.tyreAge}-lap-old {d.compound.toLowerCase()} tyres. Staying out is legal. The checkpoint ranks {ACTIONS[d.action].toLowerCase()} highest.</p>
    <ActionValues row={d} decision={d}/>
   </div>
   <Panel title="Same-lap alternatives" tag="SAME STATE / SAME RANDOM SCENARIO"><Branches decision={d}/></Panel>
   <details><summary>How the inputs contributed to the pit call</summary><Attribution decision={d} lap={d.lap}/></details>
   <Panel title="Race outcome comparison" tag="SCENARIO 20230709"><div className="branch-cards">
    <div><span>SEED 22 / TWIN</span><strong>P{review.position}</strong><small>{fmt(review.totalTime)} s</small></div>
    <div><span>SEED 11 / SAME TWIN</span><strong>P{original.position}</strong><small>{fmt(original.totalTime)} s</small></div>
    <div><span>RECORDED SCHEDULE / SAME TWIN</span><strong>P{h.historicalStrategyInTwin.position}</strong><small>{fmt(h.historicalStrategyInTwin.totalTime)} s</small></div>
    {h.calibrationPlanInTwin&&<div><span>PLANNER / SAME TWIN</span><strong>P{h.calibrationPlanInTwin.position}</strong><small>{fmt(h.calibrationPlanInTwin.totalTime)} s</small></div>}
   </div><p>Seed 22 stops: {review.stops.map(s=>`before lap ${s.lap} (${s.actionName.toLowerCase()})`).join(' and ')}.</p>
   <Note>Hamilton finished P{h.race.actualPosition} in the recorded race. The twin uses a simulated field and green-flag pit conditions.</Note></Panel>
   <Note>{review.runId} · training seed {review.trainingSeed} · {review.episodes} training episodes. This checkpoint was selected to illustrate a voluntary pit call. Compare general performance in Experiments. TimeSHAP is saved evidence for this exact decision.</Note>
  </>}
 </section>
}

export default function Workstation(){
 const [bundle,setBundle]=useState<WorkstationBundle>(),[error,setError]=useState('')
 const [executing,setExecuting]=useState(false),[executionError,setExecutionError]=useState(''),[executed,setExecuted]=useState('')
 const [revision,setRevision]=useState(0)
 const [showPitReview,setShowPitReview]=useState(false)
 const report=bundle?.report,context=bundle?.context,explain=bundle?.explanations
 const [tab,setTab]=useState(()=>viewFromSearch(window.location.search)),[circuit,setCircuit]=useState('Bahrain'),[driver,setDriver]=useState('HAM'),[playing,setPlaying]=useState(false),[speed,setSpeed]=useState(1),[trace,setTrace]=useState<'pace'|'position'|'gaps'>('pace')
 const [raceTime,setRaceTime]=useState(0),[raceSpeed,setRaceSpeed]=useState(32)
 const race=bundle && circuit===bundle.historical.race.circuit ? bundle.historical : undefined
 const historicalReplay=tab===0&&!!race
 const run=report?.decisions.find(r=>r.circuit===circuit),total=run?.laps.length??52
 const samples=useMemo(()=>run?.laps.map(row=>({lap:row.lap,time:row.totalTime}))??[],[run])
 const progress=race?0:progressAt(samples,raceTime)
 const lap=race ? modelLapAt(race.predicted,raceTime) : Math.min(total,Math.floor(progress)+1)
 const playbackSpeed=race?raceSpeed:speed
 const raceEnd=race ? Math.max(
  race.predicted[race.predicted.length-1].elapsed,
  race.actual[race.actual.length-1].drivers.find(row=>row.driver===race.race.driver)!.elapsed,
 ) : samples[samples.length-1]?.time??0
 const togglePlayback=()=>{
  if(raceTime>=raceEnd)setRaceTime(0)
  setPlaying(value=>!value)
 }
 const dialog=useRef<HTMLDialogElement>(null)
 const navigate=(index:number)=>{
  if(index===viewFromSearch(window.location.search))return
  window.history.pushState(null,'',urlForView(window.location.href,index))
  if(!race||!([0,4].includes(tab)&&[0,4].includes(index)))setPlaying(false)
  setTab(index)
 }
 useEffect(()=>{
  const restore=()=>{setTab(viewFromSearch(window.location.search));setPlaying(false)}
  window.addEventListener('popstate',restore)
  return()=>window.removeEventListener('popstate',restore)
 },[])
 useEffect(()=>{window.scrollTo({top:0,behavior:'instant'})},[tab])
 useEffect(()=>{
  const abort=new AbortController()
  async function load(){
   try{
    const response=await fetch('/data/workstation.json',{signal:abort.signal})
    if(!response.ok)throw new Error('Generate the verified workstation bundle with python -m src.research.workstation.')
    const data:WorkstationBundle=await response.json()
    if(data.schemaVersion!==1||data.report.runId!==data.context.runId||data.report.runId!==data.explanations.runId||
       !data.report.training.some(t=>t.sha256===data.explanations.checkpointSha256&&t.seed===data.explanations.trainingSeed)) throw new Error('Workstation provenance check failed.')
    checkReplay(data,data.historical)
    if(!abort.signal.aborted){
     const bahrain=data.report.decisions.find(row=>row.circuit==='Bahrain')
     setRaceTime(bahrain?.laps[firstPitLap(bahrain)-2]?.totalTime??0)
     setBundle(data)
    }
   }catch(error){if(!abort.signal.aborted)setError(String(error))}
  }
  void load()
  return ()=>abort.abort()
 },[])
 async function executeRace(){
  if(!bundle||executing)return
  setExecuting(true);setExecutionError('');setPlaying(false)
  try{
   const bahrain=circuit==='Bahrain'
   const response=await fetch(`/api/training/workstation/${bahrain?'bahrain-replay':'replay'}`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'})
   const result=await response.json()
   if(!response.ok)throw new Error(result.error??`Backend returned ${response.status}`)
   if(bahrain){
    const saved=bundle.report.decisions.find(row=>row.circuit==='Bahrain')
    if(result.circuit!=='Bahrain'||result.runId!==bundle.report.runId||result.trainingSeed!==saved?.trainingSeed||result.scenarioSeed!==saved?.seed)
     throw new Error('Bahrain inference does not match the workstation evidence')
    setExecuted('Bahrain')
    return
   }
   const historical:Product=result
   checkReplay(bundle,historical)
   setBundle({...bundle,historical});setExecuted(historical.race.circuit);setRevision(value=>value+1)
   setCircuit(historical.race.circuit);setDriver(historical.race.driver);setRaceTime(0);navigate(0)
  }catch(error){setExecutionError(`Execution failed. Check the local training server and retry. ${String(error)}`)}
  finally{setExecuting(false)}
 }
 const seekRace=(time:number)=>{setRaceTime(Math.min(raceEnd,Math.max(0,time)));setPlaying(false)}
 const selectLap=(value:number)=>{
  const target=Math.min(total,Math.max(1,value))
  seekRace((race?race.predicted[target-2]?.elapsed:samples[target-2]?.time)??0)
 }
 useEffect(()=>{
  if(!playing||!raceEnd)return
  let frame=0,previous=performance.now()
  const tick=(now:number)=>{
   if(now-previous<30){frame=requestAnimationFrame(tick);return}
   const dt=Math.min(.25,(now-previous)/1000)
   previous=now
   setRaceTime(time=>Math.min(raceEnd,time+dt*playbackSpeed))
   frame=requestAnimationFrame(tick)
  }
  frame=requestAnimationFrame(tick)
  return()=>cancelAnimationFrame(frame)
 },[playing,raceEnd,playbackSpeed])
 useEffect(()=>{if(raceEnd&&raceTime>=raceEnd)setPlaying(false)},[raceTime,raceEnd])
 useEffect(()=>{function key(e:KeyboardEvent){
  if(historicalReplay)return
  const target=e.target as HTMLElement
  if(e.defaultPrevented||e.altKey||e.ctrlKey||e.metaKey||target.closest('input,select,textarea,button,a,[contenteditable="true"],[role="dialog"]')||dialog.current?.open)return
  if(e.code==='Space'){
   e.preventDefault()
   if(e.repeat)return
   togglePlayback()
  }
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
   e.preventDefault();setPlaying(false)
   selectLap(lap+(e.key==='ArrowRight'?1:-1))
  }
 }window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key)},[total,lap,historicalReplay,race,raceTime,raceEnd])
 if(!bundle||!report||!run||!context)return <main className="loading"><Flag size={32}/><h1>PITWALL</h1><p>{error||'Establishing research workspace…'}</p>{error&&<button onClick={()=>window.location.reload()}>RETRY CONNECTION</button>}</main>
 const row=race?.predicted[lap-1]??run.laps[lap-1],decision=explain?.decisions.find(d=>d.circuit===circuit&&d.lap===lap&&explain.trainingSeed===run.trainingSeed)
 const historical=context.circuits[circuit],frame=historical.frames.find(f=>f.lap===lap),drivers=frame?.drivers??[],selected=drivers.find(d=>d.driver===driver)
 const compound=['SOFT','MEDIUM','HARD'][row.state.slice(2,5).findIndex(n=>n===1)]??'UNKNOWN',age=Math.round(row.state[1]*total)
 const benchmark=report.benchmark.filter(b=>b.circuit===circuit),validation=report.calibration.validation.find(v=>v.raceId===`2023-${circuit}`)!
 const model=report.calibration.models[circuit],position=Math.round(row.state[11]*19+1)
 const explained=explain?.decisions.filter(d=>d.circuit===circuit&&d.timeSHAP)??[]
 const explanationMessage=decision?.narrative??'No explanation is available for this lap.'
 const inspectExplained=()=>{const target=explained.find(d=>d.lap>lap)??explained[0];if(target)selectLap(target.lap)}
 const changeCircuit=(c:string)=>{const next=report.decisions.find(r=>r.circuit===c);setCircuit(c);setRaceTime(c==='Bahrain'?(next?.laps[firstPitLap(next)-2]?.totalTime??0):0);setDriver('HAM');setPlaying(false)}
 const openBahrainDemo=()=>{
  changeCircuit('Bahrain');setShowPitReview(false);setExecutionError('');navigate(0)
 }
 const nextPit=()=>{const next=run.laps.find(l=>l.lap>lap&&l.action>0)??run.laps.find(l=>l.action>0);if(next)selectLap(next.lap)}
 const exportDecision=()=>{if(historicalReplay){window.dispatchEvent(new Event('pitwall:export-race'));return}const blob=new Blob([JSON.stringify({runId:report.runId,circuit,lap,trainingSeed:run.trainingSeed,checkpointSha256:explain?.checkpointSha256,state:row,explanation:decision??null},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`pitwall-${circuit.toLowerCase()}-lap-${lap}.json`;a.click();window.setTimeout(()=>URL.revokeObjectURL(url),1000)}
 const traceSeries=trace==='pace'?[{name:'SIMULATED LAP TIME',color:COLORS[0],values:run.laps.map(l=>l.lapTime)}]:trace==='position'?[{name:'AGENT POSITION',color:COLORS[0],values:run.laps.map(l=>l.position)}]:[{name:'GAP AHEAD',color:COLORS[0],values:run.laps.map(l=>l.state[12]*60)},{name:'GAP BEHIND',color:'#ae96df',values:run.laps.map(l=>l.state[13]*60)}]
 return <div className={`workstation monitor-layout ${tab===0 ? 'operations-active' : ''} ${tab===4 ? 'car-active' : ''}`}>
  <header className="global-header"><a className="brand" href="/" aria-label="Pitwall workstation"><span className="brand-symbol"><i/><i/><i/></span><b>PITWALL</b><span>RACE STRATEGY SYSTEMS</span></a><div className="header-status"><i/> {historicalReplay?'HISTORICAL RACE WORKSTATION':'VERIFIED RESEARCH WORKSPACE'} <span> / </span> D3RQN–PER</div><button className="icon-button" title="Run provenance and limitations" aria-label="Run provenance and limitations" onClick={()=>historicalReplay?window.dispatchEvent(new Event('pitwall:race-evidence')):dialog.current?.showModal()}><Database size={17}/></button><button className="icon-button" title={historicalReplay?"Export race evidence":"Export saved research decision"} aria-label={historicalReplay?"Export race evidence":"Export saved research decision"} onClick={exportDecision}><Download size={17}/></button><div className="operator">RE<span>RACE ENGINEER</span></div></header>
  <aside className="rail"><div className="rail-mark">PW<span>01</span></div>{ICONS.map((Icon,i)=><button key={TABS[i]} title={TABS[i]} aria-label={TABS[i]} className={tab===i?'active':''} onClick={()=>navigate(i)}><Icon size={19}/></button>)}<button className="rail-help" title="Workspace guide" aria-label="Workspace guide" onClick={()=>historicalReplay?window.dispatchEvent(new Event('pitwall:race-evidence')):dialog.current?.showModal()}><CircleHelp size={19}/></button><span className="rail-caption">OPEN TWIN / V.01</span></aside>
  <main className="main-area">
   <div className="session-bar"><div className="session-title"><span className="eyebrow">RACE OPERATIONS / SAVED SIMULATION</span><h1>{circuit}<span> / </span><small>Strategy workstation</small></h1></div><div className="session-controls"><label>SESSION<select value={circuit} aria-label="Circuit" onChange={e=>changeCircuit(e.target.value)}>{report.decisions.map(r=><option key={r.circuit}>{r.circuit}</option>)}</select></label>{historicalReplay?<span className="historical-session">2023 BRITISH GP / HAM</span>:<><div className="session-lap"><span>LAP</span><b>{String(lap).padStart(2,'0')}</b><small>/ {total}</small></div><div className="track-status"><i className={row.state[17]?'yellow-dot':''}/><span>{row.state[17]?'SAFETY CAR':'GREEN FLAG'}<small>SIMULATOR STATE</small></span></div></>}</div></div>
   <nav className="workspace-tabs" aria-label="Main navigation">{TABS.map((name,i)=><button key={name} className={tab===i?'active':''} aria-current={tab===i?'page':undefined} onClick={()=>navigate(i)}><span>0{i+1}</span>{name}</button>)}<span className="run-label"><i/> {report.runId}</span></nav>
   <div className="replay-toolbar">
    <span className="replay-status" role="status"><i aria-hidden="true"/>{executing?'Running checkpoint…':executed===circuit?'Backend run complete · checkpoint and lap trace matched':'Verified replay ready'}</span>
    <div className="replay-actions">
     {(circuit!=='Bahrain'||tab!==0)&&<button className="outline-button" disabled={executing} onClick={openBahrainDemo}>Bahrain pit demo</button>}
     {circuit==='Silverstone'&&<button className="outline-button" aria-expanded={showPitReview} onClick={()=>{setShowPitReview(!showPitReview);setPlaying(false)}}>Mid-race pit demo</button>}
     <button className="outline-button replay-run" disabled={executing} onClick={()=>void executeRace()}><Play size={13} aria-hidden="true"/>{executing?'Running…':circuit==='Bahrain'?'Run Bahrain Simulation':'Run Silverstone Simulation'}</button>
    </div>
   </div>
   {circuit==='Silverstone'&&showPitReview&&<PitReview bundle={bundle} onClose={()=>setShowPitReview(false)}/>}
   {circuit==='Bahrain'&&tab===0&&<Panel title="Hamilton pit strategy" tag="BAHRAIN 2023 / 57 LAPS" className="pit-overview">
    <div className="pit-comparison">
     <div className="pit-lane">
      <div className="pit-lane-heading"><div><h3>Recorded race</h3><p>Pit entry at end of lap</p></div><div className="pit-finish"><small>Finish</small><strong>P{historical.frames[historical.frames.length-1].drivers.find(d=>d.driver==='HAM')?.position}</strong></div></div>
      <div className="pit-stops">{historical.frames.filter(f=>f.drivers.some(d=>d.driver==='HAM'&&d.pit)).map(f=><span className="pit-stop" key={f.lap}>Lap {f.lap}</span>)}</div>
     </div>
     <div className="pit-lane">
      <div className="pit-lane-heading"><div><h3>Simulated policy</h3><p>Select a pit call to inspect the decision</p></div><div className="pit-finish"><small>Finish</small><strong>P{run.laps[total-1].position}</strong></div></div>
      <div className="pit-stops">{run.laps.filter(l=>l.action>0).map(l=><button key={l.lap} className="pit-stop" aria-pressed={lap===l.lap} onClick={()=>selectLap(l.lap)}>Lap {l.lap}<span>{l.actionName}</span></button>)}</div>
     </div>
    </div>
    <div className="pit-overview-footer"><p>Model calls occur before the selected lap in a simulated field.</p><div className="replay-actions"><button className="outline-button" onClick={()=>navigate(3)}>Twin validation</button><button className="outline-button pit-twin-link" onClick={()=>navigate(4)}>Open Digital Twin · Lap {lap}<ArrowRight size={14} aria-hidden="true"/></button></div></div>
   </Panel>}
   {executionError&&<p className="note" role="alert">{executionError}</p>}
   {tab!==4&&!historicalReplay&&<div className="summary-strip"><Metric label="AGENT / PRE-DECISION" value={`P${position}`} unit="HAM"/><Metric label="CURRENT ACTION" value={ACTIONS[row.action].toUpperCase()} tone="mint"/><Metric label="TYRE LIFE" value={age} unit={`LAPS / ${compound}`}/><Metric label="GAP AHEAD" value={fmt(row.state[12]*60,3)} unit="s"/><Metric label="PIT-LANE LOSS" value={fmt(row.state[18]*60)} unit="s / MODEL"/><Metric label="HELD-OUT PACE MAE" value={fmt(validation.mae,3)} unit="s / LAP"/></div>}

   {historicalReplay&&<HistoricalOperations key={revision} data={bundle.historical} time={raceTime}
     playing={playing} speed={raceSpeed} seek={seekRace} toggle={togglePlayback} onSpeed={setRaceSpeed}
     onInspect={value=>{selectLap(value);navigate(1)}}/>}
   {tab===0&&!historicalReplay&&<div className="operations-grid">
    <Panel title="Timing tower" tag="FASTF1 / 2023" className="timing-panel"><div className="timing-subhead"><span>HISTORICAL LAP {String(lap).padStart(2,'0')}</span><span>{drivers.length} CARS</span></div><table className="timing-table"><thead><tr><th>P</th><th>DRIVER</th><th>GAP</th><th>LAST LAP</th><th>TYRE</th><th>AGE</th></tr></thead><tbody>{drivers.map(d=><tr key={d.driver} className={driver===d.driver?'selected-row':''} onClick={()=>setDriver(d.driver)}><td>{d.position??'—'}</td><td><button aria-label={`Select ${d.driver}`} onClick={()=>setDriver(d.driver)}><i style={{background:driverColor(d.driver)}}/>{d.driver}</button></td><td>{d.gap===0?'LEADER':d.gap==null?'—':`+${fmt(d.gap,3)}`}</td><td className="timing-lap">{lapTime(d.lapTime)}</td><td><span className="compound-badge" style={{color:tyreColor(d.compound),borderColor:tyreColor(d.compound)}}>{d.compound[0]}</span></td><td>{d.age??'—'}{d.pit&&<b className="pit-indicator"> P</b>}</td></tr>)}</tbody></table><Note>Click a driver to inspect sectors. Gaps compare completion of the same lap; this is historical context, separate from the agent field.</Note></Panel>
    <Panel title="Circuit intelligence" tag="HISTORICAL CONTEXT" className="circuit-panel"><Circuit circuit={circuit} drivers={drivers} selected={driver} onSelect={setDriver} modelProgress={progress}/><div className="sector-readouts">{['SECTOR 1','SECTOR 2','SECTOR 3','LAP TIME'].map((label,i)=><div key={label}><span>{label}<small>{driver}</small></span><strong className={i===1?'purple':''}>{i===3?lapTime(selected?.lapTime):fmt(selected?.sectors[i],3)}</strong><small>{selected?'MEASURED / FASTF1':'NO RECORDED LAP'}</small></div>)}</div></Panel>
    <Panel title="Strategy command" tag="AGENT / HAM" className="command-panel"><div className="decision-head"><span>EXECUTED AT LAP {String(lap).padStart(2,'0')}</span><h2>{ACTIONS[row.action].toUpperCase()}<ArrowDownRight size={25}/></h2><div className="decision-tag"><i/>{decision?.mandatoryCompoundChange?'MANDATORY COMPOUND CHANGE':decision?.maskChangedChoice?'ACTION MASK APPLIED':'D3RQN–PER POLICY'}</div></div><ActionValues row={row} decision={decision}/><div className="decision-reason"><span><Network size={13}/> DECISION RATIONALE</span><p>{explanationMessage}</p></div><button className="panel-link" onClick={()=>navigate(1)}>OPEN DECISION LAB <ArrowRight size={14}/></button><Note>Q values are expected returns, not confidence scores.</Note></Panel>
    <Panel title="Pace & race evolution" tag="SAVED AGENT ROLLOUT" className="pace-panel" tools={<div className="mini-tabs">{(['pace','position','gaps'] as const).map(t=><button key={t} className={trace===t?'active':''} onClick={()=>setTrace(t)}>{t.toUpperCase()}</button>)}</div>}><Plot series={traceSeries} cursor={lap} onSelect={selectLap} height={162} domain={trace==='position'?[1,20]:undefined} invert={trace==='position'} yLabel={trace==='position'?'POSITION ↓ BETTER':'SECONDS'}/><Timeline run={run} lap={lap} onSelect={selectLap}/></Panel>
    <Panel title="Car state" tag="PRE-DECISION" className="car-panel" tools={<button className="eng-open" onClick={()=>navigate(4)}>INSPECT CAR ↗</button>}><Car compound={compound} age={age} inventory={row.state.slice(8,11)}/></Panel>
    <Panel title="Alternative outcomes" tag="PAIRED SIMULATION" className="branches-panel"><Branches decision={decision}/></Panel>
    <Panel title="Research pulse" tag="CURRENT CIRCUIT" className="pulse-panel"><div className="pulse-results">{benchmark.slice(0,4).map(b=><div key={b.method}><span>{METHOD[b.method]}</span><div><i style={{width:`${b.mean/20*100}%`,background:b.method==='shaped'?COLORS[0]:'#53636e'}}/></div><strong>P{fmt(b.mean)}</strong></div>)}</div><Note>Mean finishing position. Lower is better. Current agent does not consistently beat the baselines.</Note><button className="panel-link" onClick={()=>navigate(2)}>VIEW BENCHMARKS & UNCERTAINTY <ArrowRight size={14}/></button></Panel>
   </div>}

   {tab===1&&<div className="analysis-grid">
    <Panel title="Decision record" tag={`HAM / LAP ${lap}`} className="decision-record"><div className="record-hero"><span className="eyebrow">D3RQN–PER / SEED {run.trainingSeed}</span><h2>{ACTIONS[row.action]}</h2><p>{explanationMessage}</p></div><div className="record-metrics"><Metric label="POSITION BEFORE" value={`P${position}`}/><Metric label="TYRE AGE BEFORE" value={age} unit="LAPS"/><Metric label="RAW POLICY CHOICE" value={decision?ACTIONS[decision.rawPolicyAction]:'—'}/><Metric label="CONSTRAINT OVERRIDE" value={decision?decision.maskChangedChoice?'YES':'NO':'—'}/></div><ActionValues row={row} decision={decision}/><Timeline run={run} lap={lap} onSelect={selectLap}/></Panel>
    <Panel title="Temporal attribution" tag="TIMESHAP"><Attribution lap={lap} decision={decision} onInspect={inspectExplained} available={explained.length>0}/></Panel>
    <Panel title="Decision path" tag="BALANCED VIPER"><div className="tree-status"><ShieldCheck size={18}/><span>{decision?decision.treeAgrees?'SURROGATE AGREES WITH EXECUTED ACTION':'SURROGATE DISAGREES':'SURROGATE UNAVAILABLE'}</span></div><div className="decision-tree"><div className="tree-root">OBSERVATION + PREVIOUS OBSERVATION</div>{decision?.rules.map((rule,i)=><div className="tree-node" key={i}><span>0{i+1}</span><div><strong>{rule.feature}</strong><p>{rule.operator} {fmt(rule.threshold,5)}<small>OBSERVED {fmt(rule.value,5)}</small></p></div></div>)}<div className="tree-leaf"><i/>{decision?ACTIONS[decision.treeAction]:'—'}</div></div><Note>Values use the surrogate’s normalized features. Agreement on frequent “stay out” decisions alone does not validate pit explanations.</Note></Panel>
    <Panel title="Counterfactual strategy branches" tag="SAME STATE / SAME RANDOM SCENARIO" className="wide"><Branches decision={decision}/><div className="branch-cards">{decision?.alternatives.map(a=><div key={a.action} style={{borderTopColor:COLORS[a.action]}}><span>{a.actionName}</span><strong>P{a.position}</strong><small>{fmt(a.totalTime)} s TOTAL RACE</small><b>{a.action===row.action?'EXECUTED':'COUNTERFACTUAL'}</b></div>)}</div></Panel>
    <Panel title="Rare-action fidelity" tag="HELD-OUT STATES">{explain?<><div className="fidelity-summary"><Metric label="BALANCED MACRO-F1" value={fmt(explain.balanced.macroF1,3)}/><Metric label="EXCLUDING FORCED STOPS" value={fmt(explain.balancedWithoutForcedFinish.macroF1,3)} tone="amber"/></div><table className="data-table"><thead><tr><th>ACTION</th><th>PREC.</th><th>RECALL</th><th>N</th></tr></thead><tbody>{explain.balanced.perClass.map(c=><tr key={c.action}><td>{c.action}</td><td>{c.evaluable?fmt(c.precision,3):'—'}</td><td>{c.evaluable?fmt(c.recall,3):'—'}</td><td>{c.support}</td></tr>)}</tbody></table><Note>{explain.evaluation.states} states / {explain.evaluation.episodes} episodes. {explain.evaluation.forcedFinishStates} forced finish decisions. No supported claim for absent classes: {explain.evaluation.absentClasses.join(', ')}.</Note></>:<Note>{'Fidelity results are unavailable.'}</Note>}</Panel>
   </div>}

   {tab===1&&explain&&<Fidelity explain={explain}/>}
   {tab===2&&<div className="experiment-grid">
    <Panel title="Strategy benchmark" tag={`${circuit.toUpperCase()} / LOWER IS BETTER`} className="benchmark-panel"><div className="section-intro"><h2>Every strategy. The same race scenarios.</h2><p>Finishing position across paired simulation scenarios. Error bars show ±1 standard deviation, not confidence intervals.</p></div><div className="benchmark-bars"><div className="benchmark-axis"><span>P1</span><span>P5</span><span>P10</span><span>P15</span><span>P20</span></div>{benchmark.map(b=><div className="benchmark-row" key={b.method}><span>{METHOD[b.method]}</span><div className="benchmark-track"><i style={{width:`${(b.mean-1)/19*100}%`,background:b.method==='shaped'?COLORS[0]:b.method==='unshaped'?'#ad97d8':'#617583'}}/><b style={{left:`${Math.max(0,(b.mean-b.std-1)/19*100)}%`,width:`${(Math.min(20,b.mean+b.std)-Math.max(1,b.mean-b.std))/19*100}%`}}/></div><strong>{fmt(b.mean)}<small> ± {fmt(b.std)}</small></strong></div>)}</div><table className="data-table"><thead><tr><th>METHOD</th><th>MEAN ± SD</th><th>MEAN LEGAL TIME</th><th>LEGAL</th><th>ROLLOUTS</th></tr></thead><tbody>{benchmark.map(b=><tr key={b.method}><td>{METHOD[b.method]}</td><td>{fmt(b.mean)} ± {fmt(b.std)}</td><td>{fmt(b.meanLegalTime,2)} s</td><td>{fmt(b.legalRate*100,0)}%</td><td>{b.independentRollouts}</td></tr>)}</tbody></table><Note>Historical schedule = recorded pit schedule replayed inside the twin, not the observed race result. Legal completion includes the environment’s mandatory final compound-change constraint.</Note></Panel>
    <Panel title="Statistical comparison" tag="SHAPED AGENT − BASELINE"><div className="section-intro"><h2>Does the improvement hold?</h2><p>Negative differences favour the shaped agent. Positive differences favour the baseline.</p></div><table className="data-table comparison-table"><thead><tr><th>BASELINE</th><th>Δ POSITION</th><th>95% CI</th><th>ADJ. P</th></tr></thead><tbody>{report.comparisons.filter(c=>c.circuit===circuit).map(c=><tr key={c.baseline}><td>{METHOD[c.baseline]}</td><td className={c.meanDelta<0?'mint':'amber'}>{c.meanDelta>0?'+':''}{fmt(c.meanDelta)}</td><td>{c.ci95?`${fmt(c.ci95[0])} … ${fmt(c.ci95[1])}`:'—'}</td><td>{fmt(c.holmPValue,3)}</td></tr>)}</tbody></table><div className="finding"><FlaskConical size={20}/><div><strong>EXPLORATORY RESULT</strong><p>{report.training.filter(t=>t.shaping).length} training seeds in the shaped arm. Interpret paired differences alongside their uncertainty.</p></div></div><Note>Confidence intervals and Holm-adjusted p-values are taken from the saved paired benchmark report.</Note></Panel>
    <Panel title="Learning dynamics" tag="SHAPED VS UNSHAPED" className="wide"><div className="section-intro"><h2>Reward shaping ablation</h2><p>Each curve is one training seed. Validation finishing position, lower is better. Equal training budgets per arm.</p></div><Plot series={report.training.map((t,i)=>({name:`${t.shaping?'SHAPED':'UNSHAPED'} / ${t.seed}`,color:t.shaping?['#54d6c6','#8cded4','#2a9b90'][i%3]:['#a797d0','#d1bee9','#795f9f'][i%3],values:t.curve.map(c=>c.meanValidationPosition)}))} height={205} domain={[1,20]} invert yLabel="POSITION / TRAINING EPISODES" xValues={report.training[0].curve.map(c=>c.episode)}/><div className="training-budget">{report.training.filter(t=>t.seed===run.trainingSeed).map(t=><Metric key={`${t.seed}-${t.shaping}`} label={`SEED ${t.seed} / ${t.shaping?'SHAPED':'UNSHAPED'}`} value={t.episodes} unit={`EPISODES · ${t.environmentSteps.toLocaleString()} STEPS`}/>)}<Note>Training episodes on the horizontal axis. No established faster-convergence result in this run.</Note></div></Panel>
    <Panel title="Double DQN timing follow-up" tag="SEPARATE STUDY" className="wide">
      <Note>{bundle.timingStudy.scenarioCount} paired held-out simulator scenarios per circuit. Spread across {bundle.timingStudy.trainingSeeds.length} training seeds.</Note>
      <table className="data-table"><thead><tr><th>CIRCUIT</th><th>ORIGINAL DQN</th><th>EVALUATED POLICY</th><th>PLANNER</th><th>Δ TIME VS ORIGINAL</th></tr></thead><tbody>{bundle.timingStudy.circuits.map(({circuit,summary})=><tr key={circuit}><td>{circuit}</td><td>{fmt(summary.original.position,3)} ± {fmt(summary.original.seed_sd,3)}</td><td>{fmt(summary.corrected.position,3)} ± {fmt(summary.corrected.seed_sd,3)}</td><td>{fmt(summary.planner.position,3)}</td><td>{fmt(summary.corrected.seconds-summary.original.seconds,3)} s</td></tr>)}</tbody></table>
      <Note>The timing layer was fitted for Bahrain and Monza. Silverstone uses the original DQN. The replay and Decision Lab use the recurrent checkpoint identified above.</Note>
    </Panel>
    <Panel title="Cross-circuit generalisation" tag="SEEN / UNSEEN"><table className="data-table"><thead><tr><th>CIRCUIT</th><th>SPLIT</th><th>SHAPED</th><th>UNSHAPED</th></tr></thead><tbody>{report.benchmark.filter(b=>b.method==='shaped').map(b=><tr key={b.circuit}><td><button className="text-button" onClick={()=>changeCircuit(b.circuit)}>{b.circuit}</button></td><td className={b.seenCircuit?'':'purple'}>{b.seenCircuit?'SEEN':'UNSEEN'}</td><td>{fmt(b.mean)}</td><td>{fmt(report.benchmark.find(u=>u.circuit===b.circuit&&u.method==='unshaped')?.mean)}</td></tr>)}</tbody></table><Note>Policy exposure is reported for each evaluated circuit. Pace calibration and policy training have separate splits.</Note></Panel>
   </div>}

   {tab===3&&<div className="validation-grid">
    <Panel title="Digital twin validation" tag="2022 CALIBRATION → 2023 TEST"><div className="validation-metrics"><Metric label="MEAN ABSOLUTE ERROR" value={fmt(validation.mae,3)} unit="s / LAP" tone="mint"/><Metric label="ROOT MEAN SQUARE ERROR" value={fmt(validation.rmse,3)} unit="s / LAP"/><Metric label="SIGNED BIAS" value={fmt(validation.bias,3)} unit="s / LAP"/><Metric label="HELD-OUT CLEAN LAPS" value={validation.n}/></div><div className="section-intro"><h2>Predicted pace vs observed pace</h2><p>All clean green-flag laps in the held-out race. Diagonal = perfect agreement.</p></div><Residuals data={historical.residuals}/><Note>Measured pace validation does not validate overtaking, safety-car behaviour or counterfactual pit strategy outcomes.</Note></Panel>
    <Panel title="Calibration model" tag={validation.trainRaceId}><div className="section-intro"><h2>Open assumptions. Inspectable error.</h2><p>The simulator combines circuit and driver pace, compound offsets, tyre age and an assumed fuel effect.</p></div><table className="data-table"><thead><tr><th>COMPOUND</th><th>DEG. s/LAP²</th><th>AGE RANGE</th><th>TEST MAE</th></tr></thead><tbody>{['SOFT','MEDIUM','HARD'].map((c,i)=><tr key={c}><td><i className="action-dot" style={{background:tyreColor(c)}}/>{c}</td><td>{fmt(model.coefficients[3+i],4)}</td><td>{model.ageRanges[c]?.join('–')} L</td><td>{fmt(validation.perCompound[c]?.mae,3)}</td></tr>)}</tbody></table><div className="model-pit"><Metric label="CALIBRATED PIT LOSS" value={fmt(model.pitLoss)} unit="s"/><Metric label="MODEL SCOPE" value="LAP BOUNDARY"/></div>{row.outsideCalibratedAge&&<div className="finding"><Activity size={20}/><div><strong>EXTRAPOLATION AT LAP {lap}</strong><p>The current tyre age lies outside the calibration data range.</p></div></div>}<Note>Fuel and tyre effects are not separately identifiable from public timing alone. Fitted coefficients are model parameters, not measured physical tyre wear.</Note></Panel>
    <Panel title="Error by circuit" tag="HELD-OUT RACES"><table className="data-table"><thead><tr><th>TEST RACE</th><th>MAE</th><th>RMSE</th><th>BIAS</th><th>N</th></tr></thead><tbody>{report.calibration.validation.map(v=><tr key={v.raceId}><td>{v.raceId}</td><td>{fmt(v.mae,3)}</td><td>{fmt(v.rmse,3)}</td><td>{fmt(v.bias,3)}</td><td>{v.n}</td></tr>)}</tbody></table></Panel>
    <Panel title="Data & model lineage" tag="REPRODUCIBLE ARTIFACTS"><div className="lineage"><span>FASTF1 / 2022</span><ArrowRight size={16}/><span>PACE CALIBRATION</span><ArrowRight size={16}/><span>OPEN GYM TWIN</span><ArrowRight size={16}/><span>D3RQN–PER</span></div><Note>Run {report.runId}. Model seed {run.trainingSeed}. Saved simulations, explanations and context must match before the workstation loads them.</Note><button className="outline-button" onClick={()=>historicalReplay?window.dispatchEvent(new Event('pitwall:race-evidence')):dialog.current?.showModal()}>INSPECT PROVENANCE <Database size={14}/></button></Panel>
   </div>}
   {tab===4&&<CarEngineering key={circuit} row={row} run={run} model={model} onLap={selectLap} onBack={()=>navigate(0)}/>}
   <div className="workspace-footnote"><span><ShieldCheck size={12}/> {report.runId} · VERIFIED MODEL AND DECISION ARTIFACTS</span><span>OPEN DATA. TRACEABLE DECISIONS.</span></div>
  </main>
  {!historicalReplay&&<footer className="transport"><div className="playback-buttons"><button aria-label="Reset replay" title="Reset replay" onClick={()=>selectLap(1)}><RotateCcw size={16}/></button><button aria-label="Previous lap" onClick={()=>selectLap(lap-1)} disabled={lap===1}><ChevronLeft size={18}/></button><button className="play-button" aria-label={playing?'Pause replay':'Play replay'} onClick={togglePlayback}>{playing?<Pause size={16}/>:<Play size={16}/>}</button><button aria-label="Next lap" onClick={()=>selectLap(lap+1)} disabled={lap===total}><ChevronRight size={18}/></button><select value={race?raceSpeed:speed} aria-label="Replay speed" onChange={e=>(race?setRaceSpeed:setSpeed)(Number(e.target.value))}>{(race?raceReplaySpeeds:[1,2,4,8,16,32]).map(s=><option key={s} value={s}>{s}×</option>)}</select></div><div className="scrubber"><div><span>{'MODEL REPLAY / '+clock(raceTime)}</span><span>LAP <b>{String(lap).padStart(2,'0')}</b> / {total}</span></div><input type="range" min="1" max={total} value={lap} onChange={e=>selectLap(Number(e.target.value))} aria-label="Replay lap" style={{'--progress':`${(lap-1)/(total-1)*100}%`} as React.CSSProperties}/></div><button className="transport-action" onClick={nextPit}><SkipForward size={14}/> NEXT PIT</button><button className="transport-action" onClick={inspectExplained} disabled={!explained.length}><ScanLine size={14}/> EXPLAINED LAP</button><div className="replay-indicator"><i/>{playing?'PLAYING':'PAUSED'}<small>RECORDED / NOT LIVE</small></div></footer>}
  <dialog ref={dialog} className="provenance-dialog" onClick={e=>{if(e.target===e.currentTarget)dialog.current?.close()}}><div className="dialog-head"><div><span className="eyebrow">WORKSPACE GUIDE</span><h2>Provenance & interpretation</h2></div><button aria-label="Close provenance" onClick={()=>dialog.current?.close()}><X size={20}/></button></div><p>This standalone workstation combines saved research outputs with historical FastF1 timing. The lap cursor synchronizes lap numbers; it does not imply the simulated race follows the historical field.</p><dl><dt>Run</dt><dd>{report.runId}</dd><dt>Agent</dt><dd>D3RQN–PER / shaped / seed {run.trainingSeed}</dd><dt>Checkpoint SHA-256</dt><dd className="hash">{explain?.checkpointSha256??'Unavailable'}</dd><dt>Timing source</dt><dd>2023 FastF1 cached lap and sector timing</dd><dt>Circuit markers</dt><dd>The historical race animates lap timing over a circuit schematic. Sector times come from the recorded timing feed.</dd><dt>Keyboard</dt><dd>Space: play / pause · ← / →: previous / next lap</dd></dl><h3>Research limitations</h3><ul>{report.limitations.map(l=><li key={l}>{l}</li>)}</ul><button className="outline-button" onClick={exportDecision}><Download size={14}/> EXPORT CURRENT DECISION JSON</button></dialog>
 </div>
}

function Residuals({data}:{data:Context['circuits'][string]['residuals']}){
 const values=data.flatMap(d=>[d.observed,d.predicted]),lo=Math.floor(Math.min(...values)),hi=Math.ceil(Math.max(...values)),size=430,pad=42,scale=(n:number)=>pad+(n-lo)/Math.max(1,hi-lo)*(size-2*pad)
 return <div className="residual-chart"><svg viewBox={`0 0 ${size} ${size-10}`} role="img" aria-label="Held-out lap times. Observed time on horizontal axis, predicted time on vertical axis.">{[0,.25,.5,.75,1].map(f=>{const n=lo+(hi-lo)*f;return <g key={f}><path d={`M${scale(n)} ${pad}V${size-pad}M${pad} ${size-scale(n)}H${size-pad}`} className="gridline" fill="none"/><text x={scale(n)} y={size-pad+16} textAnchor="middle">{fmt(n,1)}</text><text x={pad-8} y={size-scale(n)+3} textAnchor="end">{fmt(n,1)}</text></g>})}<line x1={pad} y1={size-pad} x2={size-pad} y2={pad} stroke="#74838b" strokeDasharray="5 5"/>{data.map((d,i)=><circle key={i} cx={scale(d.observed)} cy={size-scale(d.predicted)} r="2.4" fill={tyreColor(d.compound)} opacity=".45"><title>{d.driver} lap {d.lap}: observed {fmt(d.observed,3)}, predicted {fmt(d.predicted,3)}</title></circle>)}<text x={size/2} y={size-6} textAnchor="middle">OBSERVED LAP TIME / s</text><text transform={`translate(10 ${size/2}) rotate(-90)`} textAnchor="middle">PREDICTED / s</text></svg><div className="scatter-legend">{['SOFT','MEDIUM','HARD'].map(c=><span key={c}><i style={{background:tyreColor(c)}}/>{c}</span>)}</div></div>
}

function Fidelity({explain}:{explain:Explanations}){
 const [method,setMethod]=useState<'balanced'|'ordinary'|'paperTable4'>('balanced')
 const metrics=explain[method],names={balanced:'Balanced VIPER',ordinary:'Ordinary surrogate',paperTable4:'Paper / Table 4'}
 return <Panel title="Surrogate audit" tag="CLASS IMBALANCE / ERROR DISTRIBUTION" className="audit-panel"><div className="audit-grid"><div><div className="section-intro"><h2>Accuracy does not tell the whole story.</h2><p>Inspect which actions the surrogate confuses. Rows are teacher actions; columns are surrogate predictions.</p></div><div className="segmented">{(['balanced','ordinary','paperTable4'] as const).map(m=><button key={m} className={method===m?'active':''} onClick={()=>setMethod(m)}>{names[m].toUpperCase()}</button>)}</div><div className="confusion-matrix"><span className="matrix-axis">TEACHER ↓ / TREE →</span>{['STAY','SOFT','MEDIUM','HARD'].map(n=><span key={n}>{n}</span>)}{metrics.confusion.map((row,i)=>{const support=row.reduce((a,b)=>a+b,0);return [<span key={`label${i}`}>{ACTIONS[i].toUpperCase()}</span>,...row.map((value,j)=><div key={`${i}-${j}`} title={`${ACTIONS[i]} → ${ACTIONS[j]}: ${value} / ${support}`} style={{background:!support?'#151f27':`rgba(${i===j?'70, 171, 148':'169, 108, 119'}, ${.07+.6*value/Math.max(1,support)})`}}><strong>{value}</strong><small>{support?`${fmt(value/support*100,1)}%`:'NO SUPPORT'}</small></div>)]})}</div></div><div><div className="fidelity-summary"><Metric label="OVERALL ACCURACY" value={fmt(metrics.accuracy*100,2)} unit="%"/><Metric label="FOUR-CLASS MACRO-F1" value={fmt(metrics.macroF1,3)} tone="mint"/></div><table className="data-table"><thead><tr><th>ACTION</th><th>PRECISION</th><th>RECALL</th><th>F1</th><th>N</th></tr></thead><tbody>{metrics.perClass.map(c=><tr key={c.action}><td>{c.action}</td><td>{c.evaluable?fmt(c.precision,3):'—'}</td><td>{c.evaluable?fmt(c.recall,3):'—'}</td><td>{c.evaluable?fmt(c.f1,3):'—'}</td><td>{c.support}</td></tr>)}</tbody></table><Note>{method==='paperTable4'?'Published Table 4 reconstructed from the reference paper. Different teacher and test distribution; this is a failure-mode reference, not a direct performance comparison.':'Held-out states from this agent. Compare the per-action support and recall alongside overall accuracy. The forced-stop audit is displayed separately.'}</Note></div></div></Panel>
}











