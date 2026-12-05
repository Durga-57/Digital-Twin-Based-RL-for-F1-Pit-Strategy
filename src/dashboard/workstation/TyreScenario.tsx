import { useState } from 'react'
import { compoundPaceTerm } from './twinScenario'
import { fmt, tyreColor, type Report } from './types'

const compounds=['SOFT','MEDIUM','HARD']
export function TyreScenario({compound,age,model,policySet}:{compound:string;age:number;model:Report['calibration']['models'][string];policySet?:{compound:string;age:number}}) {
  const [candidate,setCandidate]=useState('MEDIUM'),[candidateAge,setCandidateAge]=useState(1)
  const delta=compoundPaceTerm(model.coefficients,candidate,candidateAge)-compoundPaceTerm(model.coefficients,compound,age)
  const range=model.ageRanges[candidate],baselineRange=model.ageRanges[compound]
  const outside=!range||candidateAge<range[0]||candidateAge>range[1]
  const baselineOutside=!baselineRange||age<baselineRange[0]||age>baselineRange[1]
  const extrapolation=outside&&baselineOutside?'Both tyre ages are outside their calibration ranges.':outside?'Candidate age is outside its calibration range.':baselineOutside?'Current set age is outside its calibration range.':null
  return <section className="eng-scenario">
    <header className="eng-heading"><span>03 / TYRE SCENARIO LAB</span><span>FITTED PACE MODEL</span></header>
    <div className="scenario-body"><div><h2>Change the tyre. Compare the pace.</h2><p>Compare with the selected lap’s pre-decision {compound.toLowerCase()} set, aged {age} laps. Driver, race lap and fuel assumption stay fixed.</p>
      <div className="scenario-compounds" aria-label="Scenario compound">{compounds.map(c=><button key={c} aria-pressed={candidate===c} style={{color:tyreColor(c)}} onClick={()=>setCandidate(c)}>{c}</button>)}</div>
      <label className="scenario-age">SCENARIO TYRE AGE <output>{candidateAge} LAPS</output><input type="range" min="0" max="60" value={candidateAge} aria-label="Scenario tyre age" onChange={e=>setCandidateAge(Number(e.target.value))}/></label>
      <button className="scenario-match" onClick={()=>{if(compounds.includes(compound)){setCandidate(compound);setCandidateAge(Math.min(60,age))}}}>MATCH CURRENT SET</button>
      {policySet&&<button className="scenario-match" onClick={()=>{setCandidate(policySet.compound);setCandidateAge(policySet.age)}}>COMPARE POLICY SET</button>}
    </div><div className="scenario-result"><span>MODELLED PACE DIFFERENCE</span><strong>{Number.isFinite(delta)?Math.abs(delta)<.0005?'0.000':`${delta>0?'+':''}${fmt(delta,3)}`:'—'} <small>s / lap</small></strong><b>{!Number.isFinite(delta)?'MODEL UNAVAILABLE':Math.abs(delta)<.0005?'SAME MODELLED PACE':delta<0?'FASTER THAN CURRENT SET':'SLOWER THAN CURRENT SET'}</b><p>Candidate calibration: {range?`${range[0]}–${range[1]} laps`:'unavailable'}</p>{extrapolation&&<div className="scenario-warning">EXTRAPOLATION · {extrapolation}</div>}<p>Pit loss: {fmt(model.pitLoss)} s, excluded from this pace comparison.</p></div></div>
    <div className="eng-source">LOCAL MODEL COMPARISON · DOES NOT RUN THE POLICY OR CHANGE THE SAVED ROLLOUT. NO BRAKE, THERMAL OR AERODYNAMIC PHYSICS ARE INFERRED.</div>
  </section>
}
