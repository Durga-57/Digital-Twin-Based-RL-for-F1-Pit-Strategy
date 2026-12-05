import { useId, useState } from 'react'

/** Lap-resolution observations only; animation never invents intermediate readings. */
export function ReplayScope({series,cursor,onSelect,height=150}:{series:{name:string;color:string;values:number[]}[];cursor:number;onSelect:(lap:number)=>void;height?:number}) {
 const id=useId().replace(/:/g,''),[windowed,setWindowed]=useState(true)
 const count=Math.max(...series.map(s=>s.values.length)),start=windowed?Math.max(0,cursor-16):0,end=windowed?Math.min(count,cursor):count
 const values=series.flatMap(s=>s.values.slice(start,end)).filter(Number.isFinite)
 const min=Math.min(...values),max=Math.max(...values),pad=Math.max(.5,(max-min)*.12),lo=min-pad,hi=max+pad
 const x=(i:number)=>44+(i-start)/Math.max(1,end-start-1)*568,y=(v:number)=>height-26-(v-lo)/(hi-lo)*(height-42)
 return <div className="replay-scope">
  <div className="scope-key">{series.map(s=><span key={s.name}><i style={{background:s.color}}/>{s.name}</span>)}<button aria-pressed={windowed} onClick={()=>setWindowed(v=>!v)}>{windowed?'LAST 16 LAPS':'FULL RACE'}</button></div>
  <svg viewBox={`0 0 640 ${height}`} role="img" aria-label={`Lap ${cursor}. ${series.map(s=>`${s.name}: ${s.values[cursor-1]?.toFixed(2)}`).join(', ')}`}>
   <defs>{series.map((s,k)=><linearGradient key={s.name} id={`${id}-${k}`} x1="0" y1="0" x2="0" y2="1"><stop stopColor={s.color} stopOpacity=".22"/><stop offset="1" stopColor={s.color} stopOpacity="0"/></linearGradient>)}</defs>
   {[0,.5,1].map(f=><g key={f}><path d={`M44 ${16+f*(height-42)}H612`} stroke="#29404b" strokeDasharray="2 5"/><text x="36" y={20+f*(height-42)} textAnchor="end">{(hi-f*(hi-lo)).toFixed(1)}</text></g>)}
   {series.map((s,k)=>{const pts=s.values.slice(start,end).map((v,i)=>`${x(i+start)},${y(v)}`).join(' ');return <g key={s.name}><polygon points={`44,${height-26} ${pts} 612,${height-26}`} fill={`url(#${id}-${k})`}/><polyline points={pts} fill="none" stroke={s.color} strokeWidth="6" opacity=".08"/><polyline points={pts} fill="none" stroke={s.color} strokeWidth="1.8"/>{s.values[cursor-1]!=null&&<><circle cx={x(cursor-1)} cy={y(s.values[cursor-1])} r="7" fill={s.color} opacity=".16"/><circle cx={x(cursor-1)} cy={y(s.values[cursor-1])} r="3" fill={s.color}/></>}</g>})}
   <path d={`M${x(cursor-1)} 10V${height-23}`} stroke="#e5d391" strokeDasharray="3 4"/>
   <text x="44" y={height-5}>L{start+1}</text><text x={x(cursor-1)} y="9" textAnchor="middle" fill="#f4dda0">L{cursor}</text><text x="612" y={height-5} textAnchor="end">L{end}</text>
   {Array.from({length:end-start},(_,i)=><rect key={i} x={Math.max(44,x(i+start)-284/Math.max(1,end-start-1))} y="16" width={568/Math.max(1,end-start-1)} height={height-42} fill="transparent" onClick={()=>onSelect(i+start+1)}><title>Inspect lap {i+start+1}</title></rect>)}
  </svg>
  <label className="scope-scrub">INSPECT LAP <input aria-label={`Inspect ${series[0].name} lap`} type="range" min="1" max={count} value={cursor} onChange={e=>onSelect(Number(e.target.value))}/><output>{cursor} / {count}</output></label>
 </div>
}
