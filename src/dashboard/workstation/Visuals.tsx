import { useEffect, useId, useRef, useState } from 'react'
import { RaceCar } from './RaceCar'
import { Maximize2, Minimize2 } from 'lucide-react'
import { Driver, driverColor, fmt, tyreColor } from './types'

export function Plot({series,cursor,onSelect,height=145,yLabel='',domain,invert=false,xValues}:{series:{name:string;color:string;values:(number|null)[]}[];cursor?:number;onSelect?:(lap:number)=>void;height?:number;yLabel?:string;domain?:number[];invert?:boolean;xValues?:number[]}){
 const vals=series.flatMap(s=>s.values).filter((v):v is number=>v!=null&&Number.isFinite(v))
 const lo=domain?.[0]??Math.min(...vals),hi=domain?.[1]??Math.max(...vals),range=Math.max(.01,hi-lo)
 const count=Math.max(...series.map(s=>s.values.length)),left=42,width=640,top=15,bottom=height-24
 const y=(v:number)=>invert?top+(v-lo)/range*(bottom-top):bottom-(v-lo)/range*(bottom-top)
 const x=(i:number)=>left+i/Math.max(1,count-1)*(width-left-12)
 return <div className="plot"><div className="plot-key"><span>{yLabel}</span>{series.map(s=><span key={s.name}><i style={{background:s.color}}/>{s.name}</span>)}</div><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${yLabel}. ${series.map(s=>s.name).join(' and ')}`}>
  {[0,.25,.5,.75,1].map(f=><g key={f}><line x1={left} x2={width-12} y1={top+f*(bottom-top)} y2={top+f*(bottom-top)} className="gridline"/><text x={left-8} y={top+f*(bottom-top)+3} textAnchor="end">{fmt(invert?lo+range*f:hi-range*f,range<5?1:0)}</text></g>)}
  {[0,.2,.4,.6,.8,1].map(f=>{const index=Math.round(f*(count-1));return <g key={f}><line x1={x(index)} x2={x(index)} y1={top} y2={bottom} className="gridline"/><text x={x(index)} y={height-6} textAnchor="middle">{xValues?.[index]??index+1}</text></g>})}
  {series.map(s=><path key={s.name} d={s.values.map((v,i)=>v==null?'':`${i===0||s.values[i-1]==null?'M':'L'}${x(i)},${y(v)}`).join(' ')} fill="none" stroke={s.color} strokeWidth="1.8" vectorEffect="non-scaling-stroke"/>)}
  {cursor!=null&&<g><line x1={x(cursor-1)} x2={x(cursor-1)} y1={top} y2={bottom} stroke="#e7d489" strokeDasharray="3 3"/>{series.map(s=>s.values[cursor-1]!=null&&<circle key={s.name} cx={x(cursor-1)} cy={y(s.values[cursor-1]!)} r="3" fill={s.color}/>)}</g>}
  {onSelect&&Array.from({length:count},(_,i)=><rect key={i} className="plot-hit" x={x(i)-(width-left)/count/2} y={top} width={(width-left)/count} height={bottom-top} fill="transparent" onClick={()=>onSelect(i+1)}><title>Inspect lap {i+1}</title></rect>)}
 </svg></div>
}

const TRACKS:Record<string,{path:string;labels:[number,number,string][];name:string;length:string}>={
 Silverstone:{name:'SILVERSTONE CIRCUIT',length:'5.891 KM',path:'M520 348 L427 260 Q418 251 422 237 L450 194 Q459 179 444 171 L382 149 Q364 142 357 160 L336 216 Q324 244 308 222 L287 198 Q277 184 263 196 Q245 210 235 193 L207 150 Q196 133 204 113 L219 81 Q225 68 242 69 L323 75 L376 51 Q394 42 405 58 L424 73 Q431 79 439 68 Q451 51 464 68 L483 85 Q493 96 504 85 Q515 78 526 90 L625 182 Q642 199 627 212 L583 242 Q572 251 581 265 L619 311 Q639 335 618 348 L564 377 Q544 389 532 369 Z',labels:[[226,53,'01 ABBEY'],[275,178,'03 VILLAGE'],[366,128,'06 BROOKLANDS'],[329,253,'07 LUFFIELD'],[384,28,'09 COPSE'],[526,65,'MAGGOTTS / BECKETTS'],[626,267,'15 STOWE'],[535,405,'18 CLUB'],[510,152,'HANGAR STRAIGHT']]},
 Bahrain:{name:'BAHRAIN INTERNATIONAL CIRCUIT',length:'5.412 KM',path:'M525 345 L535 91 Q536 65 518 69 L471 92 Q460 96 463 115 L470 133 L375 195 Q359 205 350 190 L331 159 Q325 148 315 160 L296 190 Q287 201 276 192 L237 161 Q224 151 212 168 L195 191 Q186 209 208 220 L286 259 Q304 268 292 281 L258 311 Q246 326 264 333 L322 351 Q333 355 342 342 L381 291 Q389 280 403 287 L454 319 Q467 327 463 340 L453 365 Q449 379 467 376 L510 363 Q522 359 525 345 Z',labels:[[555,100,'01 / TURN 1'],[481,151,'03'],[336,131,'04'],[278,151,'06'],[154,214,'08'],[233,298,'10'],[337,380,'11'],[397,268,'13'],[489,398,'15 / FINAL TURN']]},
 Monza:{name:'AUTODROMO NAZIONALE MONZA',length:'5.793 KM',path:'M263 343 L263 157 L279 138 L266 121 L270 98 Q274 46 321 42 Q361 43 398 83 L515 214 L500 231 L516 244 L502 259 L526 284 Q541 300 560 286 Q579 269 565 242 L486 117 Q472 95 483 88 Q500 81 516 108 L606 256 Q638 310 593 350 Q563 377 497 367 L263 343 Z',labels:[[203,112,'01 RETTIFILO'],[309,22,'03 CURVA GRANDE'],[430,96,'04 ROGGIA'],[546,185,'06 LESMO'],[472,242,'08 ASCARI'],[606,369,'11 PARABOLICA'],[275,382,'START / FINISH']]},
}

export function Circuit({circuit,drivers,selected,onSelect,progressByDriver,modelProgress}:{circuit:string;drivers:Driver[];selected:string;onSelect:(d:string)=>void;progressByDriver?:Record<string,number>;modelProgress?:number}){
 const [zoom,setZoom]=useState(false),[projection,setProjection]=useState(true),[geometry,setGeometry]=useState<{x:number;y:number}[]>([])
 const path=useRef<SVGPathElement>(null),id=useId().replace(/:/g,'')
 const track=TRACKS[circuit]??TRACKS.Silverstone
 const [compare,setCompare]=useState('RUS')
 const selectedRow=drivers.find(d=>d.driver===selected)
 const comparisonRow=drivers.find(d=>d.driver===compare&&d.driver!==selected)??drivers.find(d=>d.driver!==selected)
 useEffect(()=>{if(!path.current)return;const node=path.current,length=node.getTotalLength();setGeometry(Array.from({length:1001},(_,i)=>{const p=node.getPointAtLength(i/1000*length);return {x:p.x,y:p.y}}))},[circuit])
 const pointAt=(progress:number)=>{
  const at=((progress%1+1)%1)*1000,i=Math.floor(at),f=at-i,p=geometry[i],q=geometry[Math.min(i+1,1000)]
  return {x:p.x+(q.x-p.x)*f,y:p.y+(q.y-p.y)*f}
 }
 const points=geometry.length?drivers.flatMap(driver=>{
  const progress=progressByDriver?.[driver.driver]
  return progress==null?[]:[{driver,...pointAt(progress)}]
 }):[]
 const modelPoint=geometry.length&&modelProgress!=null?pointAt(modelProgress):null
 const hasMotion=progressByDriver!=null||modelProgress!=null
 return <div className="circuit"><div className="map-top"><div><strong>{track.name}</strong><span>{track.length} <b> / </b> 2023 RACE CONTEXT</span></div><div className="map-tools"><label>COMPARE<select aria-label="Comparison driver" value={comparisonRow?.driver??''} onChange={e=>setCompare(e.target.value)}>{drivers.filter(d=>d.driver!==selected).map(d=><option key={d.driver}>{d.driver}</option>)}</select></label><button disabled={!hasMotion} className={projection?'chosen':''} onClick={()=>setProjection(!projection)} aria-pressed={projection}>{hasMotion?'REPLAY MOTION':'SCHEMATIC'}</button><button title={zoom?'Fit circuit':'Enlarge circuit'} aria-label={zoom?'Fit circuit':'Enlarge circuit'} onClick={()=>setZoom(!zoom)}>{zoom?<Minimize2 size={14}/>:<Maximize2 size={14}/>}</button></div></div>
 <svg viewBox={zoom?'140 35 580 460':'0 0 760 520'} role="img" aria-label={`${circuit} schematic. Markers interpolate timing on a schematic, not measured GPS positions.`}>
 <defs><pattern id={`dots${id}`} width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".55" fill="#344249"/></pattern></defs>
 <g transform="translate(-50 15) scale(1.18)">
 <path d={track.path} fill="none" stroke="#4b5050" strokeWidth="12" strokeLinejoin="round"/>
 <path ref={path} d={track.path} fill="none" stroke="#f1f4ed" strokeWidth="8" strokeLinejoin="round"/>
 <path d={track.path} fill="none" stroke="#060909" strokeWidth="3.7"/>
 <path d={track.path} fill="none" stroke="#54d6c6" strokeWidth="1.6" strokeDasharray="150 1600" pathLength="1750" strokeDashoffset="-340"/>
 {track.labels.map(([x,y,label])=><g key={label}><text x={x} y={y} className="corner-label" textAnchor="middle">{label}</text></g>)}
 <g className="sector-label"><path d="M320 77L315 51" stroke="#ddbd72"/><text x="290" y="40" fill="#ddbd72">SECTOR 1</text><path d="M600 163L643 148" stroke="#77cb93"/><text x="611" y="139" fill="#77cb93">SECTOR 2</text><path d="M458 290L439 320" stroke="#b6a1ec"/><text x="397" y="342" fill="#b6a1ec">SECTOR 3</text></g>
 {projection&&points.filter(p=>p.driver.driver!==selected&&p.driver.driver!==comparisonRow?.driver).map(p=><g key={p.driver.driver} className="map-marker" onClick={()=>onSelect(p.driver.driver)}><circle cx={p.x} cy={p.y} r="3.5" fill={driverColor(p.driver.driver)} opacity=".6" stroke="#0a1115" strokeWidth="1"/><title>{p.driver.driver} · P{p.driver.position} · +{fmt(p.driver.gap)} s</title></g>)}
 {projection&&points.filter(p=>p.driver.driver===selected||p.driver.driver===comparisonRow?.driver).map(p=>{const active=p.driver.driver===selected;const color=active?'#67ded0':'#d5bc69';return <g key={p.driver.driver}><circle cx={p.x} cy={p.y} r="8" fill={color} stroke="#eff5ed" strokeWidth="2"/><path d={`M${p.x+5} ${p.y-5}l14 -19h50`} stroke={color} strokeWidth="1.5" fill="none"/><rect x={p.x+17} y={p.y-42} width="62" height="26" rx="4" fill="#edf2ed"/><path d={`M${p.x+20} ${p.y-39}h9v20h-9Z`} fill={color}/><text x={p.x+52} y={p.y-23} textAnchor="middle" className="car-tag">{p.driver.driver}</text></g>})}
 {projection&&modelPoint&&<g aria-label="Simulated Hamilton marker" transform={`translate(${modelPoint.x} ${modelPoint.y})`}><circle r="14" fill="#00d4b4" opacity=".22"/><circle r="7" fill="#00d4b4" stroke="#fff" strokeWidth="2"/><rect x="12" y="-30" width="77" height="20" rx="3" fill="#0a1824" stroke="#00d4b4"/><text x="50" y="-16" fill="#bffdf1" fontSize="10" textAnchor="middle">MODEL HAM</text></g>}
 </g>
 {(circuit==='Silverstone'?[[16,156],[530,0],[167,368]]:circuit==='Monza'?[[16,156],[350,240],[18,370]]:[[16,156],[530,0],[18,365]]).map(([x,y],i)=><g className="map-sector-card" key={i} transform={`translate(${x} ${y})`}><rect width="164" height="27" fill="#292c28"/><rect y="30" width="164" height="31" fill="#171b19"/><rect y="64" width="164" height="31" fill="#171b19"/><rect width="3" height="27" fill={['#ff9937','#9be23c','#bc76ee'][i]}/><text x="82" y="19" textAnchor="middle" className={`map-sector-title sector-${i}`}>SECTOR {i+1}</text><text x="12" y="51" className="map-sector-driver selected">{selected}</text><text x="152" y="52" textAnchor="end" className="map-sector-time">{fmt(selectedRow?.sectors[i],3)}</text><text x="12" y="85" className="map-sector-driver comparison">{comparisonRow?.driver??'—'}</text><text x="152" y="86" textAnchor="end" className="map-sector-time">{fmt(comparisonRow?.sectors[i],3)}</text></g>)}
 </svg><div className="map-bottom"><span><i/> {selected} SELECTED</span><span>SCHEMATIC · {projection&&hasMotion?(modelProgress!=null?'MODEL LAP-TIME INTERPOLATION':'INTERPOLATED TIMING, NOT GPS'):'CIRCUIT GEOMETRY ONLY'}</span></div></div>
}

export function Car({compound,age,inventory}:{compound:string;age:number;inventory:number[]}){
 return <div className="car-diagram"><RaceCar compound={compound}/><div className="tyre-summary"><span style={{color:tyreColor(compound)}}>{compound}</span><strong>{age}<small> LAPS</small></strong></div><div className="inventory">{['SOFT','MEDIUM','HARD'].map((c,i)=><div key={c}><i style={{borderColor:tyreColor(c),color:tyreColor(c)}}>{c[0]}</i><span>{Math.round(inventory[i]*2)} SETS</span></div>)}</div></div>
}

