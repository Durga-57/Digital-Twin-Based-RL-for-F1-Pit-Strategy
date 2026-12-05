import { useId } from 'react'

export const COMPONENTS = [
  ['front-wing', 'Front wing'], ['fl', 'Front left tyre'], ['fr', 'Front right tyre'],
  ['cockpit', 'Cockpit / chassis'], ['floor', 'Floor / sidepods'],
  ['power-unit', 'Power unit'], ['rl', 'Rear left tyre'], ['rr', 'Rear right tyre'],
  ['rear-wing', 'Rear wing'],
] as const
export type ComponentId = typeof COMPONENTS[number][0]

/** Original vector illustration. Component selection carries no sensor inference. */
export function RaceCar({compound='MEDIUM',selected='fl',onSelect,wireframe=false}:{compound?:string;selected?:ComponentId;onSelect?:(id:ComponentId)=>void;wireframe?:boolean}) {
 const id=useId().replace(/:/g,'')
 const colour=compound==='SOFT'?'#ff717b':compound==='MEDIUM'?'#dfc665':'#e5ece6'
 const group=(key:ComponentId)=>({className:`car-component ${selected===key?'selected-component':''}`,onClick:()=>onSelect?.(key),onKeyDown:(e:React.KeyboardEvent<SVGGElement>)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.stopPropagation();onSelect?.(key)}},role:onSelect?'button':undefined,tabIndex:onSelect?0:undefined,'aria-label':`Inspect ${COMPONENTS.find(c=>c[0]===key)?.[1]}`,'aria-pressed':onSelect?selected===key:undefined})
 return <svg className={`engineering-car ${wireframe?'wireframe':''}`} viewBox="0 0 460 660" role="img" aria-label="Detailed top-view race car schematic with selectable components">
 <defs>
  <linearGradient id={`${id}body`}><stop stopColor="#576661"/><stop offset=".2" stopColor="#acbcb0"/><stop offset=".46" stopColor="#e8efde"/><stop offset=".53" stopColor="#f5f8e9"/><stop offset=".77" stopColor="#b4c1b0"/><stop offset="1" stopColor="#4b5d54"/></linearGradient>
  <linearGradient id={`${id}dark`}><stop stopColor="#182723"/><stop offset=".5" stopColor="#63756a"/><stop offset="1" stopColor="#192923"/></linearGradient>
  <linearGradient id={`${id}rubber`}><stop stopColor="#060b09"/><stop offset=".22" stopColor="#24302a"/><stop offset=".5" stopColor="#0b1310"/><stop offset=".83" stopColor="#2c3730"/><stop offset="1" stopColor="#050a07"/></linearGradient>
  <pattern id={`${id}carbon`} width="5" height="5" patternUnits="userSpaceOnUse"><path d="M0 0h2v2H0zM3 3h2v2H3z" fill="#72867b" opacity=".28"/></pattern>
 </defs>
 <g stroke="#355349" fill="none" opacity=".65"><path d="M230 10v630" strokeDasharray="4 7"/><path d="M35 165h390M35 505h390" strokeDasharray="3 6"/><path d="M44 55V608M39 55h10M39 608h10M411 55v553M406 55h10M406 608h10"/><path d="M63 18h40M63 18v30M397 18h-40M397 18v30M63 633h40M63 633v-30M397 633h-40M397 633v-30"/></g>
 <g stroke="#9da99b" strokeWidth="1.2" fill={`url(#${id}dark)`}>
  <path d="M174 227L150 282L133 464L157 541L303 541L327 464L310 282L286 227Z"/>
  <path d="M156 274L141 453L151 483L158 421L171 292ZM304 274L319 453L309 483L302 421L289 292Z" fill="#101c17"/>
  <path d="M133 464L142 534L164 553H296L318 534L327 464L303 483L283 523H177L157 483Z"/>
 </g>
 <g {...group('floor')}><path className="car-surface" d="M184 238Q168 250 166 291L159 368L171 434L192 480H268L289 434L301 368L294 291Q292 250 276 238L268 282H192Z" fill={`url(#${id}body)`} stroke="#d3dfca"/>
  <path d="M174 277L188 262L197 286L190 330L172 346ZM286 277L272 262L263 286L270 330L288 346Z" fill="#182822" stroke="#748d7d"/>
  {[0,1,2,3,4,5,6,7].map(i=><g key={i} stroke="#788e7f" strokeWidth="2"><path d={`M${165+i*.9} ${355+i*9}l22 -8M${295-i*.9} ${355+i*9}l-22 -8`}/></g>)}
  <path d="M157 395L170 423L183 477L161 468ZM303 395L290 423L277 477L299 468Z" fill={`url(#${id}carbon)`}/>
 </g>
 <g {...group('power-unit')}><path className="car-surface" d="M202 345Q230 332 258 345L265 410L249 477L239 538H221L211 477L195 410Z" fill={`url(#${id}body)`} stroke="#e2eada"/>
 <path d="M228 339h4l7 173h-18Z" fill="#556f60"/><path d="M216 399L210 436L218 480M244 399L250 436L242 480" fill="none" stroke="#839b87"/>
 <path d="M218 476h24l-3 51h-18Z" fill={`url(#${id}dark)`}/><rect x="224" y="525" width="12" height="20" rx="5" fill="#101b16" stroke="#b4c7b0"/>
 </g>
 <g stroke="#c7d6c4" fill="none" strokeWidth="3"><path d="M133 151L205 213M133 166L205 185M327 151L255 213M327 166L255 185M128 495L193 459M128 510L200 528M332 495L267 459M332 510L260 528"/><path d="M130 175L197 199M330 175L263 199M130 519L200 481M330 519L260 481" stroke="#536e5c" strokeWidth="2"/></g>
 <g {...group('cockpit')}>
  <path className="car-surface" d="M220 70H240L245 185Q251 214 260 235L256 322Q230 354 204 322L200 235Q209 214 215 185Z" fill={`url(#${id}body)`} stroke="#e2ecd7"/>
  <path d="M226 80h8l2 128h-12Z" fill="#3b6653"/><path d="M221 80h3l-6 133h-3ZM236 80h3l6 133h-3Z" fill="#c4d8bd"/>
  <path d="M214 244Q230 230 246 244L249 300Q230 327 211 300Z" fill="#030906" stroke="#6f8c76"/>
  <ellipse cx="230" cy="272" rx="13" ry="16" fill={`url(#${id}dark)`} stroke="#bac9b4"/>
  <path d="M214 279Q230 290 246 279" stroke="#65bba0" fill="none" strokeWidth="3"/>
  <path d="M208 291Q187 229 230 229Q273 229 252 291M230 230V260" fill="none" stroke="#23392e" strokeWidth="9"/>
  <path d="M208 289Q190 233 230 233Q270 233 252 289" fill="none" stroke="#bdcdb7" strokeWidth="2"/>
  <path d="M218 321l12 -12l12 12v24h-24Z" fill="#273d2e" stroke="#b9c8b0"/>
  <text x="230" y="177" textAnchor="middle" className="car-number">44</text>
 </g>
 <g {...group('front-wing')}>
  <path className="car-surface" d="M105 61Q230 39 355 61L350 105Q280 93 249 113H211Q180 93 110 105Z" fill={`url(#${id}dark)`} stroke="#dbe6d0"/>
  {[0,1,2,3].map(i=><path key={i} d={`M${110+i} ${65+i*9}Q180 ${50+i*11} 217 ${70+i*9}H243Q280 ${50+i*11} ${350-i} ${65+i*9}`} stroke="#c4d2bb" strokeWidth="2" fill="none"/>)}
  <path d="M100 55h11v57h-11ZM349 55h11v57h-11Z" fill="#adbfaa" stroke="#e1ead6"/>
  <path d="M219 54h22v55h-22Z" fill={`url(#${id}body)`} stroke="#dae5ce"/>
 </g>
 <g {...group('rear-wing')}>
  <path className="car-surface" d="M147 554Q230 543 313 554L313 603Q230 616 147 603Z" fill={`url(#${id}dark)`} stroke="#d7e2cc"/>
  {[0,1,2,3].map(i=><path key={i} d={`M151 ${558+i*12}Q230 ${550+i*12} 309 ${558+i*12}`} stroke="#bccdb3" strokeWidth="2" fill="none"/>)}
  <path d="M140 548h9v64h-9ZM311 548h9v64h-9Z" fill="#bccab3" stroke="#e6edd8"/>
  <path d="M218 530v34M242 530v34" stroke="#9caf99" strokeWidth="3"/>
 </g>
 {([['fl',95,131],['fr',318,131],['rl',89,469],['rr',324,469]] as const).map(([key,x,y])=><g key={key} {...group(key)}><rect className="tyre-envelope" x={x-5} y={y-5} width="58" height="91" rx="14" fill={selected===key?`${colour}20`:'transparent'} stroke={selected===key?colour:'#415f49'} strokeDasharray={selected===key?'':'3 4'}/><rect className="car-surface" x={x} y={y} width="48" height="81" rx="12" fill={`url(#${id}rubber)`} stroke="#9cae96" strokeWidth="1.4"/><rect x={x+6} y={y+6} width="36" height="69" rx="10" fill="none" stroke={colour} strokeWidth="2.4"/>{[12,19,29,36].map(v=><path key={v} d={`M${x+v} ${y+9}v63`} stroke="#4c5c47" strokeWidth=".7"/>)}<path d={`M${x+5} ${y+36}h38M${x+5} ${y+45}h38`} stroke="#71876a" strokeWidth=".7"/><text x={x+24} y={y+47} textAnchor="middle" className="tyre-letter" style={{fill:colour}}>{compound[0]}</text></g>)}
 <g className="car-dimension-labels"><text x="230" y="25" textAnchor="middle">FRONT / TOP VIEW</text><text x="230" y="647" textAnchor="middle">OPEN TWIN · COMPONENT SCHEMATIC</text>{[['FL',76,149],['FR',385,149],['RL',69,487],['RR',393,487]].map(([label,x,y])=><text key={label} x={x} y={y} textAnchor="middle">{label}</text>)}</g>
 </svg>
}

