export interface ReplayRow { driver:string; position:number|null; lapTime:number|null; gap:number|null; compound:string; age:number|null; stint:number|null; pit:boolean; sectors:(number|null)[]; trackStatus:string }
export interface ReplayData { meta:{circuit:string;totalLaps:number;source:string;gapDefinition:string}; frames:{lap:number;drivers:ReplayRow[]}[] }
export function formatLap(value:number|null|undefined){if(value==null)return '—';return `${Math.floor(value/60)}:${(value%60).toFixed(3).padStart(6,'0')}`}
