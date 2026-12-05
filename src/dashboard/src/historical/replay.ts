export interface ActualLap {
  driver:string; position:number|null; lapTime:number|null; elapsed:number;
  gap:number|null; compound:string; age:number|null; pit:boolean; status:string; sectors:(number|null)[]
}
export interface ModelLap {
  lap:number; position:number; lapTime:number; totalTime:number; elapsed:number;
  compound:string; age:number; action:number; actionName:string; qValues:number[];
  legalActions:boolean[]; rawAction:number; maskChangedChoice:boolean;
  rivals:number[]; legal:boolean; outsideCalibratedAge:boolean; pitStops:number
  state:number[]; mandatoryCompoundChange:boolean; safetyCar:boolean
}
export interface Product {
  schemaVersion:number;
  race:{name:string; circuit:string; date:string; laps:number; driver:string; driverName:string; team:string; grid:number; actualPosition:number; actualGap:number; actualRaceTime:number};
  actual:{lap:number; drivers:ActualLap[]}[];
  classification:{driver:string; name:string; team:string; position:number|null; grid:number; status:string}[];
  predicted:ModelLap[];
  historicalStrategyInTwin:{position:number; totalTime:number; legal:boolean; laps:ModelLap[]};
  calibrationPlanInTwin?:{position:number; totalTime:number; legal:boolean};
  variation:{positions:number[]; median:number; min:number; max:number};
  provenance:{runId:string; checkpointSha256:string; trainingSeed:number; scenarioSeed:number; calibrationRace:string; policy:string; inference:string; sourceUrls:string[]; config:{starting_compound:number;starting_age:number}};
  limitations:string[]
}
export interface Sample {lap:number; time:number}
export function progressAt(samples:Sample[], time:number) {
  let completed=0, previousTime=0;
  for(const sample of samples){
    if(time<sample.time) return completed+Math.max(0,Math.min(1,(time-previousTime)/Math.max(.001,sample.time-previousTime)))*(sample.lap-completed);
    completed=sample.lap; previousTime=sample.time;
  }
  return completed;
}
export function lastAt<T>(rows:T[], time:number, getTime:(r:T)=>number):T|undefined {
  let result:T|undefined;
  for(const row of rows){if(getTime(row)>time) break; result=row}
  return result;
}
// The twin applies the pit action at the start of a simulated lap.
export function modelLapAt(rows: ModelLap[], time: number) {
  const completed = lastAt(rows, time, row => row.elapsed)?.lap ?? 0;
  return Math.min(rows.length, completed + 1);
}
export const raceReplaySpeeds = [1, 8, 16, 32, 64, 128];
export const clock=(seconds:number)=>`${Math.floor(seconds/3600).toString().padStart(2,'0')}:${Math.floor(seconds%3600/60).toString().padStart(2,'0')}:${Math.floor(seconds%60).toString().padStart(2,'0')}`;
export const lapTime=(n:number|null|undefined)=>n==null?'—':`${Math.floor(n/60)}:${(n%60).toFixed(3).padStart(6,'0')}`;
export const tyreColor=(c:string)=>({SOFT:'#ff6b7f',MEDIUM:'#e7ca74',HARD:'#e3e8ed'}[c]??'#7d929e');
export function validateProduct(d:Product){
  if(d.schemaVersion!==1||d.race?.driver!=='HAM'||d.predicted?.length!==52||d.actual?.length!==52||!d.provenance?.checkpointSha256) throw new Error('Replay data is incomplete or incompatible. Rebuild the historical product.');
  for(let i=0;i<52;i++){
    if(d.predicted[i].lap!==i+1||!Number.isFinite(d.predicted[i].totalTime)||(i>0&&d.predicted[i].totalTime<=d.predicted[i-1].totalTime)||!d.actual[i].drivers.some(r=>r.driver==='HAM'&&Number.isFinite(r.elapsed))) throw new Error('Race timing failed validation.');
  }
}
