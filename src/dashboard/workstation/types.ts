export interface Lap { lap:number; action:number; actionName:string; compound:string; age:number; position:number; totalTime:number; lapTime:number; state:number[]; qValues:number[]; outsideCalibratedAge:boolean }
export interface Run { circuit:string; driver:string; trainingSeed:number; seed:number; legal:boolean; laps:Lap[] }
export interface Benchmark { circuit:string; method:string; mean:number; std:number; legalRate:number; seenCircuit:boolean; independentRollouts:number; meanLegalTime?:number|null }
export interface Comparison { circuit:string; baseline:string; meanDelta:number; ci95:number[]|null; pValue:number|null; holmPValue?:number }
export interface Training { shaping:boolean; seed:number; episodes:number; environmentSteps:number; seconds:number; sha256:string; curve:{episode:number;environmentSteps:number;meanValidationPosition:number}[] }
export interface Validation { raceId:string;trainRaceId:string;n:number;mae:number;rmse:number;bias:number;perCompound:Record<string,{n:number;mae:number|null}> }
export interface Report { runId:string; status:string; featureNames:string[]; decisions:Run[]; benchmark:Benchmark[]; comparisons:Comparison[]; training:Training[]; calibration:{validation:Validation[];models:Record<string,{pitLoss:number;coefficients:number[];ageRanges:Record<string,number[]>}>};limitations:string[] }
export interface ClassMetric { action:string; precision:number;recall:number;f1:number;support:number;evaluable:boolean }
export interface Metrics { accuracy:number;macroF1:number;perClass:ClassMetric[];confusion:number[][] }
export interface Attribution { Feature:string;'Shapley Value':number }
export interface Explanation { circuit:string;lap:number;action:number;actionName:string;treeAction:number;treeAgrees:boolean;narrative:string;legalActions:boolean[];mandatoryCompoundChange:boolean;maskChangedChoice:boolean;rawPolicyAction:number;rules:{feature:string;value:number;operator:string;threshold:number}[];alternatives:{action:number;actionName:string;totalTime:number;position:number;legal:boolean}[];timeSHAP:null|{featureContributions:Attribution[];eventContributions:Attribution[];featureAdditivityError:number;eventAdditivityError:number;output:string;comparison:number;action:number} }
export interface Explanations { runId:string;checkpointSha256:string;trainingSeed:number;ordinary:Metrics;balanced:Metrics;balancedWithoutForcedFinish:Metrics;paperTable4:Metrics;decisions:Explanation[];limitations:string[];evaluation:{states:number;episodes:number;absentClasses:string[];forcedFinishStates:number} }
export interface Driver { driver:string;position:number|null;lapTime:number|null;gap:number|null;compound:string;age:number|null;pit:boolean;sectors:(number|null)[] }
export interface Context { runId:string;source:string;circuits:Record<string,{frames:{lap:number;drivers:Driver[]}[];residuals:{driver:string;lap:number;compound:string;observed:number;predicted:number}[]}> }
export const ACTIONS=['Stay out','Pit soft','Pit medium','Pit hard']
export const COLORS=['#54d6c6','#ff6378','#e8d071','#dae4eb']
export const METHOD:Record<string,string>={shaped:'D3RQN · shaped',unshaped:'D3RQN · unshaped',fixed:'Fixed strategy',greedy:'Greedy heuristic',historical_schedule:'Historical schedule'}
export const fmt=(value:number|null|undefined,digits=2)=>value==null||!Number.isFinite(value)?'—':value.toFixed(digits)
export const lapTime=(value:number|null|undefined)=>value==null?'—':`${Math.floor(value/60)}:${(value%60).toFixed(3).padStart(6,'0')}`
export const tyreColor=(compound:string)=>compound==='SOFT'?COLORS[1]:compound==='MEDIUM'?COLORS[2]:compound==='HARD'?COLORS[3]:'#84949d'
export const driverColor=(driver:string)=>({HAM:'#55d9cc',RUS:'#55d9cc',VER:'#658cfa',PER:'#658cfa',NOR:'#f9a960',PIA:'#f9a960',LEC:'#f36e79',SAI:'#f36e79',ALO:'#79c29c',STR:'#79c29c',ALB:'#6dbfef',SAR:'#6dbfef'}[driver]??'#9b9ba8')
