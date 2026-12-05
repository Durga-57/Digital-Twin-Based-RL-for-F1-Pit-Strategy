export const teams: Record<string, { name: string; color: string; drivers: string[] }> = Object.fromEntries([
 ['Red Bull Racing','#6389ff',['VER','PER']], ['McLaren','#ff9b42',['NOR','PIA']], ['Mercedes','#57daca',['HAM','RUS']], ['Aston Martin','#51bb98',['ALO','STR']], ['Williams','#80baff',['ALB','SAR']], ['Ferrari','#ff6464',['LEC','SAI']], ['Alfa Romeo','#cf566b',['BOT','ZHO']], ['Haas','#c4cbd0',['HUL','MAG']], ['AlphaTauri','#9aace0',['TSU','DEV']], ['Alpine','#ec81c1',['GAS','OCO']]
].flatMap(([name,color,drivers]) => (drivers as string[]).map(driver => [driver,{name:name as string,color:color as string,drivers:drivers as string[]}])) )
export function sampleState(lap:number) {
 const age=lap<=25?lap:lap-25
 return { age, compound:lap>25?'HARD':'MEDIUM', fuel:Math.max(5,105-(lap-1)*1.92), wear:Math.min(95,age*2.7), temperature:88+age*.55, degradation:age*.005, balance:51.2 }
}
