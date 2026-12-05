const compounds=['SOFT','MEDIUM','HARD']
// Matches the compound and age terms in src/research/data.py::vector.
// At the same driver and race lap, intercept, driver and fuel terms cancel.
export function compoundPaceTerm(coefficients:number[],compound:string,age:number) {
  const i=compounds.indexOf(compound)
  if(i<0||coefficients.length<6)return NaN
  return (i===0?coefficients[1]:i===2?coefficients[2]:0)+coefficients[3+i]*age
}

