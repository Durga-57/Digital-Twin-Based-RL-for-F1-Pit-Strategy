import * as THREE from 'three'

export type AeroSettings={enabled:boolean;speed:number;yaw:number;density:number;paused:boolean;mode:'streamlines'|'wake'|'combined'}
export const defaultAero:AeroSettings={enabled:true,speed:220,yaw:0,density:48,paused:false,mode:'combined'}

// Art-directed paths around an approximate envelope, not a CFD velocity solution.
// World +Z is the nose; air travels toward -Z. Time is slowed for inspection.
export class AeroFlow {
 readonly group=new THREE.Group()
 private paths:THREE.Vector3[][]=[]
 private points?:THREE.Points
 private settings:AeroSettings={...defaultAero,enabled:false}
 private phase=0
 private readonly samples=120
 constructor(){this.group.name='Illustrative airflow';this.group.visible=false}
 configure(next:AeroSettings){
  const rebuild=next.yaw!==this.settings.yaw||next.density!==this.settings.density||next.mode!==this.settings.mode||!this.points
  this.settings={...next};this.group.visible=next.enabled
  if(rebuild)this.build()
 }
 private clear(){
  for(const child of [...this.group.children]){
   const object=child as THREE.Line
   object.geometry?.dispose()
   const materials=Array.isArray(object.material)?object.material:[object.material]
   materials.forEach(m=>m?.dispose());this.group.remove(child)
  }
  this.paths=[]
 }
 private build(){
  this.clear()
  const {density,yaw,mode}=this.settings,yawSlope=Math.tan(yaw*Math.PI/180)
  const positions:number[]=[],colors:number[]=[]
  const cyan=new THREE.Color('#30cde5'),gold=new THREE.Color('#ffbf64')
  const add=(path:THREE.Vector3[],wake:boolean)=>{
   this.paths.push(path)
   for(let j=1;j<path.length;j++){
    const color=cyan.clone().lerp(gold,wake?.85:Math.exp(-Math.pow((path[j].z+.4)/1.5,2))*.65)
    for(const point of [path[j-1],path[j]]){positions.push(point.x,point.y,point.z);colors.push(color.r,color.g,color.b)}
   }
  }
  if(mode!=='wake')for(let i=0;i<density;i++){
   const path:THREE.Vector3[]=[],lane=i%12,layer=Math.floor(i/12),x0=(lane-5.5)*.31
   const y0=.16+layer*.42,sign=x0<0?-1:1
   for(let j=0;j<=this.samples;j++){
    const z=4.8-j/this.samples*10.8,envelope=Math.exp(-Math.pow(z/2.65,4))
    const low=y0<1.15
    // Lower ribbons part around wheels/body; central upper ribbons lift over the halo.
    let x=x0+sign*Math.max(0,1.27-Math.abs(x0))*envelope*(low?1:.2)
    let y=y0+(low?.06:Math.max(0,1.7-y0)*envelope)
    const downstream=Math.max(0,-z-2.2)
    x+=yawSlope*(4.8-z)*.45+Math.sin(downstream*3+i*.7)*Math.min(.15,downstream*.045)
    y+=Math.sin(downstream*2.6+i)*Math.min(.08,downstream*.025)
    path.push(new THREE.Vector3(x,y,z))
   }
   add(path,false)
  }
  if(mode!=='streamlines')for(const side of [-1,1])for(let k=0;k<8;k++){
   const path:THREE.Vector3[]=[]
   for(let j=0;j<=this.samples;j++){
    const t=j/this.samples*4,angle=t*4*side+k*Math.PI/4,r=.035+t*.065
    path.push(new THREE.Vector3(side*.83+Math.cos(angle)*r+yawSlope*(7+t)*.45,.7+Math.sin(angle)*r+t*.055,-2.25-t))
   }
   add(path,true)
  }
  const geometry=new THREE.BufferGeometry()
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3))
  this.group.add(new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.24,depthWrite:false})))
  const particleGeometry=new THREE.BufferGeometry()
  particleGeometry.setAttribute('position',new THREE.BufferAttribute(new Float32Array(this.paths.length*6*8*3),3))
  const trailColors:number[]=[]
  this.paths.forEach(()=>{for(let k=0;k<6;k++)for(let tail=0;tail<8;tail++){const fade=Math.pow(1-tail/8,2);trailColors.push(.55*fade,fade,.9*fade)}})
  particleGeometry.setAttribute('color',new THREE.Float32BufferAttribute(trailColors,3))
  this.points=new THREE.Points(particleGeometry,new THREE.PointsMaterial({vertexColors:true,size:.045,transparent:true,opacity:.9,blending:THREE.AdditiveBlending,depthWrite:false}))
  this.points.frustumCulled=false;this.group.add(this.points);this.update(0)
 }
 update(dt:number){
  if(!this.settings.paused)this.phase=(this.phase+dt*this.settings.speed/220*.105)%1
  if(!this.points)return
  const attr=this.points.geometry.getAttribute('position') as THREE.BufferAttribute
  this.paths.forEach((path,i)=>{for(let k=0;k<6;k++)for(let tail=0;tail<8;tail++){
   const t=((this.phase+k/6+i*.037-tail*.002+1)%1)*this.samples,index=Math.floor(t)
   const a=path[index],b=path[Math.min(index+1,this.samples)],fraction=t-index
   attr.setXYZ((i*6+k)*8+tail,a.x+(b.x-a.x)*fraction,a.y+(b.y-a.y)*fraction,a.z+(b.z-a.z)*fraction)
  }})
  attr.needsUpdate=true
 }
 dispose(){this.clear()}
}
