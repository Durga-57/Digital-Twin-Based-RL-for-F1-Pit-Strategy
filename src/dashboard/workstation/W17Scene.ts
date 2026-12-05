import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { AeroFlow, type AeroSettings } from './AeroFlow'
import { SurfaceRealism } from './SurfaceRealism'
import type { ComponentId } from './RaceCar'

export type ViewState={selected:ComponentId|null;wireframe:boolean;xray:boolean;isolate:boolean;explode:number;rotate:boolean;aero:AeroSettings;wheelMotion?:{speed:number;paused:boolean};surfaceWear?:number;wireColor?:string;wireOpacity?:number;wireOnly?:boolean;compoundColor?:string}
const shifts:Record<ComponentId,[number,number,number]>={
 'front-wing':[0,.35,2.2],fl:[1.8,.2,.6],fr:[-1.8,.2,.6],
 cockpit:[0,1.3,0],floor:[0,0,0],'power-unit':[0,2.8,-.5],
 rl:[1.8,.2,-.6],rr:[-1.8,.2,-.6],'rear-wing':[0,1,-2.2],
}

/** Source geometry already contains wheel camber; retain that axle in car space. */
export function prepareWheel(group:THREE.Group){
 const surfaces=group.children.filter((child):child is THREE.Mesh=>child instanceof THREE.Mesh&&!(child.material instanceof THREE.MeshBasicMaterial))
 const disc=surfaces.find(mesh=>mesh.name.includes('discs'))
 const bounds=new THREE.Box3()
 for(const mesh of surfaces)bounds.union(mesh.geometry.boundingBox!)
 const center=(disc?.geometry.boundingBox??bounds).getCenter(new THREE.Vector3())
 const axis=new THREE.Vector3(1,0,0)
 if(disc){
  const positions=disc.geometry.getAttribute('position'),index=disc.geometry.index
  const a=new THREE.Vector3(),b=new THREE.Vector3(),c=new THREE.Vector3()
  let area=0
  for(let i=0;i<(index?.count??positions.count);i+=3){
   a.fromBufferAttribute(positions,index?index.getX(i):i)
   b.fromBufferAttribute(positions,index?index.getX(i+1):i+1).sub(a)
   c.fromBufferAttribute(positions,index?index.getX(i+2):i+2).sub(a)
   b.cross(c)
   if(b.lengthSq()>area){area=b.lengthSq();axis.copy(b).normalize()}
  }
  // Both sides roll forward with the same signed angular velocity.
  if(axis.x<0)axis.negate()
 }
 let radius=0
 let outerFace=0
 const outward=axis.clone().multiplyScalar(center.x<0?-1:1)
 const p=new THREE.Vector3()
 for(const mesh of surfaces){
  const positions=mesh.geometry.getAttribute('position'),index=mesh.geometry.index
  for(let i=0;i<(index?.count??positions.count);i++){
   p.fromBufferAttribute(positions,index?index.getX(i):i).sub(center)
   outerFace=Math.max(outerFace,p.dot(outward))
   radius=Math.max(radius,p.addScaledVector(axis,-p.dot(axis)).length())
  }
 }
 group.userData.origin=center
 group.userData.axis=axis
 group.userData.radius=radius
 group.userData.angle=0
 for(const mesh of surfaces){
  const material=mesh.material as THREE.MeshStandardMaterial
  material.userData.wheelCenter=center
  material.userData.wheelAxis=axis
  material.userData.wheelHalfWidth=bounds.getSize(new THREE.Vector3()).x/2
 }
 for(const child of group.children)child.position.sub(center)
 group.position.copy(center)
 // Attach a compound stripe to the cambered wheel so it follows rotation,
 // component isolation and the exploded assembly.
 const stripe=new THREE.Mesh(
  new THREE.RingGeometry(radius*.80,radius*.87,64),
  new THREE.MeshBasicMaterial({toneMapped:false}),
 )
 stripe.position.copy(outward).multiplyScalar(outerFace+.003)
 stripe.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),outward)
 stripe.visible=false
 group.add(stripe)
 return stripe
}

export function advanceWheel(group:THREE.Group,speed:number,dt:number){
 if(!Number.isFinite(speed)||!Number.isFinite(dt)||!group.userData.radius)return
 group.userData.angle=(group.userData.angle+Math.max(0,speed)/3.6/group.userData.radius*Math.max(0,dt))%(Math.PI*2)
 group.quaternion.setFromAxisAngle(group.userData.axis,group.userData.angle)
}

export class W17Scene {
 private renderer:THREE.WebGLRenderer
 private environment:THREE.WebGLRenderTarget
 private scene=new THREE.Scene()
 private camera=new THREE.PerspectiveCamera(37,1,.05,100)
 private controls:OrbitControls
 private car=new THREE.Group()
 private airflow=new AeroFlow()
 private realism=new SurfaceRealism()
 private groups=new Map<ComponentId,THREE.Group>()
 private materials:THREE.MeshStandardMaterial[]=[]
 private compoundStripes:THREE.Mesh<THREE.RingGeometry,THREE.MeshBasicMaterial>[]=[]
 private wires:THREE.Mesh<THREE.BufferGeometry,THREE.MeshBasicMaterial>[]=[]
 private outlines:THREE.Mesh<THREE.BufferGeometry,THREE.MeshBasicMaterial>[]=[]
 private observer:ResizeObserver
 private disposed=false
 private frame=0
 private state:ViewState
 private start:[number,number]|null=null
 private ray=new THREE.Raycaster()
 private clock=new THREE.Clock()
 private down=(event:PointerEvent)=>{this.start=[event.clientX,event.clientY]}
 private up=(event:PointerEvent)=>{
  const start=this.start
  this.start=null
  if(event.button!==0||!start||Math.hypot(event.clientX-start[0],event.clientY-start[1])>5)return
  const rect=this.renderer.domElement.getBoundingClientRect()
  this.ray.setFromCamera(new THREE.Vector2((event.clientX-rect.left)/rect.width*2-1,-(event.clientY-rect.top)/rect.height*2+1),this.camera)
  const hit=this.ray.intersectObjects(this.car.children,true).find(h=>h.object.visible&&h.object.parent?.visible&&h.object instanceof THREE.Mesh&&!(h.object.material instanceof THREE.MeshBasicMaterial))
  const part=hit?.object.userData.part as ComponentId|undefined
  if(part&&part!==this.state.selected)this.onSelect(part)
  else this.onClear?.()
 }
 constructor(host:HTMLDivElement,state:ViewState,private onSelect:(part:ComponentId)=>void,onStatus:(message:string)=>void,private onClear?:()=>void){
  this.state=state
  this.renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance'})
  this.renderer.setPixelRatio(Math.min(window.devicePixelRatio,2))
  this.renderer.outputColorSpace=THREE.SRGBColorSpace
  this.renderer.toneMapping=THREE.ACESFilmicToneMapping
  this.renderer.toneMappingExposure=.95
  this.renderer.shadowMap.enabled=true
  this.renderer.shadowMap.type=THREE.PCFSoftShadowMap
  const pmrem=new THREE.PMREMGenerator(this.renderer),room=new RoomEnvironment()
  this.environment=pmrem.fromScene(room,.04);this.scene.environment=this.environment.texture
  room.dispose();pmrem.dispose()
  this.renderer.domElement.setAttribute('aria-label','Mercedes W17 interactive 3D model. Drag to orbit, scroll to zoom, or use the view controls and component index.')
  this.renderer.domElement.setAttribute('role','img')
  host.appendChild(this.renderer.domElement)
  this.scene.add(new THREE.HemisphereLight('#f2f5ff','#303039',1.5))
  for(const [x,y,z,power] of [[4,7,4,3.5],[-4,4,-3,2],[0,2,-6,1.5]]){
   const light=new THREE.DirectionalLight('#ffffff',power);light.position.set(x,y,z);this.scene.add(light)
   if(x===4){light.castShadow=true;light.shadow.mapSize.set(2048,2048);light.shadow.camera.left=-5;light.shadow.camera.right=5;light.shadow.camera.top=5;light.shadow.camera.bottom=-5;light.shadow.normalBias=.025;light.shadow.bias=-.0002}
  }
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(40,40),new THREE.ShadowMaterial({color:'#00080f',opacity:.48}))
  floor.rotation.x=-Math.PI/2;floor.position.y=-.025;floor.receiveShadow=true;this.scene.add(floor)
  const rim=new THREE.DirectionalLight('#d4efef',1.4);rim.position.set(-3,2,-4);this.scene.add(rim)
  this.scene.add(this.car,this.airflow.group,this.realism.effects)
  this.controls=new OrbitControls(this.camera,this.renderer.domElement)
  this.controls.enableDamping=false
  this.controls.minDistance=3;this.controls.maxDistance=18
  this.controls.maxPolarAngle=Math.PI*.51
  this.controls.autoRotateSpeed=.7
  this.controls.addEventListener('change',this.render)
  this.home()
  this.observer=new ResizeObserver(()=>{const {width,height}=host.getBoundingClientRect();if(!width||!height)return;this.camera.aspect=width/height;this.camera.updateProjectionMatrix();this.renderer.setSize(width,height,false);this.fit();this.render()})
  this.observer.observe(host)
  this.renderer.domElement.addEventListener('pointerdown',this.down)
  this.renderer.domElement.addEventListener('pointerup',this.up)
  new GLTFLoader().load('/models/mercedes-w17.glb',gltf=>{
   if(this.disposed){this.disposeObject(gltf.scene);return}
   gltf.scene.updateMatrixWorld(true)
   gltf.scene.traverse(object=>{
    if(!(object instanceof THREE.Mesh))return
    const part=object.parent?.name as ComponentId
    if(!(part in shifts))throw new Error(`Unmapped W17 region: ${part}`)
    let group=this.groups.get(part)
    if(!group){group=new THREE.Group();group.name=part;this.groups.set(part,group);this.car.add(group)}
    const geometry=object.geometry.clone().applyMatrix4(object.matrixWorld)
    // Display regions share the source vertex buffer; only indexed vertices
    // belong to this region. Bounds must exclude the other assemblies.
    const positions=geometry.getAttribute('position'),index=geometry.index,p=new THREE.Vector3()
    geometry.boundingBox=new THREE.Box3()
    for(let i=0;i<(index?.count??positions.count);i++){
     p.fromBufferAttribute(positions,index?index.getX(i):i)
     geometry.boundingBox.expandByPoint(p)
    }
    geometry.boundingSphere=geometry.boundingBox.getBoundingSphere(new THREE.Sphere())
    const original=object.material as THREE.MeshStandardMaterial
    const material=original.clone();material.envMapIntensity=.8
    this.realism.finish(material,original.name)
    for(const texture of Object.values(material))if(texture instanceof THREE.Texture)texture.anisotropy=Math.min(16,this.renderer.capabilities.getMaxAnisotropy())
    material.userData={part,color:material.color.clone(),opacity:material.opacity,transparent:material.transparent,depthWrite:material.depthWrite,emissive:material.emissive.clone(),intensity:material.emissiveIntensity}
    this.materials.push(material)
    const mesh=new THREE.Mesh(geometry,material);mesh.castShadow=true;mesh.receiveShadow=true;mesh.name=object.name;mesh.userData.part=part;group.add(mesh)
    const wire=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({color:'#d9e8ed',wireframe:true,transparent:true,opacity:.45,depthWrite:false,side:THREE.FrontSide}))
    wire.userData.part=part;wire.visible=false;wire.renderOrder=2;group.add(wire);this.wires.push(wire)
    // An expanded back-face shell draws only the silhouette, preserving
    // the original surface, texture and X-ray transparency.
    const outlineMaterial=new THREE.MeshBasicMaterial({color:'#ffcc66',side:THREE.BackSide,depthWrite:false,toneMapped:false})
    outlineMaterial.onBeforeCompile=shader=>{
     shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\ntransformed += objectNormal * 0.008;')
    }
    const outline=new THREE.Mesh(geometry,outlineMaterial)
    outline.userData.part=part;outline.visible=false;outline.renderOrder=1
    group.add(outline);this.outlines.push(outline)
   })
   for(const part of ['fl','fr','rl','rr'] as ComponentId[]){
    const group=this.groups.get(part)
    if(!group)continue
    this.compoundStripes.push(prepareWheel(group))
   }
   this.realism.attach(this.groups)
   // Clones share textures; release only unused source geometry and materials here.
   gltf.scene.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();(o.material as THREE.Material).dispose()}})
   const bounds=new THREE.Box3().setFromObject(this.car)
   this.car.position.y=-bounds.min.y
   this.home();this.setState(this.state);onStatus('ready')
  },event=>{if(!this.disposed&&event.total)onStatus(`Loading Mercedes W17 · ${Math.round(event.loaded/event.total*100)}%`)},()=>{if(!this.disposed)onStatus('Model could not load. Check the local asset and reload the page.')})
 }
 private render=()=>{if(!this.disposed){this.realism.effects.position.copy(this.car.position);this.realism.render(this.renderer,this.scene,this.camera)}}
 private tick=()=>{
  this.frame=0
  if(this.disposed)return
  const dt=Math.min(this.clock.getDelta(),.05)
  if(this.state.rotate)this.controls.update(dt)
  if(this.state.aero.enabled&&!this.state.aero.paused)this.airflow.update(dt)
  this.realism.update(dt,this.wheelsRunning()||(this.state.aero.enabled&&!this.state.aero.paused))
  if(this.wheelsRunning()){
   const speed=this.state.wheelMotion?.speed??this.state.aero.speed
   for(const group of this.groups.values())if(group.userData.radius){
    advanceWheel(group,speed,dt)
   }
  }
  this.render()
  if(this.state.rotate||(this.state.aero.enabled&&!this.state.aero.paused)||this.wheelsRunning())this.frame=requestAnimationFrame(this.tick)
 }
 private wheelsRunning(){
  const motion=this.state.wheelMotion
  return motion?!motion.paused&&motion.speed>0:this.state.aero.enabled&&!this.state.aero.paused&&this.state.aero.speed>0
 }
 setState(state:ViewState){
  const layoutChanged=state.explode!==this.state.explode||state.isolate!==this.state.isolate||(state.isolate&&state.selected!==this.state.selected)
  this.state=state
  for(const stripe of this.compoundStripes){
   stripe.visible=!!state.compoundColor
   if(state.compoundColor)stripe.material.color.set(state.compoundColor)
  }
  this.airflow.configure(state.aero)
  this.realism.configure(!state.wireframe&&!state.xray&&!state.isolate,state.wheelMotion?.speed??(state.aero.enabled?state.aero.speed:0),state.surfaceWear)
  for(const [part,group] of this.groups){group.position.fromArray(shifts[part]).multiplyScalar(state.explode);if(group.userData.origin)group.position.add(group.userData.origin);group.visible=!state.isolate||!state.selected||part===state.selected}
  for(const m of this.materials){
   m.wireframe=false
   m.color.copy(state.wireframe&&state.wireOnly?new THREE.Color('#07111b'):m.userData.color)
   m.polygonOffset=state.wireframe;m.polygonOffsetFactor=1;m.polygonOffsetUnits=1
   m.transparent=state.xray||m.userData.transparent
   m.opacity=state.xray?.18:m.userData.opacity
   m.depthWrite=state.xray?false:m.userData.depthWrite
   m.emissive.copy(m.userData.emissive)
   m.emissiveIntensity=m.userData.intensity
   m.needsUpdate=true
  }
  for(const wire of this.wires){
   const active=wire.userData.part===state.selected
   wire.visible=state.wireframe
   wire.material.color.set(active?'#ffcc66':state.wireColor??'#d9e8ed')
   wire.material.opacity=state.wireOpacity??.45
   wire.material.depthTest=true
   wire.renderOrder=2
  }
  for(const outline of this.outlines)outline.visible=outline.userData.part===state.selected
  if(layoutChanged)this.fit()
  this.controls.autoRotate=state.rotate
  const animate=state.rotate||(state.aero.enabled&&!state.aero.paused)||this.wheelsRunning()
  if(animate&&!this.frame){this.clock.getDelta();this.frame=requestAnimationFrame(this.tick)}
  if(!animate&&this.frame){cancelAnimationFrame(this.frame);this.frame=0}
  this.render()
 }
 async exportImage(height:1080|2160){
  const size=this.renderer.getSize(new THREE.Vector2()),ratio=this.renderer.getPixelRatio(),aspect=this.camera.aspect
  const width=height*16/9
  const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height
  try{
   this.renderer.setPixelRatio(1);this.renderer.setSize(width,height,false)
   this.camera.aspect=16/9;this.camera.updateProjectionMatrix();this.render()
   const ctx=canvas.getContext('2d')!
   ctx.fillStyle='#08121d';ctx.fillRect(0,0,width,height);ctx.drawImage(this.renderer.domElement,0,0)
   ctx.fillStyle='#b8d7de';ctx.font=`${height/60}px sans-serif`
   ctx.fillText(this.state.aero.enabled?`W17 AERO LAB · Illustrative flow / not solved CFD · ${this.state.aero.speed} km/h · yaw ${this.state.aero.yaw}°`:'MERCEDES W17 / 2026 · Community geometry · Historical twin replay',width*.025,height*.95)
   ctx.font=`${height/90}px sans-serif`
   ctx.fillText('2026 Mercedes W17 by Dave Love SketchFab · CC BY 4.0 · Adapted display regions / PITWALL',width*.025,height*.975)
  }finally{
   this.renderer.setPixelRatio(ratio);this.renderer.setSize(size.x,size.y,false)
   this.camera.aspect=aspect;this.camera.updateProjectionMatrix();this.render()
  }
  const blob=await new Promise<Blob|null>(resolve=>canvas.toBlob(resolve,'image/png'))
  if(!blob)throw new Error('Image export failed')
  return {url:URL.createObjectURL(blob),width,height}

 }
 private fit(){
  if(!this.materials.length)return
  this.car.updateMatrixWorld(true)
  const bounds=new THREE.Box3()
  this.car.traverse(object=>{
   if(object instanceof THREE.Mesh&&object.visible&&object.parent?.visible&&!(object.material instanceof THREE.MeshBasicMaterial)){
    bounds.union(object.geometry.boundingBox!.clone().applyMatrix4(object.matrixWorld))
   }
  })
  if(bounds.isEmpty())return
  const center=bounds.getCenter(new THREE.Vector3())
  const direction=this.camera.position.clone().sub(this.controls.target).normalize(),right=new THREE.Vector3().crossVectors(this.camera.up,direction).normalize(),up=new THREE.Vector3().crossVectors(direction,right)
  const tan=Math.tan(THREE.MathUtils.degToRad(this.camera.fov/2));let distance=3
  // Fit the rendered vertices, excluding the empty corners of bounding boxes.
  this.car.updateMatrixWorld(true)
  this.car.traverse(object=>{
   if(!(object instanceof THREE.Mesh)||!object.visible||!object.parent?.visible||object.material instanceof THREE.MeshBasicMaterial)return
   const positions=object.geometry.getAttribute('position'),index=object.geometry.index,p=new THREE.Vector3()
   for(let i=0;i<(index?.count??positions.count);i++){
    p.fromBufferAttribute(positions,index?index.getX(i):i).applyMatrix4(object.matrixWorld).sub(center)
    distance=Math.max(distance,Math.abs(p.dot(right))/(tan*this.camera.aspect)+p.dot(direction),Math.abs(p.dot(up))/tan+p.dot(direction))
   }
  })
  this.controls.target.copy(center);this.camera.position.copy(center).addScaledVector(direction,distance*1.05);this.controls.update()
 }
 home(){this.camera.position.set(7,3.2,7);this.controls.target.set(0,.5,0);this.fit();this.controls.update();this.render()}
 preset(view:'top'|'front'|'side'){
  this.controls.target.set(0,.45,0)
  const position:[number,number,number]=view==='top'?[0,12,.01]:view==='front'?[0,1,10]:[12,1.1,0]
  this.camera.position.set(...position);this.fit();this.controls.update();this.render()
 }
 zoom(factor:number){const offset=this.camera.position.clone().sub(this.controls.target);offset.multiplyScalar(factor).clampLength(3,18);this.camera.position.copy(this.controls.target).add(offset);this.controls.update();this.render()}
 turn(angle:number){const offset=this.camera.position.clone().sub(this.controls.target).applyAxisAngle(new THREE.Vector3(0,1,0),angle);this.camera.position.copy(this.controls.target).add(offset);this.controls.update();this.render()}
 private disposeObject(object:THREE.Object3D){
  const textures=new Set<THREE.Texture>()
  object.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();const mats=Array.isArray(o.material)?o.material:[o.material];for(const m of mats){for(const value of Object.values(m))if(value instanceof THREE.Texture)textures.add(value);m.dispose()}}})
  textures.forEach(t=>t.dispose())
 }
 dispose(){this.disposed=true;cancelAnimationFrame(this.frame);this.observer.disconnect();this.controls.dispose();this.renderer.domElement.removeEventListener('pointerdown',this.down);this.renderer.domElement.removeEventListener('pointerup',this.up);this.airflow.dispose();this.realism.dispose();this.disposeObject(this.scene);this.environment.dispose();this.renderer.dispose();this.renderer.domElement.remove()}
}

