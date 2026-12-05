import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import type { ComponentId } from './RaceCar'

export type ViewState={selected:ComponentId;wireframe:boolean;xray:boolean;isolate:boolean;explode:number;rotate:boolean}
const shifts:Record<ComponentId,[number,number,number]>={
 'front-wing':[0,.1,1.3],fl:[1.1,.15,.15],fr:[-1.1,.15,.15],
 cockpit:[0,.45,0],floor:[0,-.2,0],'power-unit':[0,1.1,-.3],
 rl:[1.1,.15,-.2],rr:[-1.1,.15,-.2],'rear-wing':[0,.6,-1.1],
}

export class SF26Scene {
 private renderer:THREE.WebGLRenderer
 private scene=new THREE.Scene()
 private camera=new THREE.PerspectiveCamera(37,1,.05,100)
 private controls:OrbitControls
 private car=new THREE.Group()
 private groups=new Map<ComponentId,THREE.Group>()
 private materials:THREE.MeshStandardMaterial[]=[]
 private observer:ResizeObserver
 private disposed=false
 private frame=0
 private state:ViewState
 private start:[number,number]|null=null
 private ray=new THREE.Raycaster()
 private clock=new THREE.Clock()
 private down=(event:PointerEvent)=>{this.start=[event.clientX,event.clientY]}
 private up=(event:PointerEvent)=>{
  if(!this.start||Math.hypot(event.clientX-this.start[0],event.clientY-this.start[1])>5)return
  this.start=null
  const rect=this.renderer.domElement.getBoundingClientRect()
  this.ray.setFromCamera(new THREE.Vector2((event.clientX-rect.left)/rect.width*2-1,-(event.clientY-rect.top)/rect.height*2+1),this.camera)
  const hit=this.ray.intersectObjects(this.car.children,true).find(h=>h.object.visible&&h.object.parent?.visible)
  const part=hit?.object.userData.part as ComponentId|undefined
  if(part)this.onSelect(part)
 }
 constructor(host:HTMLDivElement,state:ViewState,private onSelect:(part:ComponentId)=>void,onStatus:(message:string)=>void){
  this.state=state
  this.renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance'})
  this.renderer.setPixelRatio(Math.min(window.devicePixelRatio,1.6))
  this.renderer.outputColorSpace=THREE.SRGBColorSpace
  this.renderer.toneMapping=THREE.ACESFilmicToneMapping
  this.renderer.toneMappingExposure=1.35
  this.renderer.domElement.setAttribute('aria-label','Ferrari SF-26 interactive 3D model. Drag to orbit, scroll to zoom, or use the view controls and component index.')
  this.renderer.domElement.setAttribute('role','img')
  host.appendChild(this.renderer.domElement)
  this.scene.add(new THREE.HemisphereLight('#e9f4ff','#47505f',3))
  for(const [x,y,z,power] of [[4,7,4,5],[-4,4,-3,3],[0,2,-6,2]]){
   const light=new THREE.DirectionalLight('#ffffff',power);light.position.set(x,y,z);this.scene.add(light)
  }
  const grid=new THREE.GridHelper(16,32,'#30404c','#142431');grid.position.y=-.04;this.scene.add(grid)
  this.scene.add(this.car)
  this.controls=new OrbitControls(this.camera,this.renderer.domElement)
  this.controls.enableDamping=false
  this.controls.minDistance=3;this.controls.maxDistance=18
  this.controls.maxPolarAngle=Math.PI*.51
  this.controls.autoRotateSpeed=.7
  this.controls.addEventListener('change',this.render)
  this.home()
  this.observer=new ResizeObserver(()=>{const {width,height}=host.getBoundingClientRect();if(!width||!height)return;this.camera.aspect=width/height;this.camera.updateProjectionMatrix();this.renderer.setSize(width,height,false);this.render()})
  this.observer.observe(host)
  this.renderer.domElement.addEventListener('pointerdown',this.down)
  this.renderer.domElement.addEventListener('pointerup',this.up)
  new GLTFLoader().load('/models/ferrari-sf26.glb',gltf=>{
   if(this.disposed){this.disposeObject(gltf.scene);return}
   gltf.scene.updateMatrixWorld(true)
   gltf.scene.traverse(object=>{
    if(!(object instanceof THREE.Mesh))return
    const part=object.parent?.name as ComponentId
    if(!(part in shifts))throw new Error(`Unmapped SF-26 region: ${part}`)
    let group=this.groups.get(part)
    if(!group){group=new THREE.Group();group.name=part;this.groups.set(part,group);this.car.add(group)}
    const geometry=object.geometry.clone().applyMatrix4(object.matrixWorld)
    const original=object.material as THREE.MeshStandardMaterial
    const material=original.clone();material.envMapIntensity=.6
    material.userData={part,opacity:material.opacity,transparent:material.transparent,depthWrite:material.depthWrite,emissive:material.emissive.clone(),intensity:material.emissiveIntensity}
    this.materials.push(material)
    const mesh=new THREE.Mesh(geometry,material);mesh.name=object.name;mesh.userData.part=part;group.add(mesh)
   })
   // Clones share textures; release only unused source geometry and materials here.
   gltf.scene.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();(o.material as THREE.Material).dispose()}})
   const bounds=new THREE.Box3().setFromObject(this.car)
   this.car.position.y=-bounds.min.y
   this.setState(this.state);onStatus('ready')
  },event=>{if(!this.disposed&&event.total)onStatus(`Loading Ferrari SF-26 · ${Math.round(event.loaded/event.total*100)}%`)},()=>{if(!this.disposed)onStatus('Model could not load. Check the local asset and reload the page.')})
 }
 private render=()=>{if(!this.disposed)this.renderer.render(this.scene,this.camera)}
 private tick=()=>{if(this.disposed||!this.state.rotate)return;this.controls.update(Math.min(this.clock.getDelta(),.1));this.frame=requestAnimationFrame(this.tick)}
 setState(state:ViewState){
  const wasRotating=this.state.rotate
  this.state=state
  for(const [part,group] of this.groups){group.position.fromArray(shifts[part]).multiplyScalar(state.explode);group.visible=!state.isolate||part===state.selected}
  for(const m of this.materials){
   const active=m.userData.part===state.selected
   m.wireframe=state.wireframe
   m.transparent=state.xray||m.userData.transparent
   m.opacity=state.xray?.18:m.userData.opacity
   m.depthWrite=state.xray?false:m.userData.depthWrite
   m.emissive.copy(active?new THREE.Color('#876323'):m.userData.emissive)
   m.emissiveIntensity=active?.22:m.userData.intensity
   m.needsUpdate=true
  }
  this.controls.autoRotate=state.rotate
  if(state.rotate&&!wasRotating){this.clock.getDelta();this.tick()}
  if(!state.rotate&&wasRotating)cancelAnimationFrame(this.frame)
  this.render()
 }
 home(){this.camera.position.set(5.7,3.1,7.5);this.controls.target.set(0,.45,0);this.controls.update();this.render()}
 preset(view:'top'|'front'|'side'){
  this.controls.target.set(0,.45,0)
  const position:[number,number,number]=view==='top'?[0,12,.01]:view==='front'?[0,1,10]:[12,1.1,0]
  this.camera.position.set(...position);this.controls.update();this.render()
 }
 zoom(factor:number){const offset=this.camera.position.clone().sub(this.controls.target);offset.multiplyScalar(factor).clampLength(3,18);this.camera.position.copy(this.controls.target).add(offset);this.controls.update();this.render()}
 turn(angle:number){const offset=this.camera.position.clone().sub(this.controls.target).applyAxisAngle(new THREE.Vector3(0,1,0),angle);this.camera.position.copy(this.controls.target).add(offset);this.controls.update();this.render()}
 private disposeObject(object:THREE.Object3D){
  const textures=new Set<THREE.Texture>()
  object.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();const mats=Array.isArray(o.material)?o.material:[o.material];for(const m of mats){for(const value of Object.values(m))if(value instanceof THREE.Texture)textures.add(value);m.dispose()}}})
  textures.forEach(t=>t.dispose())
 }
 dispose(){this.disposed=true;cancelAnimationFrame(this.frame);this.observer.disconnect();this.controls.dispose();this.renderer.domElement.removeEventListener('pointerdown',this.down);this.renderer.domElement.removeEventListener('pointerup',this.up);this.disposeObject(this.scene);this.renderer.dispose();this.renderer.domElement.remove()}
}
