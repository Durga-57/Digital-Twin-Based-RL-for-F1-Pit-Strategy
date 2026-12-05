import * as THREE from 'three'

type WheelSource = { group: THREE.Group; heat: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>; piston: THREE.Mesh; damper: THREE.Group }

/** Illustrative surface/thermal effects, not inferred component sensor readings. */
export class SurfaceRealism {
 readonly effects = new THREE.Group()
 private time = { value: 0 }
 private heat = { value: 0 }
 private wear = { value: .22 }
 private sources: WheelSource[] = []
 private engine?: { group: THREE.Group; plume: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>; center: THREE.Vector3 }
 private target = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: true })
 private screenSize = new THREE.Vector2()
 private active = false

 constructor() { this.effects.name = 'Illustrative heat and mechanical detail' }

 finish(material: THREE.MeshStandardMaterial, name: string) {
  const tread = name.includes('tread'), sidewall = name.includes('sidewall')
  const carbon = name.includes('carbon'), hub = name.includes('wheel_hub'), disc = name.includes('discs')
  if (tread || sidewall) { material.roughness = tread ? .94 : .82; material.metalness = 0 }
  if (hub) { material.roughness = .34; material.metalness = .82 }
  if (disc) { material.roughness = .76; material.metalness = .22 }
  if (carbon) { material.roughness = .48; material.metalness = .18 }
  if (name.includes('chrome')) { material.roughness = .18; material.metalness = .96 }
  if (!tread && !carbon && !disc && !hub) return
  const type = tread ? 'tread' : carbon ? 'carbon' : disc ? 'disc' : 'hub'
  material.customProgramCacheKey = () => `surface-realism-${type}-1`
  material.onBeforeCompile = shader => {
   shader.uniforms.uSurfaceHeat = this.heat
   shader.uniforms.uSurfaceWear = this.wear
   shader.uniforms.uTyreCenter = { value: material.userData.wheelCenter ?? new THREE.Vector3() }
   shader.uniforms.uTyreAxis = { value: material.userData.wheelAxis ?? new THREE.Vector3(1,0,0) }
   shader.uniforms.uTyreHalfWidth = { value: material.userData.wheelHalfWidth ?? .18 }
   shader.vertexShader = 'varying vec3 vSurfacePosition;\n' + shader.vertexShader
   shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvSurfacePosition = position;')
   shader.fragmentShader = `varying vec3 vSurfacePosition;
uniform float uSurfaceHeat;
uniform float uSurfaceWear;
uniform vec3 uTyreCenter;
uniform vec3 uTyreAxis;
uniform float uTyreHalfWidth;
float surfaceHash(vec3 p) { return fract(sin(dot(p, vec3(127.1,311.7,74.7))) * 43758.5453); }
` + shader.fragmentShader
   const grain = type === 'tread' ? `
    float grain = surfaceHash(floor(vSurfacePosition * 2300.0));
    vec3 tyreLocal = vSurfacePosition-uTyreCenter;
    float axial = dot(tyreLocal,uTyreAxis);
    float scuff = pow(0.5 + 0.5 * sin(axial * 1150.0 + sin(atan(tyreLocal.y,tyreLocal.z) * 18.0) * 2.0), 9.0);
    float patches = smoothstep(0.62,0.92,surfaceHash(floor(vSurfacePosition * 32.0)));
    float hotBand = 1.0-smoothstep(0.25,0.95,abs(axial)/uTyreHalfWidth);
    diffuseColor.rgb *= 0.88 + grain * 0.20;
    diffuseColor.rgb += vec3(0.042,0.039,0.035) * uSurfaceWear * (scuff + patches * 0.5);
    diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.18,1.04,0.91), uSurfaceHeat * hotBand * 0.35);
   ` : type === 'carbon' ? `
    float weave = sin(vSurfacePosition.x * 1700.0) * sin(vSurfacePosition.z * 1700.0);
    diffuseColor.rgb *= 0.96 + 0.04 * weave;
   ` : type === 'hub' ? `
    float brushing = sin(vSurfacePosition.y * 2600.0 + vSurfacePosition.z * 500.0);
    diffuseColor.rgb *= 0.97 + 0.03 * brushing;
   ` : `
    float rotorGrain = surfaceHash(floor(vSurfacePosition * 1800.0));
    diffuseColor.rgb *= 0.90 + rotorGrain * 0.12;
   `
   shader.fragmentShader = shader.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\n' + grain)
   if (tread) shader.fragmentShader = shader.fragmentShader.replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = clamp(roughnessFactor - uSurfaceWear * scuff * 0.16, 0.72, 1.0);')
   if (disc) shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += vec3(0.12,0.022,0.003) * uSurfaceHeat * uSurfaceHeat;')
  }
 }

 private plume(width: number, height: number) {
  const material = new THREE.ShaderMaterial({
   transparent: true, depthWrite: false, side: THREE.DoubleSide,
   uniforms: { uScene: { value: this.target.texture }, uResolution: { value: this.screenSize }, uTime: this.time, uHeat: this.heat },
   vertexShader: `varying vec2 vUv;
void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
   fragmentShader: `uniform sampler2D uScene;
uniform vec2 uResolution;
uniform float uTime;
uniform float uHeat;
varying vec2 vUv;
void main() {
 vec2 q = vUv * 2.0 - 1.0;
 float envelope = (1.0-smoothstep(0.2,1.0,length(q))) * sin(vUv.y * 3.14159265);
 vec2 uv = gl_FragCoord.xy / uResolution;
 vec2 waves = vec2(sin(vUv.y*29.0-uTime*6.0+sin(vUv.x*17.0)),cos(vUv.x*23.0+vUv.y*13.0-uTime*4.0));
 vec2 offset = waves * (1.4 / uResolution) * envelope * uHeat;
 vec3 color = texture2D(uScene,clamp(uv+offset,vec2(0.001),vec2(0.999))).rgb;
 gl_FragColor = vec4(color, envelope * uHeat * 0.48);
 #include <tonemapping_fragment>
 #include <colorspace_fragment>
}`,
  })
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width,height),material)
  mesh.renderOrder = 5
  mesh.raycast = () => {}
  this.effects.add(mesh)
  return mesh
 }

 attach(groups: Map<string, THREE.Group>) {
  for (const part of ['fl','fr','rl','rr']) {
   const group = groups.get(part)
   if (!group) continue
   const heat = this.plume(.38,.52)
   const damper = new THREE.Group()
   const body = new THREE.Mesh(new THREE.CylinderGeometry(.018,.018,.13,12), new THREE.MeshStandardMaterial({ color:'#30383d',metalness:.65,roughness:.45 }))
   const piston = new THREE.Mesh(new THREE.CylinderGeometry(.008,.008,.15,12), new THREE.MeshStandardMaterial({ color:'#a6b1b7',metalness:.92,roughness:.2 }))
   piston.position.y = .085
   const points: THREE.Vector3[] = []
   for (let i=0;i<=120;i++) { const t=i/120; points.push(new THREE.Vector3(Math.cos(t*Math.PI*14)*.026,t*.12-.06,Math.sin(t*Math.PI*14)*.026)) }
   const spring = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points),120,.003,5,false), new THREE.MeshStandardMaterial({color:'#626970',metalness:.8,roughness:.3}))
   damper.add(body,piston,spring)
   damper.rotation.z = Math.sign(group.userData.origin.x)*-.6
   damper.traverse(o=>{o.raycast=()=>{}})
   this.effects.add(damper)
   this.sources.push({group,heat,piston,damper})
  }
  const group = groups.get('power-unit')
  if (group) {
   const bounds = new THREE.Box3()
   for(const child of group.children) if(child instanceof THREE.Mesh && child.material instanceof THREE.MeshStandardMaterial) bounds.union(child.geometry.boundingBox!)
   if(!bounds.isEmpty()) { const center = bounds.getCenter(new THREE.Vector3()); center.y=bounds.max.y+.2; this.engine={group,plume:this.plume(.6,.7),center} }
  }
 }

 configure(normalView: boolean, speed: number, wear?: number) {
  this.active = normalView
  if(wear !== undefined && Number.isFinite(wear)) this.wear.value = THREE.MathUtils.clamp(wear,0,1)
  // Speed provides an illustrative load proxy; no measured thermal inputs exist here.
  this.heat.value = THREE.MathUtils.clamp(speed/280,0,.9)
 }

 update(dt: number, running: boolean) { if(running) this.time.value += dt }

 render(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera) {
  let visible = false
  for (const source of this.sources) {
   source.heat.visible = this.active && source.group.visible && this.heat.value > .05
   source.damper.visible = this.active && source.group.visible && source.group.position.distanceTo(source.group.userData.origin)<.01
   const mount: THREE.Vector3 = source.group.userData.origin
   source.heat.position.copy(source.group.position).add(new THREE.Vector3(-Math.sign(mount.x)*.09,.28,0))
   source.damper.position.set(mount.x*.66,mount.y+.11,mount.z)
   source.piston.position.y = .085 + Math.sin(this.time.value*17+mount.z)*.0015*this.heat.value
   visible ||= source.heat.visible
   source.heat.quaternion.copy(camera.quaternion)
  }
  if(this.engine) {
   this.engine.plume.visible = this.active && this.engine.group.visible && this.heat.value>.05
   this.engine.plume.position.copy(this.engine.center).add(this.engine.group.position)
   this.engine.plume.quaternion.copy(camera.quaternion)
   visible ||= this.engine.plume.visible
  }
  if(!visible) { renderer.render(scene,camera); return }
  renderer.getDrawingBufferSize(this.screenSize)
  if(this.target.width!==this.screenSize.x||this.target.height!==this.screenSize.y)this.target.setSize(this.screenSize.x,this.screenSize.y)
  const plumes = this.sources.map(s=>s.heat)
  if(this.engine)plumes.push(this.engine.plume)
  const visibility = plumes.map(p=>p.visible)
  const previousTarget = renderer.getRenderTarget()
  const toneMapping = renderer.toneMapping
  try {
   plumes.forEach(p=>{p.visible=false})
   renderer.setRenderTarget(this.target)
   renderer.toneMapping = THREE.NoToneMapping
   renderer.render(scene,camera)
  } finally {
   renderer.setRenderTarget(previousTarget)
   renderer.toneMapping = toneMapping
   plumes.forEach((p,i)=>{p.visible=visibility[i]})
  }
  renderer.render(scene,camera)
 }

 dispose() { this.target.dispose() }
}
