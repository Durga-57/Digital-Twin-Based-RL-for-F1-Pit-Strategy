import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import * as THREE from 'three'

const source = readFileSync(new URL('../workstation/W17Scene.ts', import.meta.url), 'utf8')
const realismSource = readFileSync(new URL('../workstation/SurfaceRealism.ts', import.meta.url), 'utf8')
const realismCompiled = ts.transpileModule(realismSource, { compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext } }).outputText.replace("from 'three'", `from '${import.meta.resolve('three')}'`)
const realismUrl = `data:text/javascript;base64,${Buffer.from(realismCompiled).toString('base64')}`
const { SurfaceRealism } = await import(realismUrl)
let compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext } }).outputText
compiled = compiled.replace(/from '([^']+)'/g, (_, name) => name === './AeroFlow'
  ? "from 'data:text/javascript,export class AeroFlow {}'"
  : `from '${name === './SurfaceRealism' ? realismUrl : import.meta.resolve(name)}'`)
const { W17Scene, prepareWheel, advanceWheel } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`)
const base = { selected: 'fl', wireframe: false, xray: false, isolate: false, explode: 0, rotate: false,
  aero: { enabled: true, paused: false, speed: 120 } }
const material = new THREE.MeshStandardMaterial({ color: '#222222' })
material.userData = { part: 'fl', color: material.color.clone(), opacity: 1, transparent: false,
  depthWrite: true, emissive: material.emissive.clone(), intensity: material.emissiveIntensity }
const wire = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial())
wire.userData.part = 'fl'
const outline = wire.clone()
const wheel = new THREE.Group()
wheel.userData.origin = new THREE.Vector3(1, .35, 2)
wheel.userData.radius = .35
const scene = Object.assign(Object.create(W17Scene.prototype), {
  state: base, groups: new Map([['fl', wheel]]), materials: [material], wires: [wire], outlines: [outline], compoundStripes: [],
  airflow: { configure() {} }, realism: { configure() {} }, controls: {}, frame: 1, render() {}, fit() {},
})
scene.setState(base)
assert.equal(wire.visible, false, 'Selection must not enable dense wireframe')
assert.equal(outline.visible, true)
assert.equal(material.emissive.getHex(), 0, 'Selection preserves original emissive')
scene.setState({ ...base, xray: true })
assert.equal(material.opacity, .18, 'Selection preserves X-ray transparency')
assert.equal(scene.wheelsRunning(), true)
assert.equal(W17Scene.prototype.wheelsRunning.call({ state: { ...base, aero: { ...base.aero, paused: true } } }), false)
assert.equal(W17Scene.prototype.wheelsRunning.call({ state: { ...base, wheelMotion: { speed: 0, paused: false } } }), false)
assert.equal(W17Scene.prototype.wheelsRunning.call({ state: { ...base, aero: { ...base.aero, enabled: false }, wheelMotion: { speed: 100, paused: false } } }), true)
scene.setState({ ...base, explode: 1, selected: null })
assert.deepEqual(wheel.position.toArray(), [2.8, .55, 2.6], 'Explosion retains axle origin')
assert.equal(outline.visible, false)
console.log('Passed: material preservation, silhouette selection, wheel pause/speed controls, axle origin during explosion.')

// Exercise actual model vertices, including its baked front-wheel camber.
const glb = readFileSync(new URL('../public/models/mercedes-w17.glb', import.meta.url))
const jsonLength = glb.readUInt32LE(12)
const doc = JSON.parse(glb.subarray(20, 20 + jsonLength))
const binaryStart = 28 + jsonLength
function accessor(id) {
  const a = doc.accessors[id], v = doc.bufferViews[a.bufferView]
  const width = a.type === 'VEC3' ? 3 : 1
  const bytes = a.componentType === 5123 ? 2 : 4
  const data = a.componentType === 5126 ? new Float32Array(a.count * width) : new Uint32Array(a.count * width)
  for (let i = 0; i < a.count; i++) for (let k = 0; k < width; k++) {
    const offset = binaryStart + (v.byteOffset ?? 0) + (a.byteOffset ?? 0) + i * (v.byteStride ?? bytes * width) + k * bytes
    data[i * width + k] = a.componentType === 5126 ? glb.readFloatLE(offset) : bytes === 2 ? glb.readUInt16LE(offset) : glb.readUInt32LE(offset)
  }
  return new THREE.BufferAttribute(data, width)
}
const sourceTransform = new THREE.Matrix4().fromArray(doc.nodes[0].matrix)
for (const node of doc.nodes.filter(n => ['fl', 'fr', 'rl', 'rr'].includes(n.name))) {
  const group = new THREE.Group()
  for (const child of node.children) {
    const sourceMesh = doc.meshes[doc.nodes[child].mesh]
    for (const primitive of sourceMesh.primitives) {
      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', accessor(primitive.attributes.POSITION))
      geometry.setIndex(accessor(primitive.indices))
      geometry.applyMatrix4(sourceTransform)
      geometry.boundingBox = new THREE.Box3()
      const point = new THREE.Vector3(), positions = geometry.getAttribute('position')
      for (let i = 0; i < geometry.index.count; i++) geometry.boundingBox.expandByPoint(point.fromBufferAttribute(positions, geometry.index.getX(i)))
      const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial())
      mesh.name = sourceMesh.name
      group.add(mesh)
    }
  }
  const disc = group.children.find(mesh => mesh.name.includes('discs'))
  const axleCenter = disc.geometry.boundingBox.getCenter(new THREE.Vector3())
  const sample = disc.geometry.boundingBox.max.clone()
  prepareWheel(group)
  assert.ok(group.userData.origin.distanceTo(axleCenter) < 1e-8)
  if (node.name.startsWith('f')) assert.ok(Math.abs(group.userData.axis.y) > .04, 'Front axle must retain model camber')
  assert.ok(group.userData.radius > .34 && group.userData.radius < .37)
  const mount = group.position.clone(), axis = group.userData.axis
  const mesh = group.children[0]
  const initial = sample.clone().sub(axleCenter)
  const axialDistance = initial.dot(axis)
  const radialDistance = initial.clone().addScaledVector(axis, -axialDistance).length()
  for (let frame = 0; frame < 600; frame++) {
    advanceWheel(group, 180, 1 / 60)
    assert.ok(group.position.distanceTo(mount) < 1e-8, 'Wheel mounting position cannot drift')
    const rotated = initial.clone().applyQuaternion(group.quaternion)
    assert.ok(Math.abs(rotated.dot(axis) - axialDistance) < 1e-7, 'Rotation must stay in the axle plane')
    assert.ok(Math.abs(rotated.addScaledVector(axis, -rotated.dot(axis)).length() - radialDistance) < 1e-7)
    group.updateMatrixWorld(true)
    const worldCenter = axleCenter.clone().applyMatrix4(mesh.matrixWorld)
    assert.ok(worldCenter.distanceTo(mount) < 1e-7, 'Hub center must remain attached')
  }
  const before = group.quaternion.clone()
  advanceWheel(group, 0, 1 / 60)
  assert.ok(group.quaternion.angleTo(before) < 1e-7, 'Stationary tyre must not rotate')
  group.children.forEach(mesh => { mesh.geometry.dispose(); mesh.material.dispose() })
}
console.log('Passed: all four actual model axles, front camber, 600 frames without hub drift or radial wobble, zero-speed stability.')

const realism = new SurfaceRealism()
const tread = new THREE.MeshStandardMaterial()
realism.finish(tread, 'tread_medium.007')
assert.equal(tread.metalness, 0)
assert.ok(tread.roughness > .9)
const shader = { uniforms: {}, vertexShader: '#include <begin_vertex>', fragmentShader: '#include <color_fragment>\n#include <roughnessmap_fragment>' }
tread.onBeforeCompile(shader)
assert.ok(shader.fragmentShader.includes('scuff'))
assert.ok(shader.fragmentShader.includes('uSurfaceWear'))
realism.configure(true, 200, .6)
assert.equal(shader.uniforms.uSurfaceWear.value, .6)
assert.ok(shader.uniforms.uSurfaceHeat.value > 0)
const hub = new THREE.MeshStandardMaterial()
realism.finish(hub, 'mercedes_wheel_hub.007')
assert.ok(hub.metalness > .8 && hub.roughness < .4)
const camera = new THREE.PerspectiveCamera(), testScene = new THREE.Scene()
testScene.add(realism.effects)
const calls = [], renderer = { render() { calls.push('render') } }
realism.render(renderer,testScene,camera)
assert.equal(calls.length, 1, 'No heat sources uses a single render pass')
const heatWheel = new THREE.Group()
heatWheel.userData.origin = new THREE.Vector3(.78,.32,1.6)
heatWheel.position.copy(heatWheel.userData.origin)
realism.attach(new Map([['fl', heatWheel]]))
let renderTarget = null
const heatRenderer = {
 toneMapping: THREE.ACESFilmicToneMapping,
 getDrawingBufferSize(size) { return size.set(640,480) },
 getRenderTarget() { return renderTarget },
 setRenderTarget(value) { renderTarget=value },
 render() { calls.push(renderTarget ? 'heat-source' : 'display') },
}
realism.update(.1,true)
const phase = realism.time.value
realism.update(.1,false)
assert.equal(realism.time.value, phase, 'Pause freezes heat and damper motion')
calls.length = 0
realism.render(heatRenderer,testScene,camera)
assert.deepEqual(calls,['heat-source','display'])
assert.equal(renderTarget,null)
assert.equal(heatRenderer.toneMapping,THREE.ACESFilmicToneMapping)
assert.ok(heatWheel.position.distanceTo(heatWheel.userData.origin)<1e-9, 'Mechanical detail never moves the wheel mount')
realism.configure(false,200)
calls.length = 0
realism.render(heatRenderer,testScene,camera)
assert.deepEqual(calls,['display'], 'Inspection modes disable the extra heat pass')
realism.dispose()
realism.effects.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();o.material.dispose()}})
console.log('Passed: rubber/metal finishes, wear and heat shader inputs, render-target restoration, paused effects, stable wheel mounts and inspection modes.')
