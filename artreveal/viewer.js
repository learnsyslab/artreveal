// Part viewer of the demo: drag a part to move it on its joint (window.artView, window.artOpenAll).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

let V = null;   // the viewer: renderer, scene, camera, controls, parts

function init(el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(el.clientWidth, el.clientHeight);
  renderer.setClearColor(0xffffff);
  el.innerHTML = '';
  el.appendChild(renderer.domElement);
  const tip = document.createElement('div');
  tip.style.cssText = 'position:absolute;pointer-events:none;padding:2px 8px;border-radius:4px;font:13px sans-serif;' +
    'background:rgba(20,20,20,.75);color:#fff;display:none';
  if (getComputedStyle(el).position === 'static') el.style.position = 'relative';   // anchor the tooltip
  el.appendChild(tip);
  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  const camera = new THREE.PerspectiveCamera(35, el.clientWidth / el.clientHeight, 0.01, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  V = { el, renderer, scene, camera, controls, tip, parts: [], drag: null, hover: null };
  new ResizeObserver(() => {
    renderer.setSize(el.clientWidth, el.clientHeight);
    camera.aspect = el.clientWidth / el.clientHeight;
    camera.updateProjectionMatrix();
  }).observe(el);
  const dom = renderer.domElement;
  dom.addEventListener('pointerdown', down);
  dom.addEventListener('pointermove', move);
  dom.addEventListener('pointerup', up);
  dom.addEventListener('pointerleave', () => { setHover(null); });
  dom.addEventListener('dblclick', (e) => { const p = pick(e); if (p) { p.q = 0; pose(p); } else home(); });
  dom.addEventListener('wheel', (e) => e.preventDefault(), { passive: false });   // zoom the asset, not the page
  (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
}

function pose(p) {   // part transform at joint value p.q
  const m = new THREE.Matrix4();
  if (p.type === 'revolute' || p.type === 'continuous') {
    const o = p.origin;
    m.makeTranslation(o.x, o.y, o.z)
      .multiply(new THREE.Matrix4().makeRotationAxis(p.axis, p.q))
      .multiply(new THREE.Matrix4().makeTranslation(-o.x, -o.y, -o.z));
  } else if (p.type === 'prismatic') {
    m.makeTranslation(p.axis.x * p.q, p.axis.y * p.q, p.axis.z * p.q);
  }
  p.group.matrix.copy(m);
  p.group.matrixWorldNeedsUpdate = true;
}

function ndc(e) {
  const r = V.renderer.domElement.getBoundingClientRect();
  return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
}

function hit(e) {
  const ray = new THREE.Raycaster();
  ray.setFromCamera(ndc(e), V.camera);
  const h = ray.intersectObjects(V.parts.map((p) => p.group), true)[0];
  return h ? { part: V.parts.find((p) => p.meshes.has(h.object)), point: h.point } : null;
}

function pick(e) { const h = hit(e); return h && h.part.movable ? h.part : null; }

function screen(v) {   // world point -> pixels
  const s = v.clone().project(V.camera);
  const r = V.renderer.domElement.getBoundingClientRect();
  return new THREE.Vector2((s.x + 1) / 2 * r.width, (1 - s.y) / 2 * r.height);
}

function down(e) {
  const h = hit(e);
  if (!h || !h.part.movable) return;
  const p = h.part;
  // pixels the grabbed point moves per unit of q (radian or length): drag along it, opposite to close
  const P = h.point.clone();
  const v = p.type === 'prismatic' ? p.axis.clone()
    : new THREE.Vector3().crossVectors(p.axis, P.clone().sub(p.origin.clone().applyMatrix4(p.group.matrix)));
  const eps = 1e-3;
  const s = screen(P.clone().addScaledVector(v, eps)).sub(screen(P)).divideScalar(eps);
  if (s.lengthSq() < 1e-6) return;   // the motion points at the camera: orbit instead
  V.controls.enabled = false;
  V.drag = { p, q0: p.q, s, start: new THREE.Vector2(e.clientX, e.clientY) };
  V.renderer.domElement.setPointerCapture(e.pointerId);
}

function move(e) {
  if (V.drag) {
    const { p, q0, s, start } = V.drag;
    const d = new THREE.Vector2(e.clientX, e.clientY).sub(start);
    p.q = Math.min(Math.max(q0 + d.dot(s) / s.lengthSq(), p.lo), p.hi);
    pose(p);
    showTip(p, e);
    return;
  }
  const h = hit(e);
  setHover(h ? h.part : null, e);
}

function up(e) {
  if (!V.drag) return;
  V.drag = null;
  V.controls.enabled = true;
  V.renderer.domElement.releasePointerCapture(e.pointerId);
}

function showTip(p, e) {
  const r = V.renderer.domElement.getBoundingClientRect();
  const val = p.type === 'prismatic' ? `${(p.q / Math.max(p.hi, 1e-6) * 100).toFixed(0)} %`
    : `${(p.q * 180 / Math.PI).toFixed(0)}°`;
  V.tip.textContent = p.movable ? `${p.label} · ${p.type} · ${val}` : `${p.label} · fixed`;
  V.tip.style.left = `${e.clientX - r.left + 14}px`;
  V.tip.style.top = `${e.clientY - r.top + 10}px`;
  V.tip.style.display = 'block';
}

function setHover(p, e) {
  if (V.hover && V.hover !== p) V.hover.mats.forEach((m) => m.emissive && m.emissive.setRGB(0, 0, 0));
  V.hover = p;
  if (!p) { V.tip.style.display = 'none'; V.renderer.domElement.style.cursor = 'default'; return; }
  if (p.movable) p.mats.forEach((m) => m.emissive && m.emissive.setRGB(0.05, 0.04, 0.0));
  V.renderer.domElement.style.cursor = p.movable ? 'grab' : 'default';
  showTip(p, e);
}

window.artView = async function (data) {
  const el = document.getElementById('art-viewer');
  if (!el || !data || !data.parts) return;
  if (!V || V.el !== el) init(el);
  V.parts.forEach((p) => V.scene.remove(p.group));
  V.parts = [];
  const loader = new GLTFLoader();
  const box = new THREE.Box3();
  for (const d of data.parts) {
    const gltf = await loader.loadAsync(d.url);
    const group = new THREE.Group();
    group.matrixAutoUpdate = false;
    group.add(gltf.scene);
    const meshes = new Set(), mats = [];
    gltf.scene.traverse((o) => {
      if (o.isMesh) {
        o.material = o.material.clone();
        meshes.add(o);
        mats.push(o.material);
      }
    });
    const p = { ...d, group, meshes, mats, q: 0, origin: new THREE.Vector3(...d.origin),
      axis: new THREE.Vector3(...d.axis).normalize(), movable: d.type === 'revolute' || d.type === 'continuous' || d.type === 'prismatic' };
    p.lo = Math.min(d.lo, 0);
    p.hi = Math.max(d.hi, 0);
    V.scene.add(group);
    V.parts.push(p);
    box.expandByObject(gltf.scene);
  }
  const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2;
  V.home = { c, r };
  // zoom stays between just outside the asset and a few sizes away (and inside the clipping range)
  V.controls.minDistance = r * 1.2;
  V.controls.maxDistance = r * 5;
  V.controls.zoomSpeed = 0.6;
  V.camera.near = r / 50; V.camera.far = r * 30;
  home();
};

function home() {   // the starting view: front-left, slightly above
  if (!V || !V.home) return;
  const { c, r } = V.home;
  V.controls.target.copy(c);
  V.camera.position.copy(c).add(new THREE.Vector3(-0.9, 0.45, 1.6).normalize().multiplyScalar(r * 3.6));   // the bounding sphere fits the view with a margin
  V.camera.updateProjectionMatrix();
  V.controls.update();
}

window.artOpenAll = function (f) {
  if (!V) return;
  V.parts.filter((p) => p.movable).forEach((p) => { p.q = p.lo + f * (p.hi - p.lo); pose(p); });
};
