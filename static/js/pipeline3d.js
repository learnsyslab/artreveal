// Interactive 3D walkthrough of the ArtReveal pipeline on one wardrobe (data built by tools/build_pipeline3d.py).
// Source data frame is z up with the front towards -y. three.js is y up, so every point maps (x, y, z) -> (x, z, -y),
// which is also the frame of the part GLBs.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { smoothZoom } from './zoom.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';   // GLBs are meshopt-compressed (tools/compress_glbs.sh)

const BASE = 'static/pipeline3d/';
const VER = new URL(import.meta.url).searchParams.get('v') || '';   // cache-busting tag of the data, from the script URL
const url = (f) => BASE + f + (VER ? `?v=${VER}` : '');
const root = document.getElementById('p3d');
const canvasBox = root.querySelector('.p3d-canvas');
const ui = {
  steps: root.querySelector('.p3d-steps'),
  title: root.querySelector('.p3d-title'),
  kicker: root.querySelector('.p3d-kicker'),
  text: root.querySelector('.p3d-text'),
  detail: root.querySelector('.p3d-detail'),
  more: root.querySelector('.p3d-more'),
  controls: root.querySelector('.p3d-controls'),
  options: root.querySelector('.p3d-options'),
  optBtn: root.querySelector('.p3d-opt-btn'),
  legend: root.querySelector('.p3d-legend'),
  loading: root.querySelector('.p3d-loading'),
};
// display options of a step live in the card's Options menu, so only the main controls show under the card
const opt = (...els) => ui.options.append(...els);
// "More detail": the paper's explanation of the step unfolds under the caption, and stays open across steps
ui.more.addEventListener('click', () => {
  const open = ui.more.getAttribute('aria-expanded') !== 'true';
  ui.more.setAttribute('aria-expanded', String(open)); root.classList.toggle('p3d-open', open);
  ui.more.querySelector('.p3d-more-label').textContent = open ? 'Less detail' : 'More detail';
});
ui.optBtn.addEventListener('click', () => {
  const open = ui.options.hidden; ui.options.hidden = !open; ui.optBtn.setAttribute('aria-expanded', String(open));
});

const W = (p) => new THREE.Vector3(p[0], p[2], -p[1]);

// ------------------------------------------------------------------ renderer, camera, lights
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
canvasBox.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 50);
camera.position.set(1.6, 0.8, 2.4);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0, 0);
controls.minDistance = 0.6; controls.maxDistance = 8;
const zoom = smoothZoom(controls, camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb8c0cc, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(2, 3, 2.5); scene.add(sun);
const fill = new THREE.DirectionalLight(0xffffff, 0.6); fill.position.set(-2, 1, -1.5); scene.add(fill);

const floor = new THREE.Mesh(new THREE.CircleGeometry(1.6, 64),
  new THREE.MeshBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.05 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.505; scene.add(floor);

function resize() {
  const w = canvasBox.clientWidth, h = canvasBox.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h;
  if (viewInfo) applyView(); else camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvasBox);

// ------------------------------------------------------------------ data
let S;                                       // scene.json
const bins = {};
const texLoader = new THREE.TextureLoader();
const gltf = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const glbCache = new Map();
function loadGLB(path) {
  if (!glbCache.has(path)) glbCache.set(path, gltf.loadAsync(url(path)).then((g) => {
    g.scene.traverse((o) => { if (o.isMesh && o.material) { o.material.metalness = 0; o.material.roughness = 0.8; } });
    return g.scene;
  }));
  return glbCache.get(path);
}
const col = (k) => new THREE.Color().setRGB(...S.palette[k], THREE.SRGBColorSpace);
const css = (k) => `rgb(${S.palette[k].map((v) => Math.round(v * 255)).join(',')})`;
const partName = (k) => S.names[k];

// ------------------------------------------------------------------ layers
const L = {};
function layer(name) { const g = new THREE.Group(); g.name = name; g.visible = false; scene.add(g); L[name] = g; return g; }

// canonical frame (unit cube)
function buildFrame() {
  const g = layer('frame');
  const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
    new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.6 }));
  g.add(box);
  const ax = new THREE.AxesHelper(0.18); ax.position.set(-0.5, -0.5, 0.5); g.add(ax);
}

// a photo card floating at the front left, as if seen by the first camera
const PHOTO_POS = new THREE.Vector3(-0.95, 0.05, 0.75);
function buildPhoto() {
  const g = layer('photo');
  const card = new THREE.Group(); card.position.copy(PHOTO_POS); card.lookAt(1.6, 0.6, 2.6); g.add(card);
  const mk = (tex, z, op = 1) => {
    tex.colorSpace = THREE.SRGBColorSpace;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(0.85, 0.85),
      new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: op, depthWrite: false }));
    m.position.z = z; card.add(m); return m;
  };
  const back = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.9), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  back.position.z = -0.002; card.add(back);
  const border = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(0.9, 0.9)),
    new THREE.LineBasicMaterial({ color: 0xcbd5e1 })); card.add(border);
  g.userData.photo = mk(texLoader.load(url('rest.png')), 0);
  g.userData.masks = mk(texLoader.load(url('rest_masks.png')), 0.001);
  g.userData.card = card;
}

// 37 x 37 image tokens on the same card
function buildTokens() {
  const g = layer('tokens');
  const card = new THREE.Group(); card.position.copy(PHOTO_POS); card.lookAt(1.6, 0.6, 2.6); g.add(card);
  const n = S.tokens.grid, s = 0.9 / n;
  const im = new THREE.InstancedMesh(new THREE.PlaneGeometry(s * 0.86, s * 0.86), new THREE.MeshBasicMaterial(), n * n);
  const m = new THREE.Matrix4();
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    m.makeTranslation(-0.45 + (j + 0.5) * s, 0.45 - (i + 0.5) * s, 0.003); im.setMatrixAt(i * n + j, m);
  }
  im.instanceMatrix.needsUpdate = true; card.add(im);
  const back = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.9), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  card.add(back);
  g.userData.im = im;
}
// lay the tokens of an instanced card out row by row; reveal in [0, 1] grows them in from the top row
function layTokens(im, reveal = 1) {
  const n = S.tokens.grid, s = 0.9 / n, m = new THREE.Matrix4(), sc = new THREE.Vector3(), q = new THREE.Quaternion(), p = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    const k = Math.min(1, Math.max(0, (reveal * (n + 6) - i) / 6));
    for (let j = 0; j < n; j++) {
      p.set(-0.45 + (j + 0.5) * s, 0.45 - (i + 0.5) * s, 0.003); sc.setScalar(k || 1e-4);
      im.setMatrixAt(i * n + j, m.compose(p, q, sc));
    }
  }
  im.instanceMatrix.needsUpdate = true;
}
function paintTokens(im, mode) {
  const T = S.tokens, n = T.grid * T.grid, c = new THREE.Color(), grey = new THREE.Color(0xe2e8f0);
  for (let i = 0; i < n; i++) {
    if (mode === 'pca') { if (T.fg[i]) c.setRGB(T.pca[i][0] / 255, T.pca[i][1] / 255, T.pca[i][2] / 255, THREE.SRGBColorSpace); else c.copy(grey); }
    else c.copy(grey).lerp(col(+mode), Math.min(1, T.tag[mode][i] * 1.1));
    im.setColorAt(i, c);
  }
  im.instanceColor.needsUpdate = true;
}
// one tagged copy of the token card per part, which slide out of the card in the input step
function buildTagCards() {
  const g = layer('tagcards'); g.userData.cards = [];
  const n = S.tokens.grid, s = 0.9 / n, base = L.tokens.children[0];
  for (const k of S.parts.A) {
    const card = new THREE.Group(); card.quaternion.copy(base.quaternion); card.position.copy(base.position);
    const im = new THREE.InstancedMesh(new THREE.PlaneGeometry(s * 0.86, s * 0.86), new THREE.MeshBasicMaterial(), n * n);
    layTokens(im, 1); paintTokens(im, String(k));
    const back = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.9), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(0.9, 0.9)), new THREE.LineBasicMaterial({ color: col(k) }));
    const lab = textSprite(`tagged for the ${partName(k)}`, css(k)); lab.position.set(0, -0.53, 0.01); lab.scale.multiplyScalar(1.3);
    card.add(im, back, edge, lab); g.add(card); g.userData.cards.push({ k, card, lab });
  }
}
// voxels of a sampling step (InstancedMesh, rebuilt on demand)
const VOX_MAX = 24000;
function buildVoxels() {
  const g = layer('vox');
  const geo = new THREE.BoxGeometry(1 / 64 * 0.94, 1 / 64 * 0.94, 1 / 64 * 0.94);
  const im = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.75 }), VOX_MAX);
  im.count = 0; g.add(im); g.userData.im = im;
}
function showVoxels(tag, t, { anchor = 0, cutZ = null } = {}) {
  const im = L.vox.userData.im, counts = S.vox[tag];
  let off = 0; for (let i = 0; i < t; i++) off += counts[i];
  const buf = bins['vox_' + tag], n = counts[t];
  const m = new THREE.Matrix4(), c = new THREE.Color(), ac = new THREE.Color().setRGB(...S.anchor_color, THREE.SRGBColorSpace);
  let k = 0;
  for (let i = 0; i < n; i++) {
    const b = (off + i) * 4, x = buf[b], y = buf[b + 1], z = buf[b + 2], s = buf[b + 3] & 127, a = buf[b + 3] >> 7;
    const px = (x + 0.5) / 64 - 0.5, py = (y + 0.5) / 64 - 0.5, pz = (z + 0.5) / 64 - 0.5;
    if (cutZ != null && -py > cutZ) continue;
    m.makeTranslation(px, pz, -py); im.setMatrixAt(k, m);
    c.copy(col(s)); if (a && anchor > 0) c.lerp(ac, anchor);
    im.setColorAt(k, c); k++;
  }
  im.count = k; im.instanceMatrix.needsUpdate = true; if (im.instanceColor) im.instanceColor.needsUpdate = true;
  im.computeBoundingSphere();                     // the cached bounds would cull a mesh that started empty
}

// ------------------------------------------------------------------ joints
// A joint in world space, {type, o, d, lo, hi}, lo/hi in degrees (revolute) or length units (prismatic).
// refined: for the parts moved in the close-up, the joint refined by the state estimation, with the estimated angle as
// pred (the state q̂ is the angle divided by 180°).
function J(tag, k, refined = false) {
  if (refined && S.hinges[k]) {
    const h = S.hinges[k];
    return { type: 'revolute', o: W(h.origin), d: W(h.dir).normalize(), lo: 0, hi: 135, pred: h.angle };
  }
  const j = S.joints[tag][k];
  if (!j || j.joint_type === 'fixed') return null;
  return { type: j.joint_type, o: j.axis_origin ? W(j.axis_origin) : new THREE.Vector3(), d: W(j.axis_direction).normalize(),
    lo: Math.max(0, j.range[0]), hi: j.range[1] };
}
function jointMatrix(jt, v) {
  const m = new THREE.Matrix4();
  if (!jt) return m;
  if (jt.type === 'prismatic') return m.makeTranslation(jt.d.x * v, jt.d.y * v, jt.d.z * v);
  const { o, d } = jt;
  return m.makeTranslation(o.x, o.y, o.z).multiply(new THREE.Matrix4().makeRotationAxis(d, THREE.MathUtils.degToRad(v)))
    .multiply(new THREE.Matrix4().makeTranslation(-o.x, -o.y, -o.z));
}
const movable = (tag, refined = false) => S.parts[tag].filter((k) => J(tag, k, refined));

// articulated meshes: every part sits in a pivot group whose matrix is set from its joint. Prismatic parts carry their
// joint arrow, which starts at the centre of the part's front face and moves with it.
async function buildAsset(tag) {
  const g = layer('mesh' + tag);
  g.userData.parts = {}; g.userData.arrows = [];
  await Promise.all(S.parts[tag].map(async (k) => {
    const src = (await loadGLB(`${tag}_part${k}.glb`)).clone();
    const p = new THREE.Group(); p.matrixAutoUpdate = false; p.add(src); g.add(p);
    g.userData.parts[k] = p;
    const jt = J(tag, k);
    if (jt && jt.type === 'prismatic') {
      src.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(src), c = box.getCenter(new THREE.Vector3()), sz = box.getSize(new THREE.Vector3());
      const front = c.clone().addScaledVector(jt.d, Math.abs(jt.d.dot(sz)) / 2 + 0.005);
      const ar = new THREE.ArrowHelper(jt.d, front, 0.2, col(k), 0.06, 0.04);
      ar.traverse((o) => { if (o.material) { o.material.depthTest = false; o.renderOrder = 5; } });
      p.add(ar); g.userData.arrows.push(ar);
    }
  }));
}
function poseAsset(tag, vals, refined = false) {
  const parts = L['mesh' + tag].userData.parts;
  for (const k in parts) {
    parts[k].matrix.copy(jointMatrix(J(tag, k, refined), vals[k] ?? 0));
    parts[k].matrixWorldNeedsUpdate = true;
  }
}
const showArrows = (tag, v) => L['mesh' + tag].userData.arrows.forEach((a) => { a.visible = v; });

// all sampling steps of one asset, loaded before playback so that every step is shown (not only the last to arrive)
const preloadSlat = (tag) => Promise.all(S.slat_steps.flatMap((st) => S.parts[tag].map((k) => loadGLB(`slat/${tag}_s${String(st).padStart(2, '0')}_part${k}.glb`))));
// structured latent flow steps of A
async function showSlat(tag, step) {
  const key = tag + step; state.slatStep = key;
  const parts = await Promise.all(S.parts[tag].map((k) => loadGLB(`slat/${tag}_s${String(step).padStart(2, '0')}_part${k}.glb`)));
  if (state.slatStep !== key) return;
  L.slat.clear(); parts.forEach((p) => L.slat.add(p.clone())); applyClip();
}

// revolute joint axes, clipped to the object box
function axisLine(jt, colour, dashed = false) {
  const g = new THREE.Group();
  if (!jt || jt.type !== 'revolute') return g;
  const { o, d } = jt;
  let t0 = -Infinity, t1 = Infinity;
  for (const c of ['x', 'y', 'z']) {
    if (Math.abs(d[c]) < 1e-6) continue;
    const u = (-0.56 - o[c]) / d[c], v = (0.56 - o[c]) / d[c];
    t0 = Math.max(t0, Math.min(u, v)); t1 = Math.min(t1, Math.max(u, v));
  }
  const a = o.clone().addScaledVector(d, t0), b = o.clone().addScaledVector(d, t1);
  const mid = a.clone().add(b).multiplyScalar(0.5), len = b.distanceTo(a);
  if (dashed) {
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]),
      new THREE.LineDashedMaterial({ color: colour, dashSize: 0.03, gapSize: 0.02 }));
    line.computeLineDistances(); g.add(line);
  }
  const tube = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, len, 10),
    new THREE.MeshBasicMaterial({ color: colour, transparent: dashed, opacity: dashed ? 0.3 : 1 }));
  tube.position.copy(mid); tube.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d); g.add(tube);
  return g;
}
function buildAxes(tag) {
  const g = layer('axes' + tag);
  for (const k of S.parts[tag]) g.add(axisLine(J(tag, k), col(k)));
}
function buildRefined() {
  const g = layer('refined');
  const old = new THREE.Group(), neu = new THREE.Group(); g.add(old, neu); g.userData = { old, neu };
  for (const k of S.moved) {
    old.add(axisLine(J('A', k), 0x64748b, true));
    neu.add(axisLine(J('A', k, true), col(k)));
  }
}

// a text label that always faces the camera
function textSprite(text, colour) {
  const c = document.createElement('canvas'), x = c.getContext('2d'), fs = 40, font = `600 ${fs}px Inter, system-ui, sans-serif`;
  x.font = font; const w = Math.ceil(x.measureText(text).width) + 40; c.width = w; c.height = fs + 30;
  x.font = font; x.fillStyle = 'rgba(255,255,255,0.94)'; x.strokeStyle = colour; x.lineWidth = 5;
  x.beginPath(); x.roundRect(3, 3, w - 6, c.height - 6, 14); x.fill(); x.stroke();
  x.fillStyle = '#0f172a'; x.textBaseline = 'middle'; x.fillText(text, 20, c.height / 2 + 2);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }));
  const h = 0.065; s.scale.set(h * c.width / c.height, h, 1); s.renderOrder = 10;
  return s;
}

// the predicted state of every moved part, as an arc about its refined axis at the top of the part
function buildPred() {
  const g = layer('pred');
  scene.updateMatrixWorld(true);
  for (const k of S.moved) {
    const jt = J('A', k, true), part = L.meshA.userData.parts[k];
    const c = new THREE.Box3().setFromObject(part.children[0]).getCenter(new THREE.Vector3());
    const centre = jt.o.clone().addScaledVector(jt.d, (0.53 - jt.o.y) / jt.d.y);
    const r0 = c.clone().sub(jt.o); r0.addScaledVector(jt.d, -r0.dot(jt.d));
    const R = Math.min(0.26, r0.length()); r0.normalize();
    const N = 48, arc = [], fan = [centre.x, centre.y, centre.z], idx = [];
    for (let i = 0; i <= N; i++) {
      const v = r0.clone().applyAxisAngle(jt.d, THREE.MathUtils.degToRad(jt.pred) * i / N).multiplyScalar(R).add(centre);
      arc.push(v); fan.push(v.x, v.y, v.z); if (i) idx.push(0, i, i + 1);
    }
    const fg = new THREE.BufferGeometry(); fg.setAttribute('position', new THREE.Float32BufferAttribute(fan, 3)); fg.setIndex(idx);
    g.add(new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ color: col(k), transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false })));
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(arc), new THREE.LineBasicMaterial({ color: col(k) })));
    g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([centre, arc[0], centre, arc[N]]),
      new THREE.LineBasicMaterial({ color: col(k) })));
    const label = textSprite(`${partName(k)}  q̂ = ${(jt.pred / 180).toFixed(2)} (${Math.round(jt.pred)}°)`, css(k));
    label.position.copy(arc[N]).add(new THREE.Vector3(0, 0.07, 0)); g.add(label);
  }
}

// the close-up camera, its frustum and the photo
function buildCloseup() {
  const g = layer('closeup');
  const cam = W(S.closeup.cam), C = S.closeup.corners.map(W);
  const s = 2.2;                                         // push the photo out along its rays so it is readable
  const P = C.map((c) => cam.clone().add(c.clone().sub(cam).multiplyScalar(s)));
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute([...P[3].toArray(), ...P[2].toArray(), ...P[1].toArray(), ...P[0].toArray()], 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  const tex = texLoader.load(url('closeup.png')); tex.colorSpace = THREE.SRGBColorSpace;
  const photo = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  const bg = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85, side: THREE.DoubleSide }));
  bg.renderOrder = -1; g.add(bg, photo);
  const pts = [];
  for (const p of P) pts.push(cam, p);
  for (let i = 0; i < 4; i++) pts.push(P[i], P[(i + 1) % 4]);
  const frustum = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x334155 }));
  g.add(frustum);
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.015, 12, 8), new THREE.MeshBasicMaterial({ color: 0x334155 }));
  dot.position.copy(cam); g.add(dot);
  // projection into the close-up crop: u along corners 0 -> 1, v along corners 0 -> 3 (as the cells were sampled)
  const e1 = C[1].clone().sub(C[0]), e2 = C[3].clone().sub(C[0]), n = e1.clone().cross(e2);
  const top = C[0].clone().add(C[1]).multiplyScalar(0.5).sub(cam), bot = C[3].clone().add(C[2]).multiplyScalar(0.5).sub(cam);
  const look = C[0].clone().add(C[2]).multiplyScalar(0.5);
  // the close-up's DINOv2 tokens (PCA colour) as a texture, shown instead of the photo when the cells show features
  const T = S.closeup_tokens, gN = T.grid, data = new Uint8Array(gN * gN * 4);
  for (let i = 0; i < gN; i++) for (let j = 0; j < gN; j++) {
    const src = i * gN + j, dst = ((gN - 1 - i) * gN + j) * 4;                 // texture rows run bottom-up
    data.set([...T.pca[src], T.fg[src] ? 255 : 70], dst);
  }
  const feat = new THREE.DataTexture(data, gN, gN); feat.magFilter = THREE.NearestFilter; feat.colorSpace = THREE.SRGBColorSpace; feat.needsUpdate = true;
  g.userData = { cam, C, P, e1, e2, n, photo, bg, frustum, dot, fov: THREE.MathUtils.radToDeg(top.angleTo(bot)) * 1.08, look, tex, feat };
}
// pixel of the close-up that a world point projects to, or -1
function project(v, out) {
  const { cam, C, e1, e2, n } = L.closeup.userData;
  out.copy(v).sub(cam);
  const den = out.dot(n); if (Math.abs(den) < 1e-9) return -1;
  const t = C[0].clone().sub(cam).dot(n) / den; if (t <= 0) return -1;
  out.multiplyScalar(t).add(cam).sub(C[0]);
  const u = out.dot(e1) / e1.lengthSq(), w = out.dot(e2) / e2.lengthSq();
  if (u < 0 || u >= 1 || w < 0 || w >= 1) return -1;
  const im = bins.closeup;
  return Math.floor(w * im.height) * im.width + Math.floor(u * im.width);
}
// looking through a photo's camera exactly: its pose from the image-plane corners and an off-axis frustum through them
// (a crop need not be centred on the optical axis), widened to the canvas aspect. info = {cam, C} in world space.
let viewInfo = null;
function offAxis(camObj, info, aspect) {          // pose + frustum through the image-plane corners (exact if aspect matches)
  const { cam, C } = info;
  const x = C[1].clone().sub(C[0]).normalize(), y = C[0].clone().sub(C[3]).normalize(), z = x.clone().cross(y);
  camObj.position.copy(cam); camObj.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
  const r0 = C[0].clone().sub(cam), depth = -r0.dot(z), near = 0.01, k = near / depth;
  let l = r0.dot(x), r = C[1].clone().sub(cam).dot(x), t = r0.dot(y), b = C[3].clone().sub(cam).dot(y);
  const w = r - l, h = t - b;
  if (aspect > w / h) { const e = (aspect * h - w) / 2; l -= e; r += e; } else { const e = (w / aspect - h) / 2; t += e; b -= e; }
  camObj.projectionMatrix.makePerspective(l * k, r * k, t * k, b * k, near, 50);
  camObj.projectionMatrixInverse.copy(camObj.projectionMatrix).invert(); camObj.updateMatrixWorld(true);
}
function applyView() {
  const { cam, C } = viewInfo;
  const x = C[1].clone().sub(C[0]).normalize(), y = C[0].clone().sub(C[3]).normalize(), z = x.clone().cross(y);
  camera.position.copy(cam);
  camera.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
  const r0 = C[0].clone().sub(cam), depth = -r0.dot(z), near = 0.01, k = near / depth;
  let l = r0.dot(x), r = C[1].clone().sub(cam).dot(x), t = r0.dot(y), b = C[3].clone().sub(cam).dot(y);
  const a = camera.aspect, w = r - l, h = t - b;
  if (a > w / h) { const e = (a * h - w) / 2; l -= e; r += e; } else { const e = (w / a - h) / 2; t += e; b -= e; }
  camera.projectionMatrix.makePerspective(l * k, r * k, t * k, b * k, near, 50);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}
function viewThrough(info) {
  const was = viewInfo; viewInfo = info; controls.enabled = !info; camAnim = null;
  if (info) { applyView(); return; }
  if (!was) return;
  camera.fov = 35; camera.updateProjectionMatrix();
  controls.target.set(...STEPS[cur].cam[1]); camera.lookAt(controls.target);
  flyTo(...STEPS[cur].cam);
}
function closeupView(on) {
  const u = L.closeup.userData;
  u.photo.material.opacity = on ? 0.5 : 1; u.bg.visible = !on; u.frustum.visible = !on; u.dot.visible = !on;
  viewThrough(on ? { cam: u.cam, C: u.C } : null);
}

// a photo on its camera: frustum lines, the camera centre and the photo pushed out along the rays; set(stage view)
function cameraRig(img, colour, maskImg) {
  const g = new THREE.Group();
  const tex = texLoader.load(url(img)); tex.colorSpace = THREE.SRGBColorSpace;
  const mtex = texLoader.load(url(maskImg)); mtex.colorSpace = THREE.SRGBColorSpace;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(12), 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2)); geo.setIndex([0, 1, 2, 0, 2, 3]);
  const photo = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.92, side: THREE.DoubleSide, depthWrite: false }));
  const masks = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: mtex, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  masks.renderOrder = 2; masks.visible = false;
  // A rendered back through this camera as part-coloured outlines, laid on the photo (mask fit)
  const rt = new THREE.WebGLRenderTarget(600, 450);
  const outline = new THREE.Mesh(geo, new THREE.ShaderMaterial({
    uniforms: { map: { value: rt.texture }, px: { value: new THREE.Vector2(1 / 600, 1 / 450) } }, transparent: true, depthWrite: false, side: THREE.DoubleSide,
    vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform sampler2D map; uniform vec2 px; varying vec2 vUv;
      void main() {
        vec4 c = texture2D(map, vUv); float e = 0.0; vec4 o = c;
        for (int i = 0; i < 8; i++) {
          float a = float(i) * 0.785398; vec4 n = texture2D(map, vUv + vec2(cos(a), sin(a)) * px * 2.6);
          if (distance(n, c) > 0.25) { e = 1.0; if (c.a < 0.5) o = n; }
        }
        if (e < 0.5) { if (c.a > 0.5) gl_FragColor = vec4(c.rgb, 0.22); else discard; } else gl_FragColor = vec4(o.rgb * 0.8, 1.0);
      }`,
  }));
  outline.renderOrder = 3; outline.visible = false;
  const lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: colour }));
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.015, 12, 8), new THREE.MeshBasicMaterial({ color: colour }));
  g.add(photo, masks, outline, lines, dot);
  g.userData.set = (v) => {
    const cam = W(v.cam), C = v.corners.map(W), s = 2.2;
    const P = C.map((c) => cam.clone().add(c.clone().sub(cam).multiplyScalar(s)));
    const pos = geo.attributes.position;
    [P[3], P[2], P[1], P[0]].forEach((p, i) => pos.setXYZ(i, p.x, p.y, p.z)); pos.needsUpdate = true; geo.computeBoundingSphere();
    const pts = []; for (const p of P) pts.push(cam, p); for (let i = 0; i < 4; i++) pts.push(P[i], P[(i + 1) % 4]);
    lines.geometry.dispose(); lines.geometry = new THREE.BufferGeometry().setFromPoints(pts);
    dot.position.copy(cam); g.userData.info = { cam, C };
  };
  g.userData.photo = photo; g.userData.masks = masks; g.userData.lines = lines; g.userData.dot = dot;
  g.userData.outline = outline; g.userData.rt = rt;
  return g;
}
function buildReg() {
  const g = layer('reg');
  g.userData.rest = cameraRig('reg_rest.jpg', 0x64748b, 'reg_rest_masks.png');
  g.userData.closeup = cameraRig('reg_closeup.jpg', 0x0f172a, 'reg_closeup_masks.png');
  // PnP: points of A seen at the render pixels of the matches, and the rays through the matched photo pixels
  const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.009, 10, 8), new THREE.MeshBasicMaterial({ color: 0xdc2626 }), 200);
  dots.count = 0; dots.frustumCulled = false;
  const rays = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.75 }));
  rays.frustumCulled = false;
  const gaps = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xdc2626, depthTest: false }));
  gaps.frustumCulled = false; gaps.renderOrder = 6;
  g.add(g.userData.rest, g.userData.closeup, dots, rays, gaps); g.userData.dots = dots; g.userData.rays = rays; g.userData.gaps = gaps;
}
// the rays of one PnP round from the cameras of a stage: through the matched photo pixel, as far as its point of A
function showMatches(round, stage) {
  const g = L.reg.userData, m4 = new THREE.Matrix4(), seg = [], gap = []; let k = 0;
  const setLines = (obj, arr) => { obj.geometry.dispose(); obj.geometry = new THREE.BufferGeometry(); obj.geometry.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3)); };
  if (round == null) { g.dots.count = 0; setLines(g.rays, []); setLines(g.gaps, []); return; }
  for (const m of S.registration.matches.filter((x) => x.round === round)) {
    const cam = W(stage[m.view].cam), C = stage[m.view].corners.map(W);
    m.points.forEach((p, i) => {
      const X = W(p), [u, v] = m.pix[i];
      const d = C[0].clone().addScaledVector(C[1].clone().sub(C[0]), u).addScaledVector(C[3].clone().sub(C[0]), v).sub(cam).normalize();
      const end = cam.clone().addScaledVector(d, X.distanceTo(cam) + 0.04);
      seg.push(cam.x, cam.y, cam.z, end.x, end.y, end.z);
      const near = cam.clone().addScaledVector(d, X.clone().sub(cam).dot(d));   // where the ray passes the point: the miss
      gap.push(X.x, X.y, X.z, near.x, near.y, near.z);
      g.dots.setMatrixAt(k++, m4.makeTranslation(X.x, X.y, X.z));
    });
  }
  g.dots.count = k; g.dots.instanceMatrix.needsUpdate = true;
  setLines(g.rays, seg); setLines(g.gaps, []);
}
// render A (flat part colours) through a rig's camera into its silhouette texture
const silCam = new THREE.PerspectiveCamera(); silCam.layers.set(1);
function renderSilhouette(rig) {
  const parts = L.meshA.userData.parts, swaps = [];
  for (const [k, p] of Object.entries(parts)) p.traverse((o) => {
    if (!o.isMesh || o.parent?.isArrowHelper) return;
    o.layers.enable(1); o.userData.silMat = o.userData.silMat || new THREE.MeshBasicMaterial({ color: col(+k) });
    swaps.push([o, o.material]); o.material = o.userData.silMat;
  });
  const vis = L.meshA.visible; L.meshA.visible = true; scene.updateMatrixWorld(true);
  offAxis(silCam, rig.userData.info, 4 / 3);
  const prev = renderer.getRenderTarget(); renderer.setRenderTarget(rig.userData.rt); renderer.setClearColor(0x000000, 0); renderer.clear();
  renderer.render(scene, silCam); renderer.setRenderTarget(prev);
  swaps.forEach(([o, m]) => { o.material = m; }); L.meshA.visible = vis;
}
// A drawn as flat part silhouettes (what the mask fit compares with the part masks)
function silhouettes(on) {
  for (const [k, p] of Object.entries(L.meshA.userData.parts)) {
    p.traverse((o) => {
      if (!o.isMesh || o.parent?.isArrowHelper) return;
      if (!o.userData.mat) o.userData.mat = o.material;
      if (on && !o.userData.flat) o.userData.flat = new THREE.MeshBasicMaterial({ color: col(+k), transparent: true, opacity: 0.6, depthWrite: false });
      o.material = on ? o.userData.flat : o.userData.mat;
    });
  }
}

// pixel-to-3D alignment: per stage and part, the token positions (SS: dense 16^3 cells of A, SLat: occupied 32^3 tokens
// of B), posed about the refined joints and sampling the close-up at their pixels, with a ghost of the part's voxels
function partVoxels(tag, slot) {                         // final-step voxels of one part, source grid indices
  const counts = S.vox[tag], T = counts.length - 1, buf = bins['vox_' + tag];
  let off = 0; for (let i = 0; i < T; i++) off += counts[i];
  const out = [];
  for (let i = 0; i < counts[T]; i++) { const b = (off + i) * 4; if ((buf[b + 3] & 127) === slot) out.push(buf[b], buf[b + 1], buf[b + 2]); }
  return out;
}
function buildCells() {
  const g = layer('cells');
  const buf = bins.cells; let off = 0; g.userData.parts = {};
  for (const { stage, slot, n } of S.cells) {
    const raw = new Float32Array(buf.slice(off, off + n * 12)); off += n * 16;     // rest xyz f32, rgb u8, valid u8
    const rest = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { rest[3 * i] = raw[3 * i]; rest[3 * i + 1] = raw[3 * i + 2]; rest[3 * i + 2] = -raw[3 * i + 1]; }
    // ghost: the part's voxels (SS: A, SLat: B), and for SS which of the 16^3 cells contain them
    const vox = partVoxels(stage === 'ss' ? 'A' : 'U', slot), occ = new Uint8Array(n);
    if (stage === 'ss') {
      const cellOf = new Set(); for (let i = 0; i < vox.length; i += 3) cellOf.add(((vox[i] >> 2) * 16 + (vox[i + 1] >> 2)) * 16 + (vox[i + 2] >> 2));
      const ci = (p) => Math.round((p + 0.5) * 16 - 0.5);
      for (let i = 0; i < n; i++) occ[i] = cellOf.has((ci(raw[3 * i]) * 16 + ci(raw[3 * i + 1])) * 16 + ci(raw[3 * i + 2])) ? 1 : 0;
    } else occ.fill(1);
    const ghost = new THREE.Group(); ghost.matrixAutoUpdate = false;
    const gm = new THREE.InstancedMesh(new THREE.BoxGeometry(1 / 64, 1 / 64, 1 / 64),
      new THREE.MeshBasicMaterial({ color: col(slot), transparent: true, opacity: 0.1, depthWrite: false }), vox.length / 3);
    const m = new THREE.Matrix4();
    for (let i = 0; i < vox.length / 3; i++) {
      const x = (vox[3 * i] + 0.5) / 64 - 0.5, y = (vox[3 * i + 1] + 0.5) / 64 - 0.5, z = (vox[3 * i + 2] + 0.5) / 64 - 0.5;
      gm.setMatrixAt(i, m.makeTranslation(x, z, -y));
    }
    ghost.add(gm);
    const sz = stage === 'ss' ? 0.45 / 16 : 0.8 / 32;                       // cubes, as in the video
    const box = new THREE.BoxGeometry(sz, sz, sz);
    const pts = new THREE.InstancedMesh(box, new THREE.MeshLambertMaterial(), n);
    pts.setColorAt(0, new THREE.Color());
    // cells that see no object pixel: grey and see-through, in their own mesh
    const offPts = new THREE.InstancedMesh(box, new THREE.MeshLambertMaterial({ color: 0xc4ccd6, transparent: true, opacity: 0.28, depthWrite: false }), n);
    const rays = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: col(slot), transparent: true, opacity: 0.5 }));
    const grp = new THREE.Group(); grp.add(ghost, pts, offPts, rays); g.add(grp);
    const centre = new THREE.Vector3(); for (let i = 0; i < n; i++) centre.x += rest[3 * i], centre.y += rest[3 * i + 1], centre.z += rest[3 * i + 2];
    centre.divideScalar(n);                                  // the block of a part is centred on its own tokens
    g.userData.parts[`${stage}${slot}`] = { stage, slot, rest, n, occ, pts, offPts, rays, ghost, grp, centre, pix: new Int32Array(n).fill(-1) };
  }
}
function drawCells(o) {
  // o = {stage, vis, vals, mode (feature | photo | part), rays, resample, full, ghosts, reveal, rayWin}
  // reveal in [0, 1]: only cells whose pixel lies in the first `reveal` of the close-up (row by row) show their sample,
  // the others stay unsampled (pale). rayWin = [a, b]: rays only for cells whose pixel lies in that band (the sweep).
  const P = L.cells.userData.parts;
  const reveal = o.reveal ?? 1, NPIX = bins.closeup.width * bins.closeup.height;
  // extract in [0, 1]: the cells of every part leave the object, one part after the other, and shrink into a compact
  // feature block s beside it (a column at the left, one block per part, labelled)
  const ext = o.extract ?? 0, keys = Object.keys(P).filter((k) => P[k].stage === o.stage && o.vis[P[k].slot]);
  const nb = keys.length, gap = nb > 3 ? 0.27 : 0.36, sc = Math.min(0.3, gap * 0.82), lag = 0.25;
  const blockOf = (j) => new THREE.Vector3(-1.08, (nb - 1) * gap / 2 - j * gap, 0.1);
  const easeK = (j) => { const x = Math.min(1, Math.max(0, ext * (1 + lag * (nb - 1)) - lag * j)); return x * x * (3 - 2 * x); };
  const labels = L.cells.userData.labels || (L.cells.userData.labels = {});
  for (const k in labels) labels[k].visible = false;
  L.refined.visible = ext === 0;                            // the hinges stay with the object, not with the blocks
  const tgt = new THREE.Vector3();
  const im = bins.closeup.data, W0 = bins.closeup.width, H0 = bins.closeup.height, cam = L.closeup.userData.cam;
  const T = S.closeup_tokens, gN = T.grid;
  const v = new THREE.Vector3(), tmp = new THREE.Vector3(), cc = new THREE.Color();
  const m4 = new THREE.Matrix4(), hide = new THREE.Matrix4().makeScale(0, 0, 0);
  const cu = L.closeup.userData; cu.photo.material.map = o.mode === 'feature' ? cu.feat : cu.tex; cu.photo.material.needsUpdate = true;
  for (const key in P) {
    const p = P[key], on = p.stage === o.stage && o.vis[p.slot];
    p.grp.visible = on; if (!on) continue;
    const M = jointMatrix(J('A', p.slot, true), o.vals[p.slot] ?? 0), pc = col(p.slot);
    p.ghost.matrix.copy(M); p.ghost.matrixWorldNeedsUpdate = true; p.ghost.visible = o.ghosts && ext === 0;
    const jb = keys.indexOf(key), eb = ext > 0 ? easeK(jb) : 0, cb = blockOf(jb);
    if (ext > 0) {
      const lab = labels[key] || (labels[key] = (() => { const t = textSprite(partName(p.slot), css(p.slot)); t.scale.multiplyScalar(0.8); L.cells.add(t); return t; })());
      lab.position.set(cb.x - sc / 2 - 0.2, cb.y, cb.z); lab.visible = eb > 0.6; lab.material.opacity = Math.min(1, (eb - 0.6) / 0.4);
    }
    const hits = [];
    for (let i = 0; i < p.n; i++) {
      v.fromArray(p.rest, 3 * i).applyMatrix4(M);
      if (o.resample) p.pix[i] = project(v, tmp);
      const px = p.pix[i], r = px >= 0 ? im[4 * px] : 0, gg = px >= 0 ? im[4 * px + 1] : 0, b = px >= 0 ? im[4 * px + 2] : 0;
      // the token of the close-up's 37 x 37 grid at that pixel
      const tk = px >= 0 ? Math.floor(Math.floor(px / W0) / H0 * gN) * gN + Math.floor((px % W0) / W0 * gN) : -1;
      const hit = o.mode === 'feature' ? tk >= 0 && T.fg[tk] : px >= 0 && r + gg + b >= 24;   // on the object in the close-up
      if (!o.full && !p.occ[i]) { p.pts.setMatrixAt(i, hide); p.offPts.setMatrixAt(i, hide); continue; }
      if (eb > 0) { tgt.fromArray(p.rest, 3 * i).sub(p.centre).multiplyScalar(sc).add(cb); v.lerp(tgt, eb); }
      m4.makeTranslation(v.x, v.y, v.z);
      if (eb > 0) m4.scale(tmp.setScalar(1 - eb * (1 - Math.max(sc * 1.25, 0.35))));
      const ord = px / NPIX;                                   // where the sweep over the close-up reaches this pixel
      if (!hit || ord > reveal) { p.pts.setMatrixAt(i, hide); p.offPts.setMatrixAt(i, m4); continue; }
      p.pts.setMatrixAt(i, m4); p.offPts.setMatrixAt(i, hide);
      if (o.mode === 'feature') cc.setRGB(T.pca[tk][0] / 255, T.pca[tk][1] / 255, T.pca[tk][2] / 255, THREE.SRGBColorSpace);
      else if (o.mode === 'photo') cc.setRGB(r / 255, gg / 255, b / 255, THREE.SRGBColorSpace);
      else cc.copy(pc);
      p.pts.setColorAt(i, cc);
      if (p.occ[i] && (!o.rayWin || (ord >= o.rayWin[0] && ord <= o.rayWin[1]))) hits.push(i);
    }
    p.pts.instanceMatrix.needsUpdate = true; p.pts.instanceColor.needsUpdate = true; p.pts.computeBoundingSphere();
    p.offPts.instanceMatrix.needsUpdate = true; p.offPts.computeBoundingSphere();
    const ray = [];
    if (o.rays && ext === 0 && (o.resample || o.rayWin)) {
      const stride = Math.max(1, Math.floor(hits.length / (o.rayWin ? 18 : 28)));
      for (let j = 0; j < hits.length; j += stride) { v.fromArray(p.rest, 3 * hits[j]).applyMatrix4(M); ray.push(v.x, v.y, v.z, cam.x, cam.y, cam.z); }
    }
    p.rays.geometry.dispose(); p.rays.geometry = new THREE.BufferGeometry();
    p.rays.geometry.setAttribute('position', new THREE.Float32BufferAttribute(ray, 3));
  }
}

// the 100 viewing directions of the exterior mask
function buildDirs() {
  const g = layer('dirs');
  const pts = [], seg = [];
  for (const d of S.exterior_dirs) {
    const v = W(d).normalize();
    pts.push(...v.clone().multiplyScalar(1.05).toArray());
    seg.push(...v.clone().multiplyScalar(1.05).toArray(), ...v.clone().multiplyScalar(0.8).toArray());
  }
  const ac = new THREE.Color().setRGB(...S.anchor_color, THREE.SRGBColorSpace);
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  g.add(new THREE.Points(geo, new THREE.PointsMaterial({ color: ac, size: 0.03 })));
  const sg = new THREE.BufferGeometry(); sg.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
  g.add(new THREE.LineSegments(sg, new THREE.LineBasicMaterial({ color: ac, transparent: true, opacity: 0.18 })));
}

// ------------------------------------------------------------------ section plane, dragged in the 3D view
// Cuts away everything in front of it (world z > section.z). Voxels are filtered, meshes use a clipping plane.
renderer.localClippingEnabled = true;
const section = { z: 0.08, onChange: null };
const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), section.z);
let clipOn = false;
function buildSection() {
  const g = layer('section');
  const s = 1.25, w = 0.008, blue = 0x2563eb, pick = [];
  const fill = new THREE.Mesh(new THREE.PlaneGeometry(s, s),
    new THREE.MeshBasicMaterial({ color: blue, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false }));
  g.add(fill);
  const bar = new THREE.MeshBasicMaterial({ color: blue, transparent: true, opacity: 0.7 });
  for (const [x, y, bw, bh] of [[0, s / 2, s, w], [0, -s / 2, s, w], [s / 2, 0, w, s], [-s / 2, 0, w, s]]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, w), bar); m.position.set(x, y, 0); g.add(m);
    const hit = new THREE.Mesh(new THREE.BoxGeometry(Math.max(bw, 0.06), Math.max(bh, 0.06), 0.06), new THREE.MeshBasicMaterial({ visible: false })); hit.position.copy(m.position); g.add(hit); pick.push(hit);
  }
  for (const [x, y] of [[s / 2, s / 2], [-s / 2, s / 2], [s / 2, -s / 2], [-s / 2, -s / 2]]) {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.025, 20, 14), new THREE.MeshBasicMaterial({ color: blue })); m.position.set(x, y, 0); g.add(m); pick.push(m);
  }
  const label = textSprite('drag to cut', '#2563eb'); label.scale.multiplyScalar(0.8); label.position.set(0, s / 2 + 0.07, 0); g.add(label);
  g.position.z = section.z; g.userData.pick = pick;
}
function setSection(z) {
  section.z = Math.max(-0.56, Math.min(0.56, z)); L.section.position.z = section.z; clipPlane.constant = section.z;
  if (section.onChange) section.onChange();
}
function applyClip(on = clipOn) {                        // clip the SLat meshes (shared materials of the loaded GLBs)
  clipOn = on;
  L.slat.traverse((o) => { if (o.isMesh) { o.material.clippingPlanes = on ? [clipPlane] : null; o.material.side = on ? THREE.DoubleSide : THREE.FrontSide; o.material.needsUpdate = true; } });
}
{
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), tmp = new THREE.Vector3(); let drag = null;
  const aim = (e) => { const r = renderer.domElement.getBoundingClientRect(); ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1); ray.setFromCamera(ndc, camera); };
  const hitGizmo = (e) => { if (!L.section || !L.section.visible) return null; aim(e); return ray.intersectObjects(L.section.userData.pick, false)[0] || null; };
  const el_ = renderer.domElement;
  el_.addEventListener('pointerdown', (e) => {
    const hit = hitGizmo(e); if (!hit) return;
    // screen-space drag: how many pixels one unit along z covers on screen, at the grabbed point
    const r = el_.getBoundingClientRect(), px = (v) => { v.project(camera); return new THREE.Vector2((v.x + 1) / 2 * r.width, (1 - v.y) / 2 * r.height); };
    const a = px(hit.point.clone().add(new THREE.Vector3(0, 0, 0.1))).sub(px(hit.point.clone())).multiplyScalar(10);
    if (a.lengthSq() < 400) a.set(0, -120);                       // looking straight along z: drag up to move away
    drag = { x: e.clientX, y: e.clientY, z0: section.z, a };
    controls.enabled = false; el_.setPointerCapture(e.pointerId); el_.style.cursor = 'grabbing';
  }, true);
  el_.addEventListener('pointermove', (e) => {
    if (drag) { const d = new THREE.Vector2(e.clientX - drag.x, e.clientY - drag.y); setSection(drag.z0 + d.dot(drag.a) / drag.a.lengthSq()); return; }
    el_.style.cursor = hitGizmo(e) ? 'grab' : '';
  });
  const end = () => { if (!drag) return; drag = null; controls.enabled = !viewInfo; el_.style.cursor = ''; };
  el_.addEventListener('pointerup', end); el_.addEventListener('pointercancel', end);
}

// anchored voxels of the updated structure (the SLat anchor set), as a see-through overlay
function buildAnchorVox() {
  const g = layer('anchorVox');
  const counts = S.vox.U, T = counts.length - 1, buf = bins.vox_U; let off = 0; for (let i = 0; i < T; i++) off += counts[i];
  const list = [];
  for (let i = 0; i < counts[T]; i++) { const b = (off + i) * 4; if (buf[b + 3] >> 7) list.push((buf[b] + 0.5) / 64 - 0.5, (buf[b + 2] + 0.5) / 64 - 0.5, -((buf[b + 1] + 0.5) / 64 - 0.5)); }
  const ac = new THREE.Color().setRGB(...S.anchor_color, THREE.SRGBColorSpace);
  const im = new THREE.InstancedMesh(new THREE.BoxGeometry(1 / 64, 1 / 64, 1 / 64),
    new THREE.MeshBasicMaterial({ color: ac, transparent: true, opacity: 0.3, depthWrite: false }), list.length / 3);
  g.add(im); g.userData = { im, list };
}
function showAnchorVox(cutZ) {
  const { im, list } = L.anchorVox.userData, m = new THREE.Matrix4(); let k = 0;
  for (let i = 0; i < list.length; i += 3) { if (cutZ != null && list[i + 2] > cutZ) continue; im.setMatrixAt(k++, m.makeTranslation(list[i], list[i + 1], list[i + 2])); }
  im.count = k; im.instanceMatrix.needsUpdate = true; im.computeBoundingSphere();
}

// ------------------------------------------------------------------ UI helpers
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  for (const k of kids) e.append(k);
  return e;
}
function slider(label, { min = 0, max = 1, step = 0.01, value = 0, fmt = (v) => v, play = false }, on) {
  const out = el('span', { class: 'p3d-val' }, fmt(value));
  const input = el('input', { type: 'range', min, max, step, value });
  input.addEventListener('input', () => { out.textContent = fmt(+input.value); on(+input.value); });
  const row = el('div', { class: 'p3d-row' }, el('label', {}, label), input, out);
  if (play) {
    const btn = el('button', { class: 'p3d-play', type: 'button', 'aria-label': 'Play' }, '▶');
    let timer = null;
    const stop = () => { clearInterval(timer); timer = null; btn.textContent = '▶'; };
    btn.addEventListener('click', () => {
      if (timer) return stop();
      if (+input.value >= max) input.value = min;
      btn.textContent = '❚❚';
      timer = setInterval(() => {
        const v = Math.min(max, +input.value + +step);
        input.value = v; input.dispatchEvent(new Event('input'));
        if (v >= max) stop();
      }, play === true ? 120 : play);
    });
    row.insertBefore(btn, row.children[1]);
    cleanups.push(stop);
    row.autoplay = () => { if (!timer) btn.click(); };
    row.stop = stop;
  }
  return row;
}
function toggle(label, value, on) {
  const input = el('input', { type: 'checkbox' }); input.checked = value;
  input.addEventListener('change', () => on(input.checked));
  return el('label', { class: 'p3d-toggle' }, input, el('span', {}, label));
}
function choice(label, options, value, on) {
  const row = el('div', { class: 'p3d-row p3d-choice' }, ...(label ? [el('label', {}, label)] : []));
  const seg = el('div', { class: 'p3d-seg' });
  for (const [v, text] of options) {
    const b = el('button', { type: 'button', class: v === value ? 'is-on' : '' }, text);
    b.addEventListener('click', () => { seg.querySelectorAll('button').forEach((x) => x.classList.remove('is-on')); b.classList.add('is-on'); on(v); });
    seg.append(b);
  }
  row.append(seg); return row;
}
function legend(parts) {
  ui.legend.replaceChildren(...parts.map((k) => el('span', {}, el('i', { style: `background:${css(k)}` }), partName(k))));
}

function button(text, on, primary = false) { return el('button', { type: 'button', class: primary ? 'p3d-btn is-primary' : 'p3d-btn', onclick: on }, text); }

// one slider per movable part (degrees for revolute joints, % of the range for prismatic joints)
let animating = false;
function partSliders(tag, vals, onChange, { refined = false } = {}) {
  const wrap = el('div', { class: 'p3d-parts' }), inputs = {};
  for (const k of movable(tag, refined)) {
    const jt = J(tag, k, refined), rev = jt.type === 'revolute';
    const fmt = rev ? (v) => `${Math.round(v)}°` : (v) => `${Math.round((v - jt.lo) / (jt.hi - jt.lo) * 100)} %`;
    const label = el('span', { class: 'p3d-part' }, el('i', { style: `background:${css(k)}` }), partName(k));
    const row = slider(label, { min: jt.lo, max: jt.hi, step: rev ? 0.5 : (jt.hi - jt.lo) / 200, value: vals[k] ?? jt.lo, fmt },
      (v) => { vals[k] = v; onChange(k); });
    if (jt.pred != null) {                                 // tick at the predicted state
      const input = row.querySelector('input');
      const tick = el('span', { class: 'p3d-tick', title: `predicted ${Math.round(jt.pred)}°`, style: `left:calc(8px + (100% - 16px) * ${(jt.pred - jt.lo) / (jt.hi - jt.lo)});background:${css(k)}` });
      const box = el('span', { class: 'p3d-track' }); input.replaceWith(box); box.append(input, tick);
    }
    inputs[k] = row.querySelector('input'); wrap.append(row);
  }
  wrap.set = (k, v) => { const i = inputs[k]; if (!i) return; i.value = v; i.dispatchEvent(new Event('input')); };
  return wrap;
}
function animateParts(wrap, vals, target, ms = 1100, done) {
  const from = { ...vals }, s = performance.now(); let id;
  animating = true;
  const f = () => {
    const k = Math.min(1, (performance.now() - s) / ms), e = 0.5 - 0.5 * Math.cos(Math.PI * k);
    for (const p in target) wrap.set(p, (from[p] ?? 0) + (target[p] - (from[p] ?? 0)) * e);
    if (k < 1) id = requestAnimationFrame(f); else { animating = false; if (done) done(); }
  };
  id = requestAnimationFrame(f);
  cleanups.push(() => { cancelAnimationFrame(id); animating = false; });
}
const AUTOPLAY_MS = 800;                                   // sampling animations start once the camera has moved in
function later(ms, f) { const id = setTimeout(f, ms); cleanups.push(() => clearTimeout(id)); }
const predicted = () => Object.fromEntries(S.moved.map((k) => [k, S.hinges[k].angle]));
const closedState = () => Object.fromEntries(S.moved.map((k) => [k, 0]));

// smooth camera moves between steps
let camAnim = null;
// the step cameras are framed for the wide desktop card, so a narrower card (a phone) backs the camera off
function fit(pos, target) {
  const t = new THREE.Vector3(...target), p = new THREE.Vector3(...pos);
  const k = Math.min(1.9, Math.max(1, Math.pow((16 / 9) / camera.aspect, 0.9)));
  return p.sub(t).multiplyScalar(k).add(t);
}
function flyTo(pos, target) {
  zoom.cancel();
  camAnim = { p0: camera.position.clone(), t0: controls.target.clone(), p1: fit(pos, target), t1: new THREE.Vector3(...target), s: performance.now() };
}

// ------------------------------------------------------------------ steps
const state = {};
let cleanups = [];
const A_PARTS = () => S.parts.A, B_PARTS = () => S.parts.U;

const STEPS = [
  {
    group: 'Generate', title: 'Input and part-tagged tokens', short: 'One photo and a mask per part. Every part gets its own copy of the image tokens, tagged with its mask.', kicker: 'Rest-state photo, part masks and tagged tokens',
    text: 'ArtReveal starts from one rest-state photo and a 2D mask for every visible part. DINOv2 turns the photo into 37 × 37 patch tokens, and every part receives its own copy of them, tagged with one learned embedding inside its mask and another outside it. The flow carries no part index, so this tag is the only signal that tells the parts apart.',
    cam: [[-0.05, 0.4, 3.0], [-0.1, 0.02, 0.6]], show: ['photo', 'tokens', 'tagcards'], legend: A_PARTS,
    enter() {
      const ph = L.photo.userData, tok = L.tokens.userData.im, base = L.tokens.children[0], cards = L.tagcards.userData.cards;
      const PH = ['Photo', 'Part masks', '37 × 37 tokens', 'One tagged copy per part'];
      const chips = PH.map((t, k) => el('span', { class: 'p3d-phase' }, el('b', {}, String(k + 1)), t));
      const phase = (k) => chips.forEach((c, j) => { c.classList.toggle('is-on', j === k); c.classList.toggle('is-done', j < k); });
      let token = 0;
      const tween = (ms, f, tk) => new Promise((res) => {
        const t0 = performance.now(); let id;
        const st = () => { if (tk !== token) return res(false); const k = Math.min(1, (performance.now() - t0) / ms); f(0.5 - 0.5 * Math.cos(Math.PI * k)); if (k < 1) id = requestAnimationFrame(st); else res(true); };
        id = requestAnimationFrame(st); cleanups.push(() => cancelAnimationFrame(id));
      });
      const pause = (ms, tk) => new Promise((res) => later(ms, () => res(tk === token)));
      const home = base.position.clone(), right = new THREE.Vector3(1, 0, 0).applyQuaternion(base.quaternion), back = new THREE.Vector3(0, 0, -1).applyQuaternion(base.quaternion);
      const target = (i) => home.clone().addScaledVector(right, 0.78 * (i + 1) + 0.1).addScaledVector(back, 0.02 * (i + 1));
      // frame the photo card and the row of tagged copies, looking straight at them
      const mid = home.clone().add(target(cards.length - 1)).multiplyScalar(0.5);
      const front = new THREE.Vector3(0, 0, 1).applyQuaternion(base.quaternion);
      const span = home.distanceTo(target(cards.length - 1)) + 0.9;
      const dist = Math.max(2.2, span / 2 / Math.tan(THREE.MathUtils.degToRad(35) / 2) / Math.max(0.6, camera.aspect) * 1.1);
      this.cam = [mid.clone().addScaledVector(front, dist).add(new THREE.Vector3(0, 0.25, 0)).toArray(), mid.toArray()];
      const reset = () => {
        ph.photo.material.opacity = 1; ph.masks.material.opacity = 0; L.photo.visible = true;
        L.tokens.visible = false; layTokens(tok, 0); paintTokens(tok, 'pca');
        cards.forEach(({ card, lab }) => { card.position.copy(home); card.scale.setScalar(1); card.visible = false; lab.visible = false; });
      };
      const run = async () => {
        const tk = ++token; reset(); phase(0);
        if (!await pause(900, tk)) return;
        phase(1); if (!await tween(1100, (e) => { ph.masks.material.opacity = 0.9 * e; }, tk)) return;
        if (!await pause(500, tk)) return;
        phase(2); L.tokens.visible = true;
        if (!await tween(1600, (e) => { layTokens(tok, e); ph.photo.material.opacity = 1 - e; ph.masks.material.opacity = 0.9 * (1 - e); }, tk)) return;
        L.photo.visible = false;
        if (!await pause(400, tk)) return;
        phase(3);
        for (const [i, c] of cards.entries()) {
          c.card.visible = true; const to = target(i);
          if (!await tween(900, (e) => { c.card.position.lerpVectors(home, to, e); c.card.scale.setScalar(1 - 0.18 * e); }, tk)) return;
          c.lab.visible = true;
          if (!await pause(250, tk)) return;
        }
        phase(4);
      };
      cleanups.push(() => { token++; reset(); L.photo.visible = true; ph.masks.material.opacity = 1; layTokens(tok, 1); });
      ui.controls.append(el('div', { class: 'p3d-phases' }, ...chips), el('div', { class: 'p3d-btns' }, button('▶  Replay', run, true)));
      reset(); later(AUTOPLAY_MS, run);
    },
  },
  {
    group: 'Generate', title: 'Stage 1 · Sparse structure flow', short: 'All parts form jointly from noise, one 16³ structure latent each.', kicker: 'All parts are generated jointly',
    text: 'The part-wise sparse structure (SS) flow denoises one 16³ latent per part. The tokens of all parts form one sequence in self-attention, so the parts attend to each other in every block. Shown is the 64³ occupancy decoded at every sampling step, coloured by part.',
    cam: [[1.5, 0.7, 2.2], [0, 0, 0]], show: ['vox', 'frame'], legend: A_PARTS,
    enter() {
      const T = S.vox.A.length - 1;
      const s = slider('Sampling step', { min: 0, max: T, step: 1, value: 0, fmt: (v) => `${v} / ${T}`, play: 140 }, (v) => showVoxels('A', v));
      showVoxels('A', 0); ui.controls.append(s); later(AUTOPLAY_MS, s.autoplay);
    },
  },
  {
    group: 'Generate', title: 'Stage 2 · Structured latent flow', short: 'A second flow adds geometry and appearance on that structure.', kicker: 'Geometry and appearance of every part',
    text: 'The part-wise structured latent (SLat) flow then denoises a feature at every occupied voxel, for each part and for the whole object, again as one sequence. The latents decode to 3D Gaussians or textured meshes. Shown are the part meshes decoded at a few sampling steps.',
    cam: [[1.5, 0.7, 2.2], [0, 0, 0]], show: ['slat'], legend: A_PARTS,
    enter() {
      const steps = S.slat_steps, last = steps.length - 1;
      const set = (i) => showSlat('A', steps[i]);
      const s = slider('Sampling step', { min: 0, max: last, step: 1, value: 0, fmt: (i) => `${steps[i]} / ${steps[last]}`, play: 450 }, set);
      ui.controls.append(s); set(0);
      const go_ = cur; preloadSlat('A').then(() => { if (cur === go_) later(AUTOPLAY_MS, s.autoplay); });
    },
  },
  {
    group: 'Generate', title: 'Articulation head', short: 'A head predicts every joint. The inside is still a guess.', kicker: 'Joints of the initial asset A',
    text: 'An articulation head reads the part tokens of the last sampling step. It predicts the part type, joint type and range of every part from its pooled feature, and the axis origin and direction by attending to its tokens. The interior behind the doors is only a guess, since the photo never showed it. The latents of A are cached for later updates.',
    cam: [[1.7, 0.6, 2.0], [0, 0, 0]], show: ['meshA', 'axesA'], legend: A_PARTS,
    enter() {
      const vals = Object.fromEntries(movable('A').map((k) => [k, J('A', k).hi * 0.45]));
      const pose = () => poseAsset('A', vals); pose();
      ui.controls.append(partSliders('A', vals, pose)); opt(toggle('Show joint axes', true, (v) => { L.axesA.visible = v; }));
    },
  },
  {
    group: 'Update', title: 'Latent articulation state estimation', short: 'From a close-up, the cached latents predict how far each part is opened.', kicker: 'How far is each part opened in the close-up?',
    text: 'An agent opens the doors and takes a close-up. An open branch of the articulation head lets the cached part tokens of A attend to the tagged tokens of the close-up, and predicts a correction of every joint together with the state q̂ of the part, a normalized opening value. No external pose estimator or optimization is needed. The arcs show the predicted states. The close-up camera is placed by the registration of the next step.',
    cam: [[-1.5, 1.0, 2.3], [0.15, 0, 0.5]], show: ['meshA', 'closeup', 'refined', 'pred'], legend: A_PARTS,
    enter() {
      const vals = closedState();
      const pose = () => poseAsset('A', vals, true); pose();
      const sl = partSliders('A', vals, pose, { refined: true });
      L.refined.userData.old.visible = true;
      ui.controls.append(sl,
        el('div', { class: 'p3d-btns' },
          button('Set to predicted state', () => animateParts(sl, vals, predicted()), true),
          button('Close all', () => animateParts(sl, vals, closedState()))),
        toggle('View through the close-up camera', false, closeupView));
      opt(toggle('Show predicted states', true, (v) => { L.pred.visible = v; }),
        toggle('Show joints of A before correction (dashed)', true, (v) => { L.refined.userData.old.visible = v; }));
      later(900, () => animateParts(sl, vals, predicted(), 1600));
    },
  },
  {
    group: 'Update', title: 'Registration', short: 'A mask fit and PnP place the asset in the frame of the known cameras.', kicker: 'Where were the photos taken, in the frame of A?',
    text: 'To use the close-up in 3D, its camera must be known in the frame of A. The camera poses of both photos are known, for example from the SLAM of a robot or the AR tracking of a phone, and A is registered to them with a similarity transform of scale, rotation and translation. A mask fit aligns the part silhouettes of A with the masks, and PnP on RoMa matches between renders of A and both photos refines it, using only the parts that have not moved. Here A stays fixed and the two cameras move. Look through a camera to see the alignment improve.',
    cam: [[-0.6, 1.3, 3.1], [0.3, -0.05, 0.6]], show: ['meshA', 'reg'], legend: A_PARTS,
    enter() {
      const R = S.registration, st = R.stages, last = st.length - 1, rigs = L.reg.userData;
      let i = 0, view = 'free';
      const opts = { masks: true, rays: true };
      const readout = el('div', { class: 'p3d-readout' });
      const info = (s) => s.kind === 'maskfit'
        ? `Mean part IoU of the silhouettes with the masks is ${s.rest_iou.toFixed(2)} on the rest photo and ${s.closeup_iou.toFixed(2)} on the close-up.`
        : s.px_before != null
          ? `Median reprojection error ${s.px_before.toFixed(1)} → ${s.px.toFixed(1)} px over ${s.matches[0]} and ${s.matches[1]} RoMa matches, scale ${s.scale.toFixed(2)}.`
          : `Median reprojection error ${s.px.toFixed(1)} px before the first PnP round.`;
      const draw = () => {
        const s = st[i], fit = s.kind === 'maskfit', round = fit ? null : (s.px_before == null ? 0 : i - 12);
        rigs.rest.userData.set(s.rest); rigs.closeup.userData.set(s.closeup);
        readout.replaceChildren(el('b', {}, i === last ? 'Registered · ' : `${s.label} · `), info(s),
          el('span', { class: 'p3d-readout-note' }, fit
            ? ' Each photo shows its part masks (filled) and A rendered back through the candidate camera (outlines). The mask fit picks the camera where they overlap best.'
            : ' Red dots are points of A seen at matched pixels of its render, and orange lines are rays through the matched photo pixels. The solve moves the cameras until the rays pass through their points.'));
        // A as the registration sees it: closed for the rest photo, opened as predicted for the close-up
        for (const k of ['rest', 'closeup']) {
          rigs[k].userData.masks.visible = fit && opts.masks; rigs[k].userData.outline.visible = fit && opts.masks;
          if (fit && opts.masks) { poseAsset('A', k === 'closeup' ? predicted() : closedState(), true); renderSilhouette(rigs[k]); }
        }
        showMatches(opts.rays ? round : null, s);
        silhouettes(fit && view !== 'free');
        // A as the registration sees it: closed, except when compared with the opened close-up
        poseAsset('A', view === 'closeup' ? predicted() : closedState(), true);
        for (const k of ['rest', 'closeup']) {
          const r = rigs[k], on = view === k;
          r.visible = view === 'free' || on;                    // the other camera's photo would block the view
          r.userData.photo.material.opacity = on ? 0.5 : (round != null ? 0.25 : 0.92); r.userData.lines.visible = !on; r.userData.dot.visible = !on;
        }
        viewThrough(view === 'free' ? null : rigs[view].userData.info);
      };
      cleanups.push(() => { silhouettes(false); showMatches(null); for (const k of ['rest', 'closeup']) { rigs[k].visible = true; rigs[k].userData.photo.material.opacity = 0.92; rigs[k].userData.lines.visible = true; rigs[k].userData.dot.visible = true; } viewThrough(null); });
      const rs = slider('Registration', { min: 0, max: last, step: 1, value: i, fmt: (v) => (v < 10 ? `fit ${v + 1}` : v === 10 ? 'fit' : v === 11 ? 'PnP init' : `PnP ${v - 11}`), play: 450 }, (v) => { i = v; draw(); });
      later(AUTOPLAY_MS, rs.autoplay);
      ui.controls.append(
        rs,
        choice('View', [['free', 'Free'], ['rest', 'Rest camera'], ['closeup', 'Close-up camera']], view, (v) => { view = v; draw(); }),
        readout);
      opt(toggle('Show part masks (mask fit)', true, (v) => { opts.masks = v; draw(); }),
        toggle('Show match rays (PnP)', true, (v) => { opts.rays = v; draw(); }));
      draw();
    },
  },
  {
    group: 'Update', title: 'Kinematics-aware pixel-to-3D alignment', short: 'Each part opens to its predicted state, samples the close-up, and carries the features back to rest as its feature block.', kicker: 'Every token samples the pixel it depicts',
    text: 'Cross-attention alone leaves the 2D-3D correspondence implicit, so a revealed shelf could appear at the wrong height. Every token is therefore posed by its part’s estimated state about the corrected joint, projected into the registered close-up, and samples the tagged close-up feature at its pixel, which every transformer block adds. The asset itself is still generated at rest. The cubes show the PCA colour of the DINOv2 feature they sample. Move a part away from its predicted state and its tokens sample the wrong pixels.',
    cam: [[-1.7, 1.0, 2.2], [0.15, 0, 0.45]], show: ['cells', 'closeup', 'refined'], legend: A_PARTS,
    enter() {
      const o = { stage: 'ss', vis: { 0: true, 1: true, 2: true, 3: true, 4: true }, vals: closedState(), mode: 'feature', rays: true,
        resample: true, full: true, ghosts: true, reveal: 0, rayWin: null };
      const draw = () => drawCells(o);
      L.refined.userData.old.visible = false;
      // ---- the sequence: closed, opened to the predicted state, sampled by a sweep over the close-up, carried back to rest
      const PH = ['Closed', 'Open to the predicted state', 'Sample the close-up', 'Back to rest', 'Feature blocks s'];
      const chips = PH.map((t, k) => el('span', { class: 'p3d-phase' }, el('b', {}, String(k + 1)), t));
      const phases = el('div', { class: 'p3d-phases' }, ...chips);
      const phase = (k) => chips.forEach((c, j) => { c.classList.toggle('is-on', j === k); c.classList.toggle('is-done', j < k); });
      let token = 0, seq = false;
      const alive = (tk) => tk === token;
      const tween = (ms, f, tk) => new Promise((res) => {
        const t0 = performance.now(); let id;
        const stepf = () => {
          if (!alive(tk)) return res(false);
          const k = Math.min(1, (performance.now() - t0) / ms); f(0.5 - 0.5 * Math.cos(Math.PI * k));
          if (k < 1) id = requestAnimationFrame(stepf); else res(true);
        };
        id = requestAnimationFrame(stepf); cleanups.push(() => cancelAnimationFrame(id));
      });
      const pause = (ms, tk) => new Promise((res) => later(ms, () => res(alive(tk))));
      const moveParts = (target, ms, tk) => {
        const from = { ...o.vals };
        return tween(ms, (e) => { for (const k in target) sl.set(k, from[k] + (target[k] - from[k]) * e); }, tk);
      };
      const run = async () => {
        const tk = ++token; seq = true;
        Object.assign(o, { resample: true, reveal: 0, rayWin: null, extract: 0 });
        for (const k in closedState()) sl.set(k, 0);
        phase(0); draw(); flyTo(...STEPS[cur].cam);
        if (!await pause(900, tk)) return;
        phase(1); if (!await moveParts(predicted(), 1500, tk)) return;
        draw(); o.resample = false;                        // pixels are fixed by the predicted pose from here on
        phase(2);
        if (!await tween(2600, (e) => { o.reveal = e; o.rayWin = [e - 0.12, e]; draw(); }, tk)) return;
        o.rayWin = null; o.reveal = 1; draw();
        if (!await pause(500, tk)) return;
        phase(3); if (!await moveParts(closedState(), 1600, tk)) return;
        if (!await pause(400, tk)) return;
        phase(4); flyTo([-1.55, 0.75, 2.75], [-0.5, -0.02, 0.15]);
        if (!await tween(2200, (e) => { o.extract = e; draw(); }, tk)) return;
        phase(5); seq = false;
      };
      cleanups.push(() => { token++; });
      const sl = partSliders('A', o.vals, () => {
        if (!seq) { o.resample = true; o.reveal = 1; o.rayWin = null; o.extract = 0; }
        draw();
      }, { refined: true });
      // dragging a slider stops the sequence and goes back to live sampling
      sl.addEventListener('pointerdown', () => {
        if (seq || o.extract) { token++; seq = false; Object.assign(o, { resample: true, reveal: 1, rayWin: null, extract: 0 }); phase(-1); draw(); }
      });
      const box = el('div', { class: 'p3d-sub' });
      const build = () => {
        const slots = S.cells.filter((c) => c.stage === o.stage).map((c) => c.slot);
        legend(slots);
        box.replaceChildren(
          el('div', { class: 'p3d-row p3d-choice' }, el('label', {}, 'Parts'),
            ...slots.map((k) => toggle(el('span', { class: 'p3d-part' }, el('i', { style: `background:${css(k)}` }), partName(k)), o.vis[k],
              (v) => { o.vis[k] = v; draw(); }))),
          o.stage === 'ss' ? toggle('Show the full 16³ grid of each part', o.full, (v) => { o.full = v; draw(); }) : '');
        later(AUTOPLAY_MS, run);
      };
      ui.controls.append(
        choice('', [['ss', 'SS · 16³ cells'], ['slat', 'SLat · 32³ tokens']], o.stage, (v) => { o.stage = v; token++; build(); }),
        phases, sl,
        el('div', { class: 'p3d-btns' }, button('▶  Replay', run, true)));
      opt(box,
        choice('Colour', [['feature', 'Sampled feature'], ['photo', 'Photo colour'], ['part', 'Part']], o.mode, (v) => { o.mode = v; draw(); }),
        toggle('Show rays', true, (v) => { o.rays = v; draw(); }),
        toggle('Show part ghosts', true, (v) => { o.ghosts = v; draw(); }));
      draw(); build();
    },
  },
  {
    group: 'Update', title: 'Exterior-anchored flow matching', short: 'Sampling starts from the visible exterior of A. Only the rest is regenerated.', kicker: 'Keep what is seen, regenerate the rest',
    text: 'An update keeps what has already been observed. For every part, the exterior mask m marks the voxels of the rest-state geometry of A that are visible from any of 100 directions around the asset, whether or not a photo shows them. Sampling starts from ε′ = m ⊙ x + (1 − m) ⊙ ε instead of pure noise. In the SS stage the anchor x is the re-encoded visible voxels of the part, and in the SLat stage it is the structured latent of A at the voxels of the new structure that coincide with its visible voxels. The interior and the new drawer slots start from noise and follow the close-up. Drag the blue frame in the view to cut into the asset.',
    cam: [[1.4, 0.8, 2.3], [0, 0, 0]], show: ['vox', 'dirs', 'slat', 'anchorVox', 'section'], legend: B_PARTS,
    enter() {
      const T = S.vox.U.length - 1, steps = S.slat_steps, last = steps.length - 1;
      const o = { stage: 'ss', t: 0, si: 0, anc: true, sec: true, dirs: false };
      const box = el('div', { class: 'p3d-sub' }), obox = el('div', { class: 'p3d-sub' });
      const draw = () => {
        const cz = o.sec ? section.z : null;
        L.section.visible = o.sec;
        L.vox.visible = o.stage === 'ss'; L.dirs.visible = o.stage === 'ss' && o.dirs;
        // the anchor is where sampling starts: shown at step 0, then faded out as the generation proceeds
        L.slat.visible = o.stage === 'slat'; L.anchorVox.visible = o.stage === 'slat' && o.anc && o.si === 0;
        if (o.stage === 'ss') showVoxels('U', o.t, { anchor: o.anc ? 0.85 * Math.max(0, 1 - o.t / 3) : 0, cutZ: cz });
        else { applyClip(cz != null); showAnchorVox(cz); }
      };
      const loadSlat = () => showSlat('U', steps[o.si]).then(draw);
      const build = () => {
        if (o.stage === 'ss') {
          o.t = 0; if (o.play) o.play.stop();
          const s = o.play = slider('Sampling step', { min: 0, max: T, step: 1, value: 0, fmt: (v) => `${v} / ${T}`, play: 140 }, (v) => { o.t = v; draw(); });
          box.replaceChildren(s); later(AUTOPLAY_MS, s.autoplay);
          obox.replaceChildren(toggle('Show the anchor at the start', o.anc, (v) => { o.anc = v; draw(); }),
            toggle('Show the 100 directions', o.dirs, (v) => { o.dirs = v; draw(); }));
          draw();
        } else {
          o.si = 0; if (o.play) o.play.stop();
          const s = o.play = slider('Sampling step', { min: 0, max: last, step: 1, value: 0, fmt: (i) => `${steps[i]} / ${steps[last]}`, play: 450 }, (i) => { o.si = i; loadSlat(); });
          box.replaceChildren(s);
          const here = cur; preloadSlat('U').then(() => { if (cur === here && o.play === s && o.stage === 'slat') later(AUTOPLAY_MS, s.autoplay); });
          obox.replaceChildren(toggle('Show the anchor at the start', o.anc, (v) => { o.anc = v; draw(); }));
          loadSlat();
        }
      };
      section.onChange = draw;
      cleanups.push(() => { section.onChange = null; applyClip(false); });
      ui.controls.append(choice('', [['ss', 'SS · occupancy'], ['slat', 'SLat · meshes']], o.stage, (v) => { o.stage = v; build(); }), box);
      opt(obox, toggle('Cut with the section plane', true, (v) => { o.sec = v; draw(); }));
      ui.legend.append(el('span', {}, el('i', { style: `background:rgb(${S.anchor_color.map((v) => Math.round(v * 255))})` }), 'anchored'));
      build();
    },
  },
  {
    group: 'Update', title: 'Updated asset B', short: 'The updated asset, with the revealed drawers as new articulated parts.', kicker: 'Revealed drawers with their own joints',
    text: 'The articulation head runs on the updated structured latent. The joints are predicted again on the updated asset, and the drawers behind the doors appear as new parts with prismatic joints. B becomes the current asset for the next observation.',
    cam: [[1.6, 0.6, 2.1], [0, 0, 0]], show: ['meshU', 'axesU'], legend: B_PARTS,
    enter() {
      const vals = Object.fromEntries(movable('U').map((k) => [k, J('U', k).lo]));     // starts closed, then animates
      let axes = true, cmp = false;
      const pose = () => {
        poseAsset('U', vals);
        poseAsset('A', Object.fromEntries(movable('A').map((k) => [k, Math.min(vals[k] ?? 0, J('A', k).hi)])));
      };
      const vis = () => {
        L.meshA.visible = cmp; L.meshU.visible = !cmp; L.axesU.visible = axes && !cmp; L.axesA.visible = axes && cmp;
        showArrows('U', axes); legend(cmp ? A_PARTS() : B_PARTS());
      };
      pose(); vis();
      const sl = partSliders('U', vals, pose);
      // articulation: every joint opens one after the other (doors first, then what they reveal), holds, then closes
      const order = movable('U').sort((a, b) => (J('U', a).type === 'revolute' ? 0 : 1) - (J('U', b).type === 'revolute' ? 0 : 1) || a - b);
      const openTo = (k) => { const jt = J('U', k); return jt.lo + (jt.hi - jt.lo) * (jt.type === 'revolute' ? 0.75 : 0.85); };
      let token = 0;
      const move = (k, to, ms, tk) => new Promise((res) => {
        const from = vals[k], t0 = performance.now(); let id;
        const f = () => { if (tk !== token) return res(false); const x = Math.min(1, (performance.now() - t0) / ms), e = 0.5 - 0.5 * Math.cos(Math.PI * x);
          sl.set(k, from + (to - from) * e); if (x < 1) id = requestAnimationFrame(f); else res(true); };
        id = requestAnimationFrame(f); cleanups.push(() => cancelAnimationFrame(id));
      });
      const wait = (ms, tk) => new Promise((res) => later(ms, () => res(tk === token)));
      const run = async () => {
        const tk = ++token;
        for (const k of order) if (!await move(k, J('U', k).lo, 300, tk)) return;
        for (const k of order) { if (!await move(k, openTo(k), 900, tk)) return; if (!await wait(150, tk)) return; }
        if (!await wait(1200, tk)) return;
        for (const k of [...order].reverse()) { if (!await move(k, J('U', k).lo, 700, tk)) return; }
      };
      sl.addEventListener('pointerdown', () => { token++; });          // dragging a slider takes over
      cleanups.push(() => { token++; });
      ui.controls.append(sl, el('div', { class: 'p3d-btns' }, button('▶  Play articulation', run, true)),
        toggle('Compare with A', false, (v) => { cmp = v; vis(); }));
      later(AUTOPLAY_MS + 300, run);
      opt(toggle('Show joint axes', true, (v) => { axes = v; vis(); }));
    },
  },
];

let cur = -1;
function go(i) {
  i = Math.max(0, Math.min(STEPS.length - 1, i));
  cleanups.forEach((f) => f()); cleanups = [];
  cur = i; const s = STEPS[i];
  for (const k in L) L[k].visible = s.show.includes(k);
  if (viewInfo) closeupView(false);
  camera.fov = 35; camera.updateProjectionMatrix();
  showArrows('A', true); showArrows('U', true); L.refined.userData.old.visible = true;
  L.closeup.userData.photo.material.map = L.closeup.userData.tex; L.closeup.userData.photo.material.needsUpdate = true;
  ui.controls.replaceChildren(); ui.options.replaceChildren();
  ui.kicker.textContent = `${s.group === 'Generate' ? 'Generate' : 'Update'} · ${i + 1} of ${STEPS.length}`;
  ui.title.textContent = s.title; ui.text.textContent = s.short; ui.detail.textContent = s.text;
  ui.prev.disabled = i === 0; ui.next.disabled = i === STEPS.length - 1;
  ui.steps.querySelectorAll('.p3d-dot').forEach((b, j) => {
    b.classList.toggle('is-on', j === i); b.replaceChildren(String(j + 1), ...(j === i ? [el('span', { class: 'p3d-dot-t' }, ` · ${STEPS[j].title}`)] : []));
    if (j === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  });
  legend(s.legend());
  s.enter();
  ui.optBtn.hidden = !ui.options.childElementCount; ui.options.hidden = true; ui.optBtn.setAttribute('aria-expanded', 'false');
  flyTo(...s.cam);
}

function buildNav() {
  ui.prev = el('button', { type: 'button', class: 'p3d-arrow', 'aria-label': 'Previous step', onclick: () => go(cur - 1) }, '←');
  ui.next = el('button', { type: 'button', class: 'p3d-arrow', 'aria-label': 'Next step', onclick: () => go(cur + 1) }, '→');
  ui.steps.append(ui.prev);
  for (const group of ['Generate', 'Update']) {
    const pill = el('div', { class: 'p3d-pill' }, el('span', { class: 'p3d-pill-label' }, group));
    STEPS.forEach((s, i) => { if (s.group === group) pill.append(el('button', { type: 'button', class: 'p3d-dot', title: s.title, onclick: () => go(i) }, String(i + 1))); });
    ui.steps.append(pill);
  }
  ui.steps.append(ui.next);
  root.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 'ArrowRight') go(cur + 1); else if (e.key === 'ArrowLeft') go(cur - 1);
  });
}

// ------------------------------------------------------------------ boot
async function boot() {
  const get = (f) => fetch(url(f)).then((r) => { if (!r.ok) throw new Error(f); return r.arrayBuffer(); });
  S = await fetch(url('scene.json')).then((r) => r.json());
  const pixels = (f) => new Promise((res, rej) => {
    const im = new Image(); im.onload = () => {
      const c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
      const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0); res(x.getImageData(0, 0, im.width, im.height));
    }; im.onerror = rej; im.src = url(f);
  });
  const [vA, vU, cells, closeup] = await Promise.all([get('vox_A.bin'), get('vox_U.bin'), get('cells.bin'), pixels('closeup_rgb.png')]);
  bins.vox_A = new Uint8Array(vA); bins.vox_U = new Uint8Array(vU); bins.cells = cells; bins.closeup = closeup;
  buildFrame(); buildPhoto(); buildTokens(); buildTagCards(); buildVoxels(); layer('slat');
  buildAxes('A'); buildAxes('U'); buildRefined(); buildCloseup(); buildCells(); buildDirs(); buildReg(); buildSection(); buildAnchorVox();
  await Promise.all([buildAsset('A'), buildAsset('U')]);
  buildPred();
  buildNav();
  ui.loading.hidden = true;
  if (new URLSearchParams(location.search).has('debug')) {        // ?debug: screen position of the section grip, for tests
    window.p3dDebug = { grip: () => { const v = L.section.userData.pick[4].getWorldPosition(new THREE.Vector3()).project(camera), r = renderer.domElement.getBoundingClientRect();
      return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height }; }, z: () => section.z };
  }
  const q = +new URLSearchParams(location.search).get('step');   // ?step=N opens step N (1-based)
  go(q ? q - 1 : 0);
}

renderer.setAnimationLoop(() => {
  if (camAnim) {
    const k = Math.min(1, (performance.now() - camAnim.s) / 900), e = 0.5 - 0.5 * Math.cos(Math.PI * k);
    camera.position.lerpVectors(camAnim.p0, camAnim.p1, e); controls.target.lerpVectors(camAnim.t0, camAnim.t1, e);
    if (k >= 1) camAnim = null;
  }
  zoom.step();
  if (!viewInfo) controls.update();
  renderer.render(scene, camera);
});
resize();
boot().catch((e) => { ui.loading.textContent = 'The 3D viewer could not be loaded.'; console.error(e, e && e.target && e.target.src, e && e.stack); });
