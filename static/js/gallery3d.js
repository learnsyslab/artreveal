// Results gallery: one 3D card for the selected object (A or B, per-part articulation, the two registered cameras with
// their photos) and a grid of tiles. Data from tools/build_gallery.py; every object loads only when it is opened.
// All geometry, joints and cameras share the y-up frame of the part GLBs.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { smoothZoom } from './zoom.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';   // GLBs are meshopt-compressed (tools/compress_glbs.sh)

const root = document.getElementById('gal');
if (root) {
  const VER = new URL(import.meta.url).searchParams.get('v') || '';
  const BASE = 'static/gallery/';
  const url = (f) => BASE + f + (VER ? `?v=${VER}` : '');
  const $ = (s) => root.querySelector(s);
  const ui = { canvas: $('.gal-canvas'), loading: $('.gal-loading'), grid: $('.gal-grid'), title: $('.gal-title'), text: $('.gal-text'),
    controls: $('.gal-controls'), options: $('.gal-options'), optBtn: $('.gal-opt-btn'), kicker: $('.gal-kicker') };
  const el = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
    e.append(...kids); return e;
  };

  // ---------------------------------------------------------------- renderer
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2)); renderer.outputColorSpace = THREE.SRGBColorSpace;
  ui.canvas.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 60);
  const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true; controls.minDistance = 0.4; controls.maxDistance = 12;
  const zoom = smoothZoom(controls, camera, renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb8c0cc, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(2, 3, 2.5); scene.add(sun);
  const fill = new THREE.DirectionalLight(0xffffff, 0.6); fill.position.set(-2, 1, -1.5); scene.add(fill);
  const floor = new THREE.Mesh(new THREE.CircleGeometry(1.8, 64), new THREE.MeshBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.05 }));
  floor.rotation.x = -Math.PI / 2; scene.add(floor);
  const resize = () => { const w = ui.canvas.clientWidth, h = ui.canvas.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); };
  new ResizeObserver(resize).observe(ui.canvas);
  let fly = null;
  const flyTo = (pos, tgt) => { zoom.cancel(); fly = { p0: camera.position.clone(), t0: controls.target.clone(), p1: pos, t1: tgt, s: performance.now() }; };
  let visible = false;
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(root);
  renderer.setAnimationLoop(() => {
    if (!visible) return;
    if (fly) {
      const k = Math.min(1, (performance.now() - fly.s) / 900), e = 0.5 - 0.5 * Math.cos(Math.PI * k);
      camera.position.lerpVectors(fly.p0, fly.p1, e); controls.target.lerpVectors(fly.t0, fly.t1, e); if (k >= 1) fly = null;
    }
    zoom.step();
    controls.update(); renderer.render(scene, camera);
  });

  // ---------------------------------------------------------------- objects
  const gltf = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder), tex = new THREE.TextureLoader();
  const PAL = ['#9e9ea8', '#4dad80', '#d99e4d', '#b373bf', '#66b3bf', '#c9726b', '#7a8fd1', '#c4b25e', '#6fa88f', '#a98bd6'];
  const world = new THREE.Group(); scene.add(world);
  const cache = new Map();
  async function loadObject(id) {
    if (cache.has(id)) return cache.get(id);
    const p = (async () => {
      const meta = await fetch(url(`${id}/meta.json`)).then((r) => r.json());
      const build = async (tag) => {
        const g = new THREE.Group(); g.userData.parts = [];
        await Promise.all(meta[tag].map(async (part) => {
          const s = (await gltf.loadAsync(url(`${id}/${part.file}`))).scene;
          const dbl = new URLSearchParams(location.search).get('side') === 'double';   // ?side=double: diagnostics
          s.traverse((o) => { if (o.isMesh && o.material) { o.material.metalness = 0; o.material.roughness = 0.8; if (dbl) o.material.side = THREE.DoubleSide; } });
          const pivot = new THREE.Group(); pivot.matrixAutoUpdate = false; pivot.add(s); g.add(pivot);
          s.updateMatrixWorld(true);
          g.userData.parts.push({ ...part, pivot, box: new THREE.Box3().setFromObject(s) });   // the part's box at rest
        }));
        g.userData.parts.sort((a, b) => a.id - b.id);
        return g;
      };
      const [A, B] = await Promise.all([build('A'), build('B')]);
      return { meta, A, B, rigs: meta.cameras ? buildRigs(id, meta.cameras) : null };
    })();
    cache.set(id, p); return p;
  }
  const V = (a) => new THREE.Vector3(...a);
  function jointMatrix(j, v) {
    const m = new THREE.Matrix4(); if (!j) return m;
    const d = V(j.dir).normalize();
    if (j.type === 'prismatic') return m.makeTranslation(d.x * v, d.y * v, d.z * v);
    const o = V(j.origin);
    return m.makeTranslation(o.x, o.y, o.z).multiply(new THREE.Matrix4().makeRotationAxis(d, THREE.MathUtils.degToRad(v)))
      .multiply(new THREE.Matrix4().makeTranslation(-o.x, -o.y, -o.z));
  }
  function pose(g, vals) {
    for (const p of g.userData.parts) { p.pivot.matrix.copy(jointMatrix(p.joint, vals[p.id] ?? 0)); p.pivot.matrixWorldNeedsUpdate = true; }
  }
  function axes(g) {
    const out = new THREE.Group();
    for (const p of g.userData.parts) {
      if (!p.joint) continue;
      const d = V(p.joint.dir).normalize(), o = V(p.joint.origin), c = new THREE.Color(PAL[p.id % PAL.length]);
      if (p.joint.type === 'prismatic') {
        const box = p.box, ctr = box.getCenter(new THREE.Vector3()), sz = box.getSize(new THREE.Vector3());
        const ar = new THREE.ArrowHelper(d, ctr.addScaledVector(d, Math.abs(d.dot(sz)) / 2 + 0.005), 0.2, c, 0.06, 0.04);
        ar.traverse((x) => { if (x.material) { x.material.depthTest = false; x.renderOrder = 5; } });
        p.pivot.add(ar);                                              // moves with its part
      } else {
        // only as long as its own part along the axis (plus a margin): a hinge line for a door, a short pin for a knob
        let t0 = Infinity, t1 = -Infinity; const q = new THREE.Vector3();
        for (let i = 0; i < 8; i++) {
          q.set(i & 1 ? p.box.max.x : p.box.min.x, i & 2 ? p.box.max.y : p.box.min.y, i & 4 ? p.box.max.z : p.box.min.z);
          const t = q.sub(o).dot(d); t0 = Math.min(t0, t); t1 = Math.max(t1, t);
        }
        const m = Math.max(0.03, 0.12 * (t1 - t0)); t0 -= m; t1 += m;
        const a = o.clone().addScaledVector(d, t0), b = o.clone().addScaledVector(d, t1);
        const thin = t1 - t0 < 0.25 ? 0.004 : 0.007;
        const tube = new THREE.Mesh(new THREE.CylinderGeometry(thin, thin, a.distanceTo(b), 10), new THREE.MeshBasicMaterial({ color: c }));
        tube.position.copy(a).add(b).multiplyScalar(0.5); tube.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d); out.add(tube);
      }
    }
    return out;
  }
  function buildRigs(id, cams) {
    const g = new THREE.Group();
    for (const [k, c] of Object.entries(cams)) {
      const cam = V(c.cam), C = c.corners.map(V), s = 0.55;  // the photo sits close to its camera, clear of the object
      const P = C.map((x) => cam.clone().add(x.clone().sub(cam).multiplyScalar(s)));
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute([...P[3].toArray(), ...P[2].toArray(), ...P[1].toArray(), ...P[0].toArray()], 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2)); geo.setIndex([0, 1, 2, 0, 2, 3]);
      const t = tex.load(url(`${id}/${c.photo || (k === 'closeup' ? 'closeup.jpg' : 'rest.jpg')}`)); t.colorSpace = THREE.SRGBColorSpace;
      const photo = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: t, transparent: true, opacity: 0.95, side: THREE.DoubleSide }));
      const pts = []; for (const p of P) pts.push(cam, p); for (let i = 0; i < 4; i++) pts.push(P[i], P[(i + 1) % 4]);
      const col = k === 'closeup' ? 0x1d1d1f : 0x86868b;          // the close-up dark, the rest views grey
      const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: col }));
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.014, 12, 8), new THREE.MeshBasicMaterial({ color: col })); dot.position.copy(cam);
      const rig = new THREE.Group(); rig.add(photo, lines, dot); rig.userData = { kind: k, photo }; g.add(rig);
    }
    return g;
  }

  // ---------------------------------------------------------------- UI
  const state = { view: 'B', cams: true, axes: true, photos: true };
  let cur = null, curId = null, axA = null, axB = null;
  function slider(label, min, max, value, fmt, on) {
    const out = el('span', { class: 'p3d-val' }, fmt(value));
    const input = el('input', { type: 'range', min, max, step: (max - min) / 200, value });
    input.addEventListener('input', () => { out.textContent = fmt(+input.value); on(+input.value); });
    const row = el('div', { class: 'p3d-row' }, el('label', {}, label), input, out); row.input = input; return row;
  }
  function toggle(label, v, on) { const i = el('input', { type: 'checkbox' }); i.checked = v; i.addEventListener('change', () => on(i.checked)); return el('label', { class: 'p3d-toggle' }, i, el('span', {}, label)); }
  function seg(options, value, on) {
    const s = el('div', { class: 'p3d-seg' });
    for (const [v, t] of options) { const b = el('button', { type: 'button', class: v === value ? 'is-on' : '' }, t); b.addEventListener('click', () => { s.querySelectorAll('button').forEach((x) => x.classList.remove('is-on')); b.classList.add('is-on'); on(v); }); s.append(b); }
    return el('div', { class: 'p3d-row p3d-choice' }, s);
  }
  const partName = (p) => p.name.replace(/_/g, ' ');
  // ---------------------------------------------------------------- drag a door or drawer directly in the view
  let inputs = {}, drag = null;
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), cv = renderer.domElement;
  const shownGroup = () => cur && (state.view === 'A' ? cur.A : cur.B);
  function pick(e) {
    const g = shownGroup(); if (!g) return null;
    const r = cv.getBoundingClientRect(); ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    ray.setFromCamera(ndc, camera);
    // the first movable part along the ray: the body (fixed) never blocks a door or drawer behind its frame
    for (const h of ray.intersectObject(g, true)) {
      let o = h.object;
      if (!o.isMesh || o.parent?.type === 'ArrowHelper') continue;     // only part surfaces, never the joint arrows
      while (o && !g.userData.parts.some((p) => p.pivot === o)) o = o.parent;
      const part = o && g.userData.parts.find((p) => p.pivot === o);
      if (part && part.joint) return { part, point: h.point };
    }
    return null;
  }
  // pixels the cursor moves per unit of the joint value (degrees or length), at the grabbed point
  function screenRate(part, X) {
    const j = part.joint, d = V(j.dir).normalize(), r = cv.getBoundingClientRect();
    const toPx = (v) => { const q = v.clone().project(camera); return new THREE.Vector2((q.x + 1) / 2 * r.width, (1 - q.y) / 2 * r.height); };
    let step;
    if (j.type === 'prismatic') step = d.clone().multiplyScalar(0.01);
    else step = d.clone().cross(X.clone().sub(V(j.origin))).multiplyScalar(THREE.MathUtils.degToRad(1));   // 1 degree
    const v = toPx(X.clone().add(step)).sub(toPx(X));
    return j.type === 'prismatic' ? v.multiplyScalar(100) : v;
  }
  // the part under the cursor glows, so it is clear what a drag will move
  let lit = null;
  function highlight(part) {
    if (lit === part) return;
    const set = (p, on) => p && p.pivot.traverse((o) => {
      if (!o.isMesh || !o.material || o.parent?.type === 'ArrowHelper') return;
      const m = o.material; if (!m.emissive) return;                 // tint in place (a cloned material breaks the renderer)
      if (on) { o.userData.em0 = o.userData.em0 || [m.emissive.clone(), m.emissiveIntensity]; m.emissive.set(PAL[p.id % PAL.length]); m.emissiveIntensity = 0.35; }
      else if (o.userData.em0) { m.emissive.copy(o.userData.em0[0]); m.emissiveIntensity = o.userData.em0[1]; }
    });
    set(lit, false); set(part, true); lit = part;
  }
  // click a door or drawer to select it (it glows); dragging the selected part moves it, any other drag orbits
  let sel = null, down = null;
  const select = (part) => { sel = part; highlight(part); };
  cv.addEventListener('pointerdown', (e) => {
    down = { x: e.clientX, y: e.clientY };
    const h = pick(e);
    if (!h || h.part !== sel || !inputs[h.part.id]) return;          // not on the selected part: orbit as usual
    const rate = screenRate(h.part, h.point); if (rate.lengthSq() < 1e-6) return;
    drag = { id: h.part.id, x: e.clientX, y: e.clientY, v0: +inputs[h.part.id].value, rate };
    controls.enabled = false; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; e.preventDefault();
  });
  cv.addEventListener('pointermove', (e) => {
    if (drag) {
      const m = new THREE.Vector2(e.clientX - drag.x, e.clientY - drag.y), inp = inputs[drag.id];
      inp.value = drag.v0 + m.dot(drag.rate) / drag.rate.lengthSq(); inp.dispatchEvent(new Event('input')); return;
    }
    if (e.pointerType === 'mouse' && !e.buttons) { const h = pick(e); cv.style.cursor = !h ? '' : h.part === sel ? 'grab' : 'pointer'; }
  });
  cv.addEventListener('pointerup', (e) => {
    const wasDrag = !!drag;
    if (drag) { drag = null; controls.enabled = true; cv.style.cursor = 'grab'; }
    if (!wasDrag && down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5) {   // a click, not an orbit
      const h = pick(e); select(h ? (h.part === sel ? null : h.part) : null);
      cv.style.cursor = h && sel ? 'grab' : h ? 'pointer' : '';
    }
    down = null;
  });
  cv.addEventListener('pointercancel', () => { if (drag) { drag = null; controls.enabled = true; } down = null; });

  function render() {
    sel = null; highlight(null);
    const { meta, A, B, rigs } = cur, g = state.view === 'A' ? A : B;
    world.clear(); world.add(g);
    if (state.axes) world.add(state.view === 'A' ? axA : axB);
    for (const gg of [A, B]) gg.traverse((o) => { if (o.isArrowHelper || (o.parent && o.parent.isArrowHelper)) o.visible = state.axes; });
    if (rigs && state.cams) { world.add(rigs); rigs.children.forEach((r) => { r.userData.photo.visible = state.photos; }); }
    // sliders for the movable parts of the shown asset; B starts in the state the close-up shows
    const vals = g.userData.vals || (g.userData.vals = Object.fromEntries(g.userData.parts.filter((p) => p.joint).map((p) => [p.id, state.view === 'B' && p.joint.state != null ? p.joint.state : 0])));
    pose(g, vals);
    const parts = el('div', { class: 'p3d-parts' }); inputs = {};
    for (const p of g.userData.parts.filter((x) => x.joint)) {
      const j = p.joint, lo = Math.max(0, Math.min(j.range[0], j.range[1])), rev = j.type === 'revolute';
      const hi = Math.max(j.range[0], j.range[1], j.state ?? 0);       // the observed state may lie slightly past the range
      const label = el('span', { class: 'p3d-part' }, el('i', { style: `background:${PAL[p.id % PAL.length]}` }), partName(p));
      const row = slider(label, lo, hi, Math.min(hi, Math.max(lo, vals[p.id])), rev ? (v) => `${Math.round(v)}°` : (v) => `${Math.round((v - lo) / (hi - lo || 1) * 100)} %`, (v) => { vals[p.id] = v; pose(g, vals); });
      inputs[p.id] = row.input; parts.append(row);
    }
    const nA = A.userData.parts.length, nB = B.userData.parts.length;
    ui.text.textContent = state.view === 'A'
      ? `Generated from the rest photo alone, with ${nA} parts. Its interior is a guess.`
      : `Updated from the close-up, with ${nB} parts${nB > nA ? `, ${nB - nA} of them newly revealed` : ''}. It opens in the state the close-up shows.${meta.note_B ? ' ' + meta.note_B : ''}`;
    ui.controls.replaceChildren(
      seg([['A', 'A · from the rest photo'], ['B', 'B · after the close-up']], state.view, (v) => { state.view = v; render(); }),
      parts);
  }
  function frame() {
    // the same framing for every object: its own size sets the distance, so the cameras show as context around it
    const ob = new THREE.Box3().setFromObject(cur.B), c = ob.getCenter(new THREE.Vector3());
    const r = Math.max(0.55, ob.getSize(new THREE.Vector3()).length() / 2);
    const dist = r / Math.sin(THREE.MathUtils.degToRad(camera.fov) / 2) * (camera.aspect < 1.4 ? 2.0 : 1.55);
    const dir = new THREE.Vector3(0.55, 0.32, 1).normalize();
    floor.position.y = new THREE.Box3().setFromObject(cur.B).min.y - 0.003;
    flyTo(c.clone().addScaledVector(dir, dist), c);
  }
  async function open(id, item) {
    curId = id;
    ui.grid.querySelectorAll('.gal-tile').forEach((t) => t.classList.toggle('is-on', t.dataset.id === id));
    ui.loading.hidden = false; ui.loading.textContent = 'Loading…';
    const o = await loadObject(id).catch((e) => { console.error(e); return null; });
    if (curId !== id) return;
    if (!o) { ui.loading.textContent = 'This object could not be loaded.'; return; }
    cur = o; ui.loading.hidden = true;
    axA = axA && axA.userData.id === id ? axA : Object.assign(axes(o.A), { userData: { id } });
    axB = axB && axB.userData.id === id ? axB : Object.assign(axes(o.B), { userData: { id } });
    ui.kicker.textContent = `${o.meta.source} · ${item.index + 1} of ${items.length}`;
    ui.title.textContent = o.meta.title;
    render(); frame();
  }
  ui.options.append(
    toggle('Show the registered cameras', true, (v) => { state.cams = v; if (cur) render(); }),
    toggle('Show their photos', true, (v) => { state.photos = v; if (cur) render(); }),
    toggle('Show joint axes', true, (v) => { state.axes = v; if (cur) render(); }));
  ui.optBtn.addEventListener('click', () => { const op = ui.options.hidden; ui.options.hidden = !op; ui.optBtn.setAttribute('aria-expanded', String(op)); });

  if (new URLSearchParams(location.search).has('debug')) window.galDebug = { camera, controls, open: (id) => open(id, { index: 0 }),
    hits: (x, y) => { const g = shownGroup(), r = cv.getBoundingClientRect(); ndc.set((x - r.left) / r.width * 2 - 1, -(y - r.top) / r.height * 2 + 1);
      ray.setFromCamera(ndc, camera); return ray.intersectObject(g, true).slice(0, 4).map((h) => [h.object.type, h.object.name, h.distance.toFixed(2), h.object.geometry?.boundingSphere?.radius?.toFixed(2)]); } };
  let items = [];
  fetch(url('index.json')).then((r) => r.json()).then((list) => {
    items = list.map((it, index) => ({ ...it, index }));
    for (const it of items) {
      const tile = el('button', { type: 'button', class: 'gal-tile', 'data-id': it.id, title: it.title, onclick: () => {
        open(it.id, it);
        const r = root.querySelector('.gal-stage').getBoundingClientRect();   // bring the 3D card into view if it is not
        if (r.top < 0 || r.bottom > innerHeight) root.querySelector('.gal-stage').scrollIntoView({ behavior: 'smooth', block: 'center' });
      } },
        el('span', { class: 'gal-thumb' },
          el('img', { src: url(`${it.id}/thumb_A.jpg`), alt: `${it.title}, generated from the rest photo`, loading: 'lazy' }),
          el('img', { class: 'gal-b', src: url(`${it.id}/thumb_B.jpg`), alt: `${it.title}, updated from the close-up`, loading: 'lazy' })),
        el('span', { class: 'gal-name' }, it.title, ...(it.source === 'Real' ? [el('span', { class: 'gal-badge' }, 'Real')] : [])));
      ui.grid.append(tile);
    }
    resize(); open(items[0].id, items[0]);
  }).catch((e) => { ui.loading.textContent = 'The gallery could not be loaded.'; console.error(e); });
}
