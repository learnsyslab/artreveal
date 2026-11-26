// "Accurate and fast": a scatter of error against time (rest-state generation, main paper) with its Pareto front, and the
// generation-time bars (supplementary). Both animate when they scroll into view and morph between datasets / metrics.
const ROWS = [
  { name: 'PWM-ArtGen', pm: 2.0, acd: 2.4, total: true },
  { name: 'SINGAPO', pm: 2.8, acd: 3.0, total: true },
  { name: 'TRELLIS + Particulate', pm: 6.5, acd: 6.6 },
  { name: 'PAct', pm: 11.2, acd: 14.6 },
  { name: 'ArtReveal', pm: 12.4, acd: 19.3, ours: true },
  { name: 'URDF-Anything+', pm: 37.8, acd: 38.9 },
  { name: 'PhysX-Anything', pm: 425, acd: 548, total: true, mark: '‡' },
  { name: 'SPARK', pm: 471, acd: 642, total: true },
  { name: 'Articulate-Anything', pm: 498, acd: 507, total: true },
];
// part-level errors averaged over articulated states (AS), lower is better
const QUAL = {
  pm: { dcd: { SINGAPO: 2.20, 'Articulate-Anything': 6.68, 'PWM-ArtGen': 4.86, 'URDF-Anything+': 11.72, 'PhysX-Anything': 14.64,
                'TRELLIS + Particulate': 11.33, SPARK: 11.45, PAct: 2.82, ArtReveal: 1.79 },
        giou: { SINGAPO: 19.41, 'Articulate-Anything': 31.22, 'PWM-ArtGen': 49.58, 'URDF-Anything+': 62.05, 'PhysX-Anything': 46.56,
                'TRELLIS + Particulate': 52.93, SPARK: 35.56, PAct: 20.53, ArtReveal: 16.92 } },
  acd: { dcd: { SINGAPO: 6.78, 'Articulate-Anything': 10.46, 'PWM-ArtGen': 7.23, 'URDF-Anything+': 11.52, 'PhysX-Anything': 24.69,
                'TRELLIS + Particulate': 13.58, SPARK: 11.00, PAct: 4.51, ArtReveal: 1.80 },
         giou: { SINGAPO: 63.60, 'Articulate-Anything': 77.19, 'PWM-ArtGen': 68.43, 'URDF-Anything+': 75.60, 'PhysX-Anything': 68.50,
                 'TRELLIS + Particulate': 76.29, SPARK: 70.18, PAct: 45.91, ArtReveal: 35.57 } },
};
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (k === 'class') e.className = v; else e.setAttribute(k, v);
  e.append(...kids); return e;
};
const NS = 'http://www.w3.org/2000/svg';
const sv = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text != null) e.textContent = text; return e; };
const fmtT = (v) => (v < 100 ? `${v.toFixed(1)} s` : `${Math.round(v)} s`);
const ease = (k) => 1 - Math.pow(1 - k, 3);
function countTo(node, from, to, ms, fmt) {                     // tween a number shown in a text node
  if (REDUCED) { node.textContent = fmt(to); return; }
  const t0 = performance.now();
  const f = () => { const k = Math.min(1, (performance.now() - t0) / ms); node.textContent = fmt(from + (to - from) * ease(k)); if (k < 1) requestAnimationFrame(f); };
  requestAnimationFrame(f);
}
function onVisible(node, f) {                                   // once, when the element is well in view
  if (!('IntersectionObserver' in window)) return f();
  const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); f(); } }, { threshold: 0.35 });
  io.observe(node);
}
function segmented(options, value, on) {
  const s = el('div', { class: 'p3d-seg' });
  for (const [k, t] of options) {
    const b = el('button', { type: 'button', class: k === value ? 'is-on' : '' }, t);
    b.addEventListener('click', () => { s.querySelectorAll('button').forEach((y) => y.classList.toggle('is-on', y === b)); on(k); });
    s.append(b);
  }
  return s;
}

// ---------------------------------------------------------------- generation-time bars (log scale)
const LO = 1, HI = 1000;
const xp = (v) => (Math.log10(v) - Math.log10(LO)) / (Math.log10(HI) - Math.log10(LO)) * 100;
const root = document.getElementById('runtime');
if (root && root.querySelector('.rt-body')) {
  let ds = 'pm', shown = false;
  const chart = el('div', { class: 'rc-chart' });
  const grid = el('div', { class: 'rc-grid', 'aria-hidden': 'true' });
  for (const t of [1, 10, 100, 1000]) grid.append(el('span', { style: `left:${xp(t)}%` }));
  const bars = ROWS.map((r) => {
    const fill = el('span', { class: 'rc-fill' }), val = el('span', { class: 'rc-val' }, '');
    const row = el('div', { class: `rc-row${r.ours ? ' is-ours' : ''}${r.total ? ' is-total' : ''}`, role: 'img' },
      el('span', { class: 'rc-name' }, r.name, ...(r.mark ? [el('sup', {}, r.mark)] : []), ...(r.ours ? [el('span', { class: 'rt-badge' }, 'Ours')] : [])),
      el('span', { class: 'rc-track' }, fill, val));
    return { r, row, fill, val, cur: 0 };
  });
  const axis = el('div', { class: 'rc-row rc-axis-row', 'aria-hidden': 'true' }, el('span', { class: 'rc-name' }),
    el('span', { class: 'rc-axis' }, ...[1, 10, 100, 1000].map((t) => el('span', { style: `left:${xp(t)}%` }, t === 1000 ? '1000 s' : String(t)))));
  chart.append(grid, ...bars.map((b) => b.row), axis);
  // hover a row: the others step back
  chart.addEventListener('pointerover', (e) => { const row = e.target.closest('.rc-row:not(.rc-axis-row)'); chart.classList.toggle('is-hover', !!row); bars.forEach((b) => b.row.classList.toggle('is-lit', b.row === row)); });
  chart.addEventListener('pointerleave', () => { chart.classList.remove('is-hover'); bars.forEach((b) => b.row.classList.remove('is-lit')); });
  const draw = (first) => {
    for (const [i, b] of bars.entries()) {
      const v = b.r[ds], delay = first ? i * 70 : 0;
      b.fill.style.transitionDelay = `${delay}ms`; b.val.style.transitionDelay = `${delay}ms`;
      b.fill.style.width = `${xp(v)}%`; b.val.style.left = `${xp(v)}%`;
      const start = b.cur; b.cur = v;
      setTimeout(() => countTo(b.val, start, v, 900, (x) => fmtT(Math.max(x, 0.1)) + (b.r.total ? '*' : '')), delay);
      b.row.setAttribute('aria-label', `${b.r.name}: ${fmtT(v)}${b.r.total ? ', total time' : ''} on ${ds === 'pm' ? 'PartNet-Mobility' : 'ACD'}`);
    }
    if (first) setTimeout(() => chart.classList.add('is-swept'), ROWS.length * 70 + 700);   // the light sweep over our bar
  };
  const legend = el('div', { class: 'rc-legend' },
    el('span', {}, el('i', { class: 'rc-key' }), 'Generation time'),
    el('span', {}, el('i', { class: 'rc-key is-total' }), 'Total time*'));
  root.querySelector('.rt-body').append(el('div', { class: 'rc-head' }, segmented([['pm', 'PartNet-Mobility'], ['acd', 'ACD']], ds, (k) => { ds = k; if (shown) draw(false); }), legend), chart);
  onVisible(chart, () => { shown = true; requestAnimationFrame(() => draw(true)); });
}

// ---------------------------------------------------------------- error against time, with the Pareto front
const qroot = document.getElementById('quality');
if (qroot) {
  const st = { ds: 'pm', m: 'dcd' };
  let W = 760, H = 430; const M = { l: 64, r: 24, t: 24, b: 52 };
  const svg = sv('svg', { class: 'qc-svg', role: 'img' });
  const gAxes = sv('g'), gFront = sv('g'), gPts = sv('g'); svg.append(gAxes, gFront, gPts);
  const tip = el('div', { class: 'rt-tip qc-tip' }); tip.hidden = true;
  let shown = false;
  // one persistent group per method, so a change of dataset or metric glides it to its new place
  const pts = ROWS.map((r) => {
    const g = sv('g', { class: `qc-pt${r.ours ? ' is-ours' : ''}${r.total ? ' is-total' : ''}`, tabindex: '0' });
    const ring = r.ours ? sv('circle', { r: 8, class: 'qc-ring' }) : null;
    g.append(sv('circle', { r: 14, class: 'qc-hit' }), ...(ring ? [ring] : []), sv('circle', { r: r.ours ? 8 : 6, class: 'qc-dot' }));
    const lab = sv('text', { class: 'qc-lab' }, r.name); g.append(lab);
    g.style.opacity = '0'; gPts.append(g);
    const p = { r, g, lab, x: 0, y: 0 };
    const show = () => {
      const q = QUAL[st.ds][st.m];
      tip.replaceChildren(el('b', {}, r.name), ` · ${q[r.name].toFixed(2)} · ${fmtT(r[st.ds])}${r.total ? '*' : ''}`);
      tip.hidden = false; const b = svg.getBoundingClientRect(), k = b.width / W;
      tip.style.left = `${Math.min(b.width - 190, Math.max(0, p.x * k - 95))}px`; tip.style.top = `${p.y * k - 46}px`;
    };
    g.addEventListener('pointerenter', show); g.addEventListener('focus', show);
    g.addEventListener('pointerleave', () => { tip.hidden = true; }); g.addEventListener('blur', () => { tip.hidden = true; });
    return p;
  });
  const X = (t) => M.l + Math.log10(t) / 3 * (W - M.l - M.r);
  // labels: first free spot of right, left, above, below (free of other labels, dots and the plot edge)
  function placeLabels() {
    const boxes = [], dots = pts.map((p) => ({ x: p.x, y: p.y }));
    const hit = (b) => boxes.some((o) => !(b.x + b.w < o.x - 2 || o.x + o.w < b.x - 2 || b.y + b.h < o.y - 1 || o.y + o.h < b.y - 1))
      || dots.some((d) => d.x > b.x - 7 && d.x < b.x + b.w + 7 && d.y > b.y - 7 && d.y < b.y + b.h + 7)
      || b.x < M.l || b.x + b.w > W - 2 || b.y < 2 || b.y + b.h > H - M.b;
    for (const p of [...pts].sort((a, b) => b.r.ours - a.r.ours)) {
      const w = p.lab.getComputedTextLength() || p.r.name.length * 6.5, h = 13;
      const spots = [[12, 4, 'start'], [-12, 4, 'end'], [0, -13, 'middle'], [0, 21, 'middle'], [12, -10, 'start'], [12, 18, 'start'], [-12, -10, 'end'], [-12, 18, 'end']];
      let pick = spots[0];
      for (const s of spots) {
        const x0 = p.x + s[0] - (s[2] === 'end' ? w : s[2] === 'middle' ? w / 2 : 0), b = { x: x0, y: p.y + s[1] - 10, w, h };
        if (!hit(b)) { pick = s; boxes.push(b); break; }
      }
      p.lab.setAttribute('x', pick[0]); p.lab.setAttribute('y', pick[1]); p.lab.setAttribute('text-anchor', pick[2]);
    }
  }
  function draw(first = false) {
    const narrow = (qroot.clientWidth || 800) < 560;
    W = narrow ? 420 : 760; H = narrow ? 460 : 430; svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const q = QUAL[st.ds][st.m], vals = Object.values(q);
    const bot = Math.ceil(Math.max(...vals) / 5) * 5 + (st.m === 'giou' ? 5 : 2);
    const lo = st.m === 'giou' ? Math.max(0, Math.floor(Math.min(...vals) / 10) * 10 - 5) : 0;
    const Y = (v) => M.t + (v - lo) / (bot - lo) * (H - M.t - M.b);
    gAxes.replaceChildren();
    for (const t of [1, 10, 100, 1000]) gAxes.append(sv('line', { x1: X(t), x2: X(t), y1: M.t, y2: H - M.b, class: 'qc-grid' }),
      sv('text', { x: X(t), y: H - M.b + 18, class: 'qc-tick', 'text-anchor': 'middle' }, t === 1000 ? '1000 s' : `${t} s`));
    const step = (bot - lo) > 40 ? 10 : (bot - lo) > 12 ? 5 : 2;
    for (let v = Math.ceil(lo / step) * step; v <= bot; v += step) gAxes.append(sv('line', { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), class: 'qc-grid' }),
      sv('text', { x: M.l - 10, y: Y(v) + 4, class: 'qc-tick', 'text-anchor': 'end' }, String(v)));
    gAxes.append(sv('text', { x: (M.l + W - M.r) / 2, y: H - 10, class: 'qc-axis', 'text-anchor': 'middle' }, 'Time per input, log scale (left is faster)'),
      sv('text', { x: 16, y: (M.t + H - M.b) / 2, class: 'qc-axis', 'text-anchor': 'middle', transform: `rotate(-90 16 ${(M.t + H - M.b) / 2})` },
        `${st.m === 'dcd' ? 'Chamfer distance (dCD ×100)' : 'Box error (dgIoU ×100)'} (up is better)`));
    for (const p of pts) { p.x = X(p.r[st.ds]); p.y = Y(q[p.r.name]); }
    // first reveal: points drop in from the floor, left to right along the time axis, ArtReveal last
    const order = [...pts].sort((a, b) => (a.r.ours - b.r.ours) || (a.x - b.x));
    order.forEach((p, k) => {
      if (first && !REDUCED) { p.g.style.transition = 'none'; p.g.style.transform = `translate(${p.x}px, ${H - M.b}px)`; p.g.getBoundingClientRect(); p.g.style.transition = ''; }
      p.g.style.transitionDelay = first ? `${k * 90}ms` : '0ms';
      p.g.style.transform = `translate(${p.x}px, ${p.y}px)`; p.g.style.opacity = '1';
    });
    placeLabels();
    if (first) { const ours = pts.find((p) => p.r.ours); setTimeout(() => ours.g.classList.add('is-pulse'), order.length * 90 + 500); }
    // Pareto front: the methods no other method beats on both time and error, as a staircase drawn left to right
    const front = [...pts].sort((a, b) => a.x - b.x).filter((p, _, all) => !all.some((o) => o !== p && o.x <= p.x && o.y <= p.y && (o.x < p.x || o.y < p.y)));
    let d = `M${front[0].x} ${front[0].y}`;
    front.forEach((p, i) => { if (i) d += ` L${p.x} ${p.y}`; if (i < front.length - 1) d += ` L${front[i + 1].x} ${p.y}`; });
    gFront.replaceChildren();
    const path = sv('path', { d, class: 'qc-front' });
    const top = Math.min(...front.map((p) => p.y)), tag = sv('text', { x: (front[0].x + front[front.length - 1].x) / 2, y: Math.max(14, top - 14), class: 'qc-front-t', 'text-anchor': 'middle' }, 'Pareto front');
    gFront.append(path, tag);
    const len = path.getTotalLength(), delay = first ? order.length * 90 + 200 : 250;
    if (!REDUCED) { path.style.strokeDasharray = `${len}`; path.style.strokeDashoffset = `${len}`; path.getBoundingClientRect(); }
    path.style.transitionDelay = `${delay}ms`; path.style.strokeDashoffset = '0';
    setTimeout(() => tag.classList.add('is-in'), REDUCED ? 0 : delay + 900);
    svg.setAttribute('aria-label', `Error against time on ${st.ds === 'pm' ? 'PartNet-Mobility' : 'ACD'}: ` + ROWS.map((r) => `${r.name} ${q[r.name]} at ${r[st.ds]} s`).join('; ') +
      `. Pareto front: ${front.map((p) => p.r.name).join(', ')}.`);
  }
  const legend = el('div', { class: 'rc-legend' }, el('span', {}, el('i', { class: 'qc-key is-ours' }), 'ArtReveal'),
    el('span', {}, el('i', { class: 'qc-key' }), 'Generation time'), el('span', {}, el('i', { class: 'qc-key is-total' }), 'Total time*'),
    el('span', {}, el('i', { class: 'qc-key-line' }), 'Pareto front'));
  const redraw = () => { if (shown) draw(false); };
  qroot.querySelector('.qc-body').append(
    el('div', { class: 'rc-head' }, el('div', { class: 'qc-segs' },
      segmented([['pm', 'PartNet-Mobility'], ['acd', 'ACD']], st.ds, (k) => { st.ds = k; redraw(); }),
      segmented([['dcd', 'dCD'], ['giou', 'dgIoU']], st.m, (k) => { st.m = k; redraw(); })), legend),
    el('div', { class: 'qc-wrap' }, svg, tip));
  onVisible(svg, () => { shown = true; draw(true); });
  let wasNarrow = (qroot.clientWidth || 800) < 560;
  new ResizeObserver(() => { const n = qroot.clientWidth < 560; if (n !== wasNarrow && shown) { wasNarrow = n; draw(false); } }).observe(qroot);
}
