// Smooth scroll zoom for OrbitControls. The built-in zoom moves a fixed step per wheel event, which is far too coarse when a
// remote desktop or a trackpad delivers many events per notch. Here every event moves the camera in proportion to its
// (normalised, capped) scroll amount, and the camera eases toward the goal distance. Call the returned step() every frame;
// cancel() drops a pending zoom (e.g. when the camera flies somewhere else).
export function smoothZoom(controls, camera, dom) {
  controls.enableZoom = false;
  let goal = null; const win = { t: 0, d: 1 };
  dom.addEventListener('wheel', (e) => {
    if (!controls.enabled) return;
    e.preventDefault();
    let dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
    if (e.ctrlKey) dy *= 3;                                        // trackpad pinch arrives as ctrl + wheel
    dy = Math.max(-80, Math.min(80, dy));
    // a burst of events (a remote desktop, a fast trackpad) may move the camera at most ~25 % per 100 ms
    const now = performance.now();
    if (now - win.t > 100) { win.t = now; win.d = goal ?? camera.position.distanceTo(controls.target); }
    const cur = goal ?? camera.position.distanceTo(controls.target);
    const want = cur * Math.exp(dy * 0.0012), lo = win.d / 1.25, hi = win.d * 1.25;
    goal = Math.max(controls.minDistance, Math.min(controls.maxDistance, Math.max(lo, Math.min(hi, want))));
  }, { passive: false });
  return {
    step() {
      if (goal == null) return;
      const off = camera.position.clone().sub(controls.target), d = off.length(), nd = d + (goal - d) * 0.18;
      off.setLength(nd); camera.position.copy(controls.target).add(off);
      if (Math.abs(goal - nd) < goal * 1e-3) goal = null;
    },
    cancel() { goal = null; },
  };
}
