// Scroll reveal: headings, text and cards fade and rise into place as they enter the view, one after another within a
// section. Content stays visible without JavaScript and for visitors who ask for reduced motion.
(() => {
  if (!('IntersectionObserver' in window) || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const groups = [
    ['.teaser', ['video']],
    ['#main-content > .section.hero.is-light', ['.title', '.content']],
    ['#how-it-works', ['.p3d-h', '.p3d-lede', '.p3d-stage', '.p3d-info', '.p3d-steps']],
    ['#results', ['.p3d-h', '.p3d-lede', '.gal-stage', '.p3d-info', '.gal-grid']],
    ['#runtime', ['.p3d-h', '.p3d-lede', '#quality', '.rt-card-2']],
  ];
  const items = [];
  for (const [sec, sels] of groups) {
    const root = document.querySelector(sec); if (!root) continue;
    sels.forEach((s, i) => {
      const el = root.querySelector(s); if (!el) return;
      el.classList.add('rv'); el.style.setProperty('--rv-delay', `${i * 90}ms`); items.push(el);
    });
  }
  // the gallery tiles come in one by one
  document.querySelectorAll('.gal-grid').forEach((g) => new MutationObserver(() => {
    g.querySelectorAll('.gal-tile:not(.rv)').forEach((t, i) => { t.classList.add('rv'); t.style.setProperty('--rv-delay', `${Math.min(i, 14) * 40}ms`); io.observe(t); });
  }).observe(g, { childList: true }));
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    // in view, or already scrolled past (a jump to an anchor): show it
    if (e.isIntersecting || e.boundingClientRect.bottom < 0) { e.target.classList.add('rv-in'); io.unobserve(e.target); }
  }), { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
  document.documentElement.classList.add('rv-on');
  items.forEach((el) => io.observe(el));
  // a jump past a panel (an anchor link, a fast scroll) never makes it intersect: reveal everything above the view's bottom
  let queued = false;
  const sweep = () => {
    queued = false;
    for (const el of document.querySelectorAll('.rv:not(.rv-in)')) if (el.getBoundingClientRect().top < innerHeight) { el.classList.add('rv-in'); io.unobserve(el); }
  };
  addEventListener('scroll', () => { if (!queued) { queued = true; requestAnimationFrame(sweep); } }, { passive: true });
  addEventListener('load', sweep);
})();
