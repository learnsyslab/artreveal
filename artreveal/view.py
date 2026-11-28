"""Interactive viewer of a generated asset: parts dragged open on their predicted joints (three.js, artreveal/viewer.js)."""
import base64
import json
import os

import numpy as np

VIEWER_JS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'viewer.js')
THREE = 'https://cdn.jsdelivr.net/npm/three@0.160.0/'
GLTF_TO_GRID = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])          # glTF y-up -> joint frame z-up


def head() -> str:
    """The <head> scripts: the import map of three.js and viewer.js (window.artView, window.artOpenAll)."""
    return ('<script type="importmap">{"imports": {"three": "%sbuild/three.module.js", "three/addons/": "%sexamples/jsm/"}}'
            '</script>\n<script type="module">\n%s\n</script>' % (THREE, THREE, open(VIEWER_JS).read()))


def viewer_data(asset_dir: str, url) -> dict:
    """The parts of an asset folder (part<k>.glb, articulation.json) for viewer.js: url(path) of each GLB and its joint in
    the GLB's y-up frame (revolute range in radians)."""
    art = json.load(open(os.path.join(asset_dir, 'articulation.json')))
    G = np.linalg.inv(GLTF_TO_GRID)
    parts = []
    for p in art['parts']:
        path = os.path.join(asset_dir, f'part{p}.glb')
        if not os.path.exists(path):
            continue
        j = art['joints'].get(str(p)) or {}
        t = j.get('joint_type') or 'fixed'
        if t != 'fixed' and j.get('axis_direction') is None:
            t = 'fixed'
        lo, hi = (float(v) for v in (j.get('range') or [0, 0]))
        if t in ('revolute', 'continuous'):
            lo, hi = np.radians(lo), np.radians(hi)
        parts.append(dict(url=url(path), label=j.get('label') or ('body' if p == 0 else f'part {p}'), type=t, lo=lo, hi=hi,
                          origin=(G @ np.asarray(j.get('axis_origin') or [0, 0, 0], float)).tolist(),
                          axis=(G @ np.asarray(j.get('axis_direction') or [0, 0, 1], float)).tolist()))
    return dict(parts=parts)


def write_html(asset_dir: str, path: str, title: str = 'ArtReveal') -> str:
    """One self-contained page (the GLBs embedded) that shows the asset in viewer.js. Opens from disk, works offline once
    three.js is cached."""
    glb = lambda p: 'data:model/gltf-binary;base64,' + base64.b64encode(open(p, 'rb').read()).decode()
    data = json.dumps(viewer_data(asset_dir, glb))
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  html, body {{ margin: 0; height: 100%; background: #fff; font: 14px system-ui, sans-serif; color: #222; }}
  #bar {{ position: absolute; top: 0; left: 0; right: 0; height: 40px; box-sizing: border-box; padding: 10px 16px; }}
  #bar b {{ font-size: 16px; }} #bar span {{ color: #666; margin-left: 12px; }}
  #art-viewer {{ position: absolute; top: 40px; bottom: 44px; left: 0; right: 0; }}
  #open {{ position: absolute; bottom: 0; left: 0; right: 0; height: 44px; box-sizing: border-box; padding: 0 16px;
           display: flex; gap: 8px; align-items: center; color: #444; }}
</style>
{head()}
</head><body>
<div id="bar"><b>{title}</b><span>drag a part to open it, double-click it to close it, drag elsewhere to orbit, wheel to zoom</span></div>
<div id="art-viewer"></div>
<label id="open">open every part <input type="range" min="0" max="1" step="0.05" value="0" oninput="window.artOpenAll(+this.value)"></label>
<script type="module">
  const data = {data};
  const start = () => window.artView ? window.artView(data) : setTimeout(start, 50);
  start();
</script>
</body></html>
'''
    open(path, 'w').write(page)
    return path
