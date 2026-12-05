"""Blender rendering of exported GLBs at the cameras of a transforms.json, with coincident duplicate faces collapsed."""
import os
import shutil
import subprocess

import numpy as np
import trimesh

BLENDER = os.environ.get('BLENDER', 'blender')                       # $BLENDER, else `blender` on the PATH
_BLENDER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'blender_script', 'render_from_transforms.py')


def dedup_coincident_glb(glb_in, glb_out, tol=1e-4):
    """Collapse clusters of coincident (centroids within `tol`), co-planar faces to a single copy, preferring a textured
    one, so Blender does not z-fight (many source meshes stack a textured and an untextured copy of the same surface).
    Writes glb_out and returns its path."""
    from scipy.spatial import cKDTree
    from collections import defaultdict
    o = trimesh.load(glb_in, process=False)
    items = list(o.geometry.items()) if hasattr(o, 'geometry') else [('g0', o)]

    def textured(g):
        m = getattr(g.visual, 'material', None)
        return bool(m and (getattr(m, 'baseColorTexture', None) or getattr(m, 'image', None)))
    texflag = [textured(g) for _, g in items]

    cen_all, n_all, ref = [], [], []
    for gi, (_, g) in enumerate(items):
        T = np.asarray(g.vertices)[np.asarray(g.faces)]
        cen = T.mean(1)
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
        for li in range(len(T)): ref.append((gi, li))
        cen_all.append(cen); n_all.append(nrm)
    if not cen_all:
        shutil.copy(glb_in, glb_out); return glb_out
    C = np.concatenate(cen_all); N = np.concatenate(n_all); ref = np.array(ref)

    parent = list(range(len(C)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in cKDTree(C).query_pairs(r=tol):
        if abs(np.dot(N[a], N[b])) > 0.99: parent[find(a)] = find(b)
    clusters = defaultdict(list)
    for i in range(len(C)): clusters[find(i)].append(i)
    drop = set()
    for members in clusters.values():
        tex = [m for m in members if texflag[ref[m][0]]]
        keep = tex[0] if tex else members[0]
        drop.update(m for m in members if m != keep)

    keep_per_geom = defaultdict(list)
    for gidx, (gi, li) in enumerate(ref):
        if gidx not in drop: keep_per_geom[int(gi)].append(int(li))
    newgeo = {}
    for gi, (name, g) in enumerate(items):
        if gi not in keep_per_geom: continue
        g2 = g.copy(); g2.update_faces(np.array(sorted(keep_per_geom[gi]))); g2.remove_unreferenced_vertices()
        newgeo[name] = g2
    trimesh.Scene(geometry=newgeo).export(glb_out)
    print(f'    dedup: {len(C)} -> {len(C)-len(drop)} faces', flush=True)
    return glb_out


def blender_render_views(glb, transforms, out_dir, engine='CYCLES', resolution=512, samples=0, blender=None):
    """Render `glb` at the views of `transforms` (a transforms.json) into out_dir. Each frame is written to
    out_dir/<frame file_path>. samples = 0 keeps the Cycles sample count of blender_script/render.py."""
    os.makedirs(out_dir, exist_ok=True)
    cmd = [blender or BLENDER, '-b', '-P', _BLENDER_SCRIPT, '--',
           '--object', os.path.abspath(glb), '--transforms', os.path.abspath(transforms),
           '--output_folder', os.path.abspath(out_dir), '--engine', engine,
           '--resolution', str(resolution), '--samples', str(samples)]
    subprocess.run(cmd, check=True)
