"""Export one stage of an inference output as a URDF with textured meshes."""
import argparse
import json
import math
import os
from xml.dom import minidom
from xml.etree.ElementTree import Element, SubElement, tostring

import numpy as np
import trimesh

GLTF_TO_GRID = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # glTF y-up -> grid z-up


def _fmt(v):
    return ' '.join(f'{float(x):.6f}' for x in v)


def rotation_between(a, b) -> np.ndarray:
    """The smallest rotation taking unit vector a onto unit vector b."""
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def export_transform(res: dict, units: str, frame: str, upright: bool):
    """(4x4 grid -> export frame, length scale of the export per grid unit, unit name)."""
    reg = res.get('registration') or {}
    if frame == 'world':
        if 'R' not in reg:
            raise SystemExit('--frame world needs a run with a registration (R, t, s)')
        M = np.eye(4); M[:3, :3] = reg['s'] * np.asarray(reg['R'], float); M[:3, 3] = reg['t']
        return M, float(reg['s']), reg.get('units', 'world units')
    s, unit = 1.0, 'grid units'
    if units == 'metric':
        if 's' not in reg:
            raise SystemExit('--units metric needs a run with a registration; use --units grid')
        s, unit = float(reg['s']), reg.get('units', 'm')
    M = np.eye(4); M[:3, :3] *= s
    if upright:
        if 'R' not in reg:
            raise SystemExit('--upright needs a run with a registration')
        seq = json.load(open(os.path.join(res['sequence'], 'sequence.json')))
        if seq.get('up') is None:
            raise SystemExit('--upright needs the sequence\'s up direction')
        up_grid = np.asarray(reg['R'], float).T @ np.asarray(seq['up'], float)   # gravity up, in the grid frame
        Rz = rotation_between(up_grid, [0, 0, 1.0])
        M[:3, :3] = M[:3, :3] @ Rz
        print(f'upright: grid z is {np.degrees(np.arccos(np.clip(up_grid[2] / np.linalg.norm(up_grid), -1, 1))):.2f} deg '
              f'from gravity up; rotated')
    return M, s, unit


def main():
    """The root link is the body (part 0); every other part hangs off it through its predicted joint (revolute limits in
    radians, prismatic in the export's length unit); fixed parts are attached with fixed joints. Mass 1 kg per part,
    box inertia from its bounds."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', help='output folder of inference.py generate or run')
    ap.add_argument('--stage', default=None, help='A, B1, ... (default: the last)')
    ap.add_argument('--units', default=None, choices=['metric', 'grid'],
                    help='object frame: metric scales the grid by the registration\'s scale to meters, grid keeps grid '
                         'units (default: metric if the run has a registration)')
    ap.add_argument('--frame', default='object', choices=['object', 'world'],
                    help='object: the asset\'s grid frame, z up, centered as generated; world: the sequence\'s world '
                         'frame (e.g. the phone\'s tracking frame), by the full registration p = s R p_grid + t')
    ap.add_argument('--upright', action='store_true',
                    help='object frame: rotate so that z is the sequence\'s gravity up as seen through the '
                         'registration')
    ap.add_argument('--name', default=None, help='robot name (default: the sequence folder name)')
    ap.add_argument('--out', default=None,
                    help='writes <out>/<name>.urdf, <out>/meshes/part<id>/part<id>.obj (+ .mtl and texture) and '
                         '<out>/states.json (each moved part\'s joint value in the stage\'s photo, radians or the '
                         'length unit, for a simulator); default: <run>/urdf_<stage>')
    a = ap.parse_args()

    res = json.load(open(os.path.join(a.run, 'result.json')))
    tag = a.stage or res['stages'][-1]['tag']
    st = next(x for x in res['stages'] if x['tag'] == tag)
    sd = os.path.join(a.run, st['dir']); art = json.load(open(os.path.join(sd, 'articulation.json')))
    units = a.units or ('metric' if 's' in (res.get('registration') or {}) else 'grid')
    M, s, unit = export_transform(res, units, a.frame, a.upright)
    Rm = M[:3, :3] / s
    name = a.name or os.path.basename(os.path.normpath(res['sequence'] or a.run))
    out = a.out or os.path.join(a.run, f'urdf_{tag}'); os.makedirs(os.path.join(out, 'meshes'), exist_ok=True)

    joints = {int(k): v for k, v in art['joints'].items()}
    parts = [p for p in art['parts'] if os.path.exists(os.path.join(sd, f'part{p}.glb'))]
    bounds = {}
    for p in parts:                                                     # meshes in the export frame
        m = trimesh.load(os.path.join(sd, f'part{p}.glb'), force='mesh', process=False)
        m.apply_transform(M @ GLTF_TO_GRID)
        os.makedirs(os.path.join(out, 'meshes', f'part{p}'), exist_ok=True)     # one folder per part: own .mtl and texture
        m.export(os.path.join(out, 'meshes', f'part{p}', f'part{p}.obj'))
        bounds[p] = m.bounds

    robot = Element('robot', name=name)
    root = 0 if 0 in parts else parts[0]

    def link(p, xyz):
        L = SubElement(robot, 'link', name=f'part{p}')
        lo, hi = bounds[p]; size = np.maximum(hi - lo, 1e-4); c = (lo + hi) / 2 - xyz
        ine = SubElement(L, 'inertial'); SubElement(ine, 'origin', xyz=_fmt(c), rpy='0 0 0'); SubElement(ine, 'mass', value='1.0')
        ix, iy, iz = [(size[(i + 1) % 3] ** 2 + size[(i + 2) % 3] ** 2) / 12 for i in range(3)]
        SubElement(ine, 'inertia', ixx=f'{ix:.6g}', iyy=f'{iy:.6g}', izz=f'{iz:.6g}', ixy='0', ixz='0', iyz='0')
        for kind in ('visual', 'collision'):
            e = SubElement(L, kind); SubElement(e, 'origin', xyz=_fmt(-xyz), rpy='0 0 0')
            SubElement(SubElement(e, 'geometry'), 'mesh', filename=f'meshes/part{p}/part{p}.obj')

    link(root, np.zeros(3))
    states = {}
    for p in parts:
        if p == root:
            continue
        j = joints.get(p) or {}
        jt = j.get('joint_type') if j.get('axis_direction') is not None else 'fixed'
        o = (M @ np.r_[j['axis_origin'], 1.0])[:3] if jt in ('revolute', 'continuous') and j.get('axis_origin') is not None \
            else np.zeros(3)
        link(p, o)
        J = SubElement(robot, 'joint', name=f'joint{p}', type={'revolute': 'revolute', 'continuous': 'continuous',
                                                                'prismatic': 'prismatic'}.get(jt, 'fixed'))
        SubElement(J, 'origin', xyz=_fmt(o), rpy='0 0 0'); SubElement(J, 'parent', link=f'part{root}'); SubElement(J, 'child', link=f'part{p}')
        if jt in ('revolute', 'continuous', 'prismatic'):
            d = Rm @ np.asarray(j['axis_direction'], float); d /= np.linalg.norm(d)
            SubElement(J, 'axis', xyz=_fmt(d))
            lo, hi = (j.get('range') or [0, 0])[:2]
            if jt == 'prismatic':
                lo, hi = lo * s, hi * s
            else:
                lo, hi = math.radians(lo), math.radians(hi)
            if jt != 'continuous':
                SubElement(J, 'limit', lower=f'{min(lo, hi):.6f}', upper=f'{max(lo, hi):.6f}', effort='10', velocity='1')
            pose = (art.get('pose') or {}).get(str(p))
            if pose:                                                    # state: degrees / 180 or grid length
                v = pose['state'] * math.pi if jt in ('revolute', 'continuous') else pose['state'] * s
                states[f'joint{p}'] = v
    xml = minidom.parseString(tostring(robot)).toprettyxml(indent='  ')
    path = os.path.join(out, f'{name}.urdf'); open(path, 'w').write(xml)
    json.dump(dict(stage=tag, frame=a.frame, units=unit, upright=a.upright, scale_per_grid_unit=s, photo_state=states,
                   note='joint values of the moved parts in the stage\'s photo (radians, or the length unit for prismatic joints)'),
              open(os.path.join(out, 'states.json'), 'w'), indent=1)
    lo = np.min([b[0] for b in bounds.values()], 0); hi = np.max([b[1] for b in bounds.values()], 0)
    print(f'wrote {path}: {len(parts)} links, {sum(1 for p in parts if p != root)} joints, {a.frame} frame in {unit}, '
          f'size {np.round(hi - lo, 3).tolist()}, photo state {({k: round(v, 3) for k, v in states.items()})}')


if __name__ == '__main__':
    main()
