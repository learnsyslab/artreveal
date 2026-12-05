r"""Render one articulated source object into the dataset layout (see dataset_toolkits/README.md).

    python dataset_toolkits/render_object.py --obj StorageFurniture/45776 --data_root <source root> \
        --root <dataset root> --n_imgs 20 --seed -1
"""

import os
import sys
import json
import zlib
import random
import argparse
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import nvdiffrast.torch as dr
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import sphere_hammersley_sequence
from glb_dedup import dedup_coincident_glb, blender_render_views

# On-disk frame: meshes are loaded, normalized and posed in the authored Y-up frame (+z front); everything written for
# the voxel / latent domain (transforms.json c2w, mesh.ply, joint axes) is rotated at write time into the Z-up grid of
# the TRELLIS models, (x, y, z) -> (x, -z, y), because the pretrained SLat decoder is orientation-sensitive. GLBs stay
# Y-up (glTF convention); Blender's glTF importer brings them into the same Z-up world, so the stored c2w are used as is.
OUT_FRAME = 'zup'
_R_OUT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_T_OUT = np.eye(4); _T_OUT[:3, :3] = _R_OUT
FRAME_NOTE = 'written in the z-up grid by render_object.py (internal y-up -> (x,-z,y) at write time)'

# Per-instance colors (metadata.json, seg_rgb visualizations), cycled.
PART_COLORS = [
    (230,  80,  80), ( 70, 140, 220), ( 60, 200, 110), (230, 180,  40),
    (180,  80, 220), ( 50, 200, 200), (230, 130,  50), (140, 220,  60),
    (220,  80, 160), (100, 160, 240), (160, 220, 130), (240, 160,  80),
]

# Part label vocabulary (artreveal.utils.articulation). A part keeps its source name when it is in the vocabulary, else
# the label follows its joint type.
JOINT_TO_LABEL = {
    "fixed":     "base",
    "revolute":  "door",
    "prismatic": "drawer",
}
LABEL_VOCAB = {"base", "door", "drawer", "shelf", "tray", "knob"}

ANIMATED_JOINTS = {"revolute", "prismatic", "continuous"}
CONTINUOUS_ANIM_DEGREES = 360.0

# Slab that closes the open top of the objects listed in pm_missing_top.txt (mean color of the dataset's wood texture).
COUNTERTOP_COLOR = (244, 209, 148)
COUNTERTOP_THICKNESS = 0.02
DEFAULT_MISSING_TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pm_missing_top.txt")

FOV_DEG = 40.0

# TRELLIS feature-render convention (dataset_toolkits/render.py): Hammersley sphere views at radius 2, fov 40 deg.
FEATURE_RADIUS = 2.0
FEATURE_FOV_DEG = 40.0
N_FEATURE_VIEWS = 150

# Interior removal (S2O, Sec. A.4): over-segment into near-planar patches, keep every patch with at least one face
# visible from IR_VIEWS Fibonacci-sphere viewpoints rasterized at IR_RES^2.
IR_VIEWS = 128
IR_RES = 512
IR_SPLIT_ANGLE = 30.0

# Many objects stack near-coincident duplicate geometry (a primitive box plus a textured quad on one of its faces). A
# single rasterization pass resolves such ties by floating-point noise, so the winner flips from pixel to pixel. Each
# mesh record's depth is pushed back by a tiny per-record amount (NDC z), which breaks the ties consistently in favor
# of the earlier record and is far below any real wall thickness.
DEPTH_BIAS_EPS = 1e-6


def out_pts(v):
    """Points from the internal Y-up frame to the on-disk frame."""
    return np.asarray(v, dtype=np.float64) @ _R_OUT.T


def out_c2w(c2w):
    """4x4 camera-to-world from the internal Y-up frame to the on-disk frame."""
    return (_T_OUT @ np.asarray(c2w, dtype=np.float64)).tolist()


def part_label(entry, jtype):
    """Label of one diffuse_tree entry: its own name when that is in LABEL_VOCAB, else derived from the joint type.
    Source names outside the vocabulary (e.g. movable parts named 'handle' that are drawer bodies) fall through to the
    joint type."""
    name = (entry.get("name") or "").strip().lower()
    return name if name in LABEL_VOCAB else JOINT_TO_LABEL.get(jtype, jtype)


def obj_seed(obj, seed):
    """seed >= 0: used as is. seed -1: a stable per-object seed from the object path, so camera poses are deterministic
    but differ across objects."""
    if seed >= 0:
        return seed
    return zlib.crc32(obj.strip("/").encode()) % (2 ** 31)


# ── Geometry helpers ──────────────────────────────────────────────────────────

def compute_rigid_groups(diffuse_tree):
    """Map each part index to the index of its rigid-group root. A part attached to its parent by a 'fixed' joint
    belongs to the parent's group. Assumes diffuse_tree[i]["id"] == i."""
    group = {}

    def root_of(idx):
        if idx in group:
            return group[idx]
        entry = diffuse_tree[idx]
        jtype = entry.get("joint", {}).get("type", "fixed")
        parent_id = entry.get("parent", -1)
        if jtype == "fixed" and 0 <= parent_id < len(diffuse_tree):
            r = root_of(parent_id)
        else:
            r = idx
        group[idx] = r
        return r

    for i in range(len(diffuse_tree)):
        root_of(i)
    return group


def load_missing_top(path):
    """Object ids (first '-' token of the object folder name) whose open top gets a countertop slab."""
    if not path or not os.path.exists(path):
        return set()
    with open(path) as f:
        return {l.strip() for l in f if l.strip()}


def ensure_vertex_normals(mesh):
    """Unweld the mesh and give it usable vertex normals, in place.

    Every mesh is unwelded (unmerge_vertices keeps UVs and material) so each face owns its three corners: the per-view
    backface culling of `biased_clip` moves the vertices of back-facing faces, which requires unshared vertices.
    Authored normals are carried through. Meshes whose authored normals are all zero (placeholder `vn` lines) get the
    geometric face normal at every corner, i.e. flat shading: these are hard-edged boxes with shared corners, where
    area-averaged normals would bend around every 90-degree edge.
    """
    vn = np.asarray(mesh.vertex_normals)
    authored = vn.copy() if np.any(np.linalg.norm(vn, axis=1) > 1e-6) else None
    old_faces = np.asarray(mesh.faces).copy()
    mesh.unmerge_vertices()
    if authored is not None:
        mesh.vertex_normals = authored[old_faces.ravel()]
    else:
        flat = np.zeros((len(mesh.vertices), 3), dtype=np.float64)
        flat[mesh.faces.ravel()] = np.repeat(mesh.face_normals, 3, axis=0)
        mesh.vertex_normals = flat


def assert_textures_resolved(loaded, obj_path):
    """Raise when a material the OBJ uses declares map_Kd but trimesh resolved no texture image.

    A loader that drops textures silently produces flat gray renders and untextured GLBs, which nothing downstream
    detects (e.g. trimesh >= 5 refuses the `..` in `map_Kd ../textures/...`). Only materials the OBJ `usemtl`s count, so
    an untextured material in a material library shared by many OBJs does not trigger it. A (2, 2) image is trimesh's
    placeholder for a texture it did not find.
    """
    mtls, used = set(), set()
    for line in open(obj_path, 'r', errors='ignore'):
        if line.startswith('mtllib'):
            mtls.add(os.path.join(os.path.dirname(obj_path), line.split(None, 1)[1].strip()))
        elif line.startswith('usemtl'):
            used.add(line.split(None, 1)[1].strip())
    declared, cur = False, None
    for m in mtls:
        if not os.path.exists(m):
            continue
        for l in open(m, 'r', errors='ignore'):
            if l.startswith('newmtl'):
                cur = l.split(None, 1)[1].strip()
            elif l.startswith('map_Kd') and (not used or cur in used):
                declared = True
    if not declared:
        return
    geoms = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]
    for g in geoms:
        im = getattr(getattr(g.visual, 'material', None), 'image', None)
        if im is not None and im.size != (2, 2):
            return
    raise RuntimeError(
        f"{obj_path}: its MTL declares map_Kd but trimesh {trimesh.__version__} resolved no texture "
        f"(all sub-geometries have image=None or the 2x2 placeholder); the object would render flat gray. "
        f"Use a trimesh version that resolves `..` in texture paths, or rewrite the MTL paths relative to the "
        f"object folder.")


def load_part_meshes(entry, obj_dir):
    """Every sub-geometry of every .obj of one diffuse_tree entry, one trimesh.Trimesh per material.

    Each .obj is loaded as a Scene (process=False) so every material keeps its own UVs and texture; force='mesh' would
    merge multi-material OBJs into one mesh with a generic gray material.
    """
    meshes = []
    for rel in entry.get("objs", []):
        fp = os.path.join(obj_dir, rel)
        if not os.path.exists(fp):
            continue
        loaded = trimesh.load(fp, process=False)
        assert_textures_resolved(loaded, fp)
        if isinstance(loaded, trimesh.Scene):
            geoms = list(loaded.geometry.values())
        elif isinstance(loaded, trimesh.Trimesh):
            geoms = [loaded]
        else:
            continue
        for geom in geoms:
            if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0 and len(geom.faces) > 0:
                ensure_vertex_normals(geom)
                meshes.append(geom)
    return meshes


def make_countertop(part_meshes, base_part_id, thickness=COUNTERTOP_THICKNESS):
    """Flat slab on top of the base part spanning the assembly's horizontal extent (Y-up)."""
    all_verts = np.concatenate([m.vertices for ms in part_meshes.values() for m in ms], axis=0)
    if len(all_verts) == 0:
        return None
    min_xyz, max_xyz = all_verts.min(axis=0), all_verts.max(axis=0)

    base_meshes = part_meshes.get(base_part_id, [])
    if base_meshes:
        top_y = max(float(m.vertices[:, 1].max()) for m in base_meshes)
    else:
        top_y = float(max_xyz[1])

    dx = float(max_xyz[0] - min_xyz[0])
    dz = float(max_xyz[2] - min_xyz[2])
    cx = float((min_xyz[0] + max_xyz[0]) / 2)
    cz = float((min_xyz[2] + max_xyz[2]) / 2)
    cy = top_y + thickness / 2

    slab = trimesh.creation.box(extents=[dx, thickness, dz])
    slab.apply_translation([cx, cy, cz])
    slab.visual = trimesh.visual.ColorVisuals(
        mesh=slab,
        vertex_colors=np.tile([*COUNTERTOP_COLOR, 255], (len(slab.vertices), 1)).astype(np.uint8),
    )
    return slab


def load_object(obj_dir, missing_top):
    """object.json + part meshes + optional countertop of one source object (meshes in the source frame).

    Returns (diffuse_tree, base_part_id, part_meshes {part index: [Trimesh]}, countertop or None).
    """
    with open(os.path.join(obj_dir, "object.json")) as f:
        diffuse_tree = json.load(f)["diffuse_tree"]
    base_part_id = next((i for i, e in enumerate(diffuse_tree) if e.get("name") == "base"), 0)
    part_meshes = {pid: load_part_meshes(entry, obj_dir) for pid, entry in enumerate(diffuse_tree)}
    countertop = None
    obj_id = os.path.basename(obj_dir.rstrip("/")).split("-")[0]
    if obj_id in load_missing_top(missing_top):
        countertop = make_countertop(part_meshes, base_part_id)
    return diffuse_tree, base_part_id, part_meshes, countertop


def normalize_meshes(part_meshes, countertop):
    """Bake the TRELLIS normalization into every mesh in place: one uniform scale + bbox center from the bounds of the
    whole assembly (never per part), so parts keep their placement. Returns (center, scale) with
    v_norm = (v_obj - center) * scale."""
    meshes = [m for ms in part_meshes.values() for m in ms]
    if countertop is not None:
        meshes.append(countertop)
    mins = np.min([m.vertices.min(axis=0) for m in meshes], axis=0)
    maxs = np.max([m.vertices.max(axis=0) for m in meshes], axis=0)
    center = (mins + maxs) / 2.0
    scale = 1.0 / float((maxs - mins).max())
    for m in meshes:
        # a uniform scale + translation leaves normals unchanged; reassigned because trimesh drops them on vertex update
        vn = np.asarray(m.vertex_normals).copy()
        m.vertices = (np.asarray(m.vertices) - center) * scale
        m.vertex_normals = vn
    return center, scale


def export_glb_metal0(geoms, out_path):
    """Export a {name: mesh} dict as GLB with metallicFactor 0.

    trimesh writes a SimpleMaterial as glTF PBR without metallicFactor, whose glTF default is 1.0, so Blender would
    import every part as fully metallic (dark, view-dependent renders).
    """
    sc = trimesh.Scene(geometry=geoms)
    for g in sc.geometry.values():
        mat = getattr(getattr(g, 'visual', None), 'material', None)
        if mat is None:
            continue
        pbr = mat.to_pbr() if hasattr(mat, 'to_pbr') else mat
        pbr.metallicFactor = 0.0
        if getattr(pbr, 'roughnessFactor', None) is None:
            pbr.roughnessFactor = 1.0
        g.visual.material = pbr
    sc.export(out_path)
    return out_path


def submesh(mesh, face_keep):
    """The kept faces of `mesh` with their UVs and material (None when no face is kept)."""
    if not np.any(face_keep):
        return None
    if np.all(face_keep):
        return mesh
    faces = mesh.faces[face_keep]
    used = np.unique(faces)
    remap = np.zeros(len(mesh.vertices), dtype=np.int64)
    remap[used] = np.arange(len(used))
    sub = trimesh.Trimesh(vertices=mesh.vertices[used], faces=remap[faces], process=False)
    sub.vertex_normals = np.asarray(mesh.vertex_normals)[used]
    visual = mesh.visual
    if isinstance(visual, trimesh.visual.texture.TextureVisuals):
        uv = None if visual.uv is None else np.asarray(visual.uv)[used]
        sub.visual = trimesh.visual.TextureVisuals(uv=uv, material=visual.material)
    elif isinstance(visual, trimesh.visual.color.ColorVisuals) and len(visual.vertex_colors) > 0:
        sub.visual = trimesh.visual.ColorVisuals(
            mesh=sub, vertex_colors=np.asarray(visual.vertex_colors)[used])
    return sub


def flat_buffers(part_meshes, countertop, part_inst, base_part_id):
    """Concatenate all mesh records (parts in order, then the countertop) into flat render buffers.

    Returns a dict with vertices (N, 3) float32, faces (F, 3) int32, face_inst (F,) instance id per face, vert_rec (N,)
    record index per vertex (depth bias), vert_face (N,) owning face per vertex (backface culling; meshes are unwelded),
    vert_part (N,) source part per vertex, and records [(name, mesh, n_faces)] in face-buffer order.
    """
    V, Fc, f_inst, v_rec, v_face, v_part, records = [], [], [], [], [], [], []
    v_off = f_off = 0

    def add(mesh, inst_id, pid, name):
        nonlocal v_off, f_off
        n = len(mesh.vertices)
        lf = np.asarray(mesh.faces, dtype=np.int64)
        records.append((name, mesh, len(lf)))
        V.append(np.asarray(mesh.vertices, dtype=np.float32))
        Fc.append((lf + v_off).astype(np.int32))
        f_inst.append(np.full(len(lf), inst_id, dtype=np.int64))
        v_rec.append(np.full(n, len(records) - 1, dtype=np.int64))
        v_part.append(np.full(n, pid, dtype=np.int64))
        vf = np.empty(n, dtype=np.int64)
        vf[lf.ravel()] = np.repeat(np.arange(len(lf)) + f_off, 3)
        v_face.append(vf)
        v_off += n
        f_off += len(lf)

    for pid, meshes in part_meshes.items():
        for j, mesh in enumerate(meshes):
            add(mesh, part_inst[pid], pid, f"part{pid}_{j}")
    if countertop is not None:
        ensure_vertex_normals(countertop)
        add(countertop, part_inst[base_part_id], base_part_id, "countertop")
    return {"vertices": np.concatenate(V), "faces": np.concatenate(Fc), "face_inst": np.concatenate(f_inst),
            "vert_rec": np.concatenate(v_rec), "vert_face": np.concatenate(v_face), "vert_part": np.concatenate(v_part),
            "records": records}


# ── Cameras ───────────────────────────────────────────────────────────────────

def build_proj(fov_y, near=0.01, far=20.0):
    """OpenGL perspective projection with the y axis negated, so rasterized row 0 is the image top (PIL convention)."""
    f = 1.0 / np.tan(fov_y / 2.0)
    return np.array([
        [ f,  0,                          0,                         0],
        [ 0, -f,                          0,                         0],
        [ 0,  0, -(far+near)/(far-near), -2*far*near/(far-near)],
        [ 0,  0,                         -1,                         0],
    ], dtype=np.float32)


def look_at_c2w(eye, target=(0.0, 0.0, 0.0), world_up=(0.0, 1.0, 0.0)):
    """OpenGL-convention camera-to-world: the camera looks down its local -Z."""
    eye, target, world_up = (np.asarray(v, dtype=np.float64) for v in (eye, target, world_up))
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-6:
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -fwd
    c2w[:3, 3] = eye
    return c2w


def sample_camera_poses(n_imgs, seed, radius_scale=1.0):
    """Conditioning cameras: stratified polar angle in [60, 90] deg and azimuth in [30, 150] deg around +z (front
    hemisphere), radius in [1.9, 2.2] for the [-0.5, 0.5]^3 object. radius_scale > 1 moves the cameras out for objects
    whose bounding sphere would leave the frustum."""
    random.seed(seed)
    np.random.seed(seed)
    phi_seg   = np.linspace(np.pi / 3,      np.pi / 2,  n_imgs + 1)
    theta_seg = np.linspace(np.pi / 6, 5 * np.pi / 6, n_imgs + 1)
    phis   = [np.random.uniform(phi_seg[i],   phi_seg[i + 1])   for i in range(n_imgs)]
    thetas = [np.random.uniform(theta_seg[i], theta_seg[i + 1]) for i in range(n_imgs)]
    random.shuffle(phis)
    random.shuffle(thetas)
    poses = []
    for phi, theta in zip(phis, thetas):
        r = np.random.uniform(1.9, 2.2) * radius_scale
        x = r * np.sin(phi) * np.cos(theta)
        z = r * np.sin(phi) * np.sin(theta)
        y = r * np.cos(phi)
        poses.append((x, y, z))
    return poses


def feature_camera_poses(n_views, seed, radius=FEATURE_RADIUS):
    """TRELLIS feature-render views (dataset_toolkits/render.py): Hammersley sphere with a seed-deterministic offset.
    TRELLIS samples in a Z-up frame; the internal frame is Y-up, so y and z are swapped."""
    rng = np.random.RandomState(seed)
    offset = (rng.rand(), rng.rand())
    poses = []
    for i in range(n_views):
        yaw, pitch = sphere_hammersley_sequence(i, n_views, offset)
        x = radius * np.cos(yaw) * np.cos(pitch)
        z = radius * np.sin(yaw) * np.cos(pitch)
        y = radius * np.sin(pitch)
        poses.append((x, y, z))
    return poses


def min_camera_radius(vertices, fov_deg, margin=0.95):
    """Smallest camera distance at which the object's bounding sphere fits the frustum (with margin): a sphere of radius
    rho at distance d subtends asin(rho / d). The fixed r = 2 / fov 40 convention clips objects that fill the unit cube
    in more than one axis."""
    half = (vertices.max(axis=0) - vertices.min(axis=0)) / 2.0
    rho = float(np.linalg.norm(half))
    return rho / np.sin(np.deg2rad(fov_deg / 2) * margin)


def poses_to_mvps(poses, fov_deg, device, targets=None):
    """Camera positions (each looking at the origin, or at its entry of `targets`) -> (B, 4, 4) MVPs, the list of
    OpenGL c2w, and the (B, 3) camera positions."""
    proj = torch.tensor(build_proj(np.deg2rad(fov_deg)), dtype=torch.float32, device=device)
    mvps, c2ws = [], []
    for k, pos in enumerate(poses):
        c2w = look_at_c2w(pos) if targets is None else look_at_c2w(pos, target=tuple(targets[k]))
        c2ws.append(c2w)
        mvps.append(proj @ torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=device))
    cam_pos = torch.tensor(np.array(poses, dtype=np.float32), device=device)
    return torch.stack(mvps), c2ws, cam_pos


def write_transforms(folder, c2ws, fov_rad, scale, offset, file_paths=None):
    """transforms.json in the schema of blender_script/render.py (OpenGL c2w + camera_angle_x), on-disk frame."""
    frames = []
    for i, c2w in enumerate(c2ws):
        frames.append({
            "file_path": file_paths[i] if file_paths else f"{i:03d}.png",
            "camera_angle_x": fov_rad,
            "transform_matrix": out_c2w(c2w),
        })
    with open(os.path.join(folder, "transforms.json"), "w") as f:
        json.dump({
            "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            "scale": scale,
            "offset": list(offset),
            "frame": OUT_FRAME,
            "frame_note": FRAME_NOTE,
            "frames": frames,
        }, f, indent=4)


# ── Rasterization ─────────────────────────────────────────────────────────────

def cull_inputs(v_t, f_t, vf_t, cam_pos):
    """Winding-derived face normals and centers for `biased_clip`'s backface culling."""
    fv = f_t.long()
    v0, v1, v2 = v_t[fv[:, 0]], v_t[fv[:, 1]], v_t[fv[:, 2]]
    return {"face_normal": F.normalize(torch.cross(v1 - v0, v2 - v0, dim=-1), dim=-1),
            "face_center": (v0 + v1 + v2) / 3.0, "vertex_face_id": vf_t, "cam_pos": cam_pos}


def biased_clip(vertices, mvps, vertex_record_id, cull=None):
    """Clip-space vertices with the per-record NDC-z bias (DEPTH_BIAS_EPS).

    cull (optional) emulates glTF doubleSided=false backface culling, which nvdiffrast lacks: without it a coincident
    interior / exterior surface pair is resolved by load order instead of facing. Vertices of back-facing faces are
    pushed past the far plane (z := 2w), so the rasterizer clips those faces. Requires unwelded meshes. Dict with
    face_normal (F, 3), face_center (F, 3), vertex_face_id (N,), cam_pos (B, 3).
    """
    N = vertices.shape[0]
    ones = torch.ones(N, 1, device=vertices.device)
    v_hom = torch.cat([vertices, ones], dim=1)
    v_clip = torch.einsum('bij,nj->bni', mvps, v_hom).contiguous()
    bias = (vertex_record_id.to(v_clip.dtype) * DEPTH_BIAS_EPS).view(1, N, 1)
    v_clip[..., 2:3] = v_clip[..., 2:3] + bias * v_clip[..., 3:4]
    if cull is not None:
        to_face = cull["cam_pos"][:, None, :] - cull["face_center"][None]   # (B, F, 3)
        front = (cull["face_normal"][None] * to_face).sum(-1) > 0           # (B, F)
        v_front = front[:, cull["vertex_face_id"]]                          # (B, N)
        v_clip[..., 2] = torch.where(v_front, v_clip[..., 2], 2.0 * v_clip[..., 3])
    return v_clip.contiguous()


@torch.no_grad()
def render_seg(glctx, vertices, faces, face_inst_id, mvps, vertex_record_id, H, W, cull=None):
    """Single-pass instance-id render (no shading, no antialiasing). Returns (B, H, W) uint8: 0 = background,
    value = instance + 1."""
    v_clip = biased_clip(vertices, mvps, vertex_record_id, cull=cull)
    rast, _ = dr.rasterize(glctx, v_clip, faces, resolution=(H, W))
    covered = rast[..., 3] > 0
    tri_idx = (rast[..., 3].long() - 1).clamp(min=0)
    ids = face_inst_id[tri_idx] + 1
    ids = torch.where(covered, ids, torch.zeros_like(ids))
    return ids.to(torch.uint8).cpu()


# ── Interior removal ──────────────────────────────────────────────────────────

def fibonacci_sphere(n):
    """n points distributed uniformly on the unit sphere."""
    golden = (1 + 5 ** 0.5) / 2
    i = np.arange(n, dtype=np.float64)
    theta = 2 * np.pi * i / golden
    phi = np.arccos(1 - 2 * (i + 0.5) / n)
    return np.column_stack([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])


def face_segments(mesh, split_angle_deg=IR_SPLIT_ANGLE):
    """Over-segmentation into near-planar patches: faces are adjacent when they share an edge and their normals differ
    by less than split_angle_deg. Interior walls meet the exterior at ~90 degree edges, so they form separate patches
    that are entirely invisible.

    All faces incident to an edge are paired (not only manifold pairs): primitive-built objects share most edges
    between 4-8 coincident faces, which manifold face adjacency would ignore.
    """
    n_faces = len(mesh.faces)
    edges = mesh.edges_sorted                 # (3F, 2), row-aligned with
    efaces = mesh.edges_face                  # the owning face index
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    e_s, f_s = edges[order], efaces[order]
    change = np.any(e_s[1:] != e_s[:-1], axis=1)
    starts = np.concatenate([[0], np.nonzero(change)[0] + 1, [len(e_s)]])
    normals = mesh.face_normals
    cos_thr = np.cos(np.radians(split_angle_deg))
    rows, cols = [], []
    for a, b in zip(starts[:-1], starts[1:]):
        grp = f_s[a:b]
        for i in range(len(grp) - 1):
            ni = normals[grp[i]]
            for j in range(i + 1, len(grp)):
                if float(ni @ normals[grp[j]]) > cos_thr:
                    rows.append(grp[i]); cols.append(grp[j])
    rows, cols = np.array(rows + cols, dtype=np.int64), np.array(cols + rows, dtype=np.int64)
    F2F = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_faces, n_faces))
    n_seg, labels = connected_components(F2F, directed=False)
    print(f"  Over-segmentation: {n_faces} faces -> {n_seg} segments")
    return labels


def visible_faces(glctx, v_t, f_t, n_views=IR_VIEWS, res=IR_RES, chunk=16):
    """Faces that win the depth test in at least one view from n_views Fibonacci-sphere viewpoints at 2.5x the
    bounding radius (no culling: front and back hits both count)."""
    device = v_t.device
    res = max(64, (res + 7) // 8 * 8)   # CudaRaster wants multiples of 8
    vmin, vmax = v_t.min(0).values, v_t.max(0).values
    center = (vmin + vmax) / 2
    radius = float(torch.linalg.norm(v_t - center, dim=1).max().clamp(min=1e-6))
    cam_dist = radius * 2.5
    fov_rad = 2.0 * np.arctan(radius * 1.2 / cam_dist)

    proj = torch.tensor(build_proj(fov_rad), dtype=torch.float32, device=device)
    center_np = center.cpu().numpy().astype(np.float64)
    mvps = []
    for d in fibonacci_sphere(n_views):
        c2w = look_at_c2w(center_np + cam_dist * d, target=center_np)
        mvps.append(proj @ torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=device))
    mvps = torch.stack(mvps)

    v_h = torch.cat([v_t, torch.ones_like(v_t[:, :1])], dim=1)
    visible = torch.zeros(f_t.shape[0], dtype=torch.bool, device=device)
    for s in range(0, n_views, chunk):
        v_clip = torch.einsum("bij,nj->bni", mvps[s:s + chunk], v_h).contiguous()
        rast, _ = dr.rasterize(glctx, v_clip, f_t, resolution=(res, res))
        ids = rast[..., 3].long().reshape(-1)
        ids = ids[ids > 0] - 1
        visible[ids] = True
    return visible.cpu().numpy()


def remove_interior(glctx, buf, v_t, f_t):
    """Per-face keep mask: a whole patch of `face_segments` is kept when any of its faces is visible.
    Returns (keep (F,) bool, the welded mesh, stats dict)."""
    combined = trimesh.Trimesh(vertices=buf["vertices"], faces=buf["faces"], process=False)
    # re-weld: the unwelded records would make every face its own segment; merging exact duplicates restores the
    # face connectivity and keeps face order and count, so per-face visibility carries over 1:1
    combined.merge_vertices()
    labels = face_segments(combined)
    visible = visible_faces(glctx, v_t, f_t)
    print(f"    GPU visibility: {int(visible.sum()):,}/{len(visible):,} faces ({IR_VIEWS} views @ {IR_RES}^2)")
    n_segments = int(labels.max()) + 1
    seg_visible = np.zeros(n_segments, dtype=bool)
    seg_visible[labels[visible]] = True
    keep = seg_visible[labels]

    n_faces, n_kept = len(keep), int(keep.sum())
    n_removed = n_faces - n_kept
    removed_frac = n_removed / max(n_faces, 1)
    visible_frac = int(visible.sum()) / max(n_faces, 1)
    # advisory warnings (the outputs are always written): thresholds separate plausible results (2-33 % removed,
    # ~13-15 % directly visible) from broken ones
    warnings = []
    if n_segments > 0.8 * n_faces:
        warnings.append(f"degenerate segmentation: {n_segments} segments for {n_faces} faces "
                        "(adjacency broken? unwelded vertices / non-manifold edges)")
    if removed_frac > 0.5:
        warnings.append(f"over-removal: {100*removed_frac:.1f}% of faces removed")
    if n_removed == 0 and n_segments < 30:
        warnings.append(f"nothing removed with only {n_segments} segments "
                        "(segmentation too coarse to separate interior?)")
    if visible_frac < 0.05:
        warnings.append(f"only {100*visible_frac:.1f}% of faces ray-hit "
                        "(ir_views/ir_res too low for this geometry?)")
    for w in warnings:
        print(f"    WARNING: {w}")
    stats = {
        "n_faces": n_faces, "n_segments": n_segments, "n_visible": int(visible.sum()), "n_kept": n_kept,
        "n_removed": n_removed, "removed_frac": round(removed_frac, 4), "visible_frac": round(visible_frac, 4),
        "params": {"ir_views": IR_VIEWS, "ir_res": IR_RES, "ir_connectivity": "angle", "ir_split_angle": IR_SPLIT_ANGLE},
        "warnings": warnings,
    }
    return keep, combined, stats


# ── Main ──────────────────────────────────────────────────────────────────────

def render_object(obj, data_root, root, n_imgs=20, seed=42, resolution=512, missing_top=DEFAULT_MISSING_TOP):
    """Render one source object `obj` (path under data_root) into the dataset root `root`. Returns its key.

    RGB comes from Blender rendering the exported GLBs at the cameras written to transforms.json; nvdiffrast renders the
    instance masks and the face visibility of the interior removal. Each rigid group (a part plus the parts fixed to
    it) is one instance. Besides the renders (README, Output layout), raw/<obj>/ receives transform.json (object ->
    normalized frame: center, scale, offset), metadata.json (instance -> mask value, color, joint type, label),
    parts/articulation.json (per-instance joint type, axis, range in the normalized Z-up frame) and
    mesh_input/stats.json (interior-removal statistics and warnings). Masks are uint8, 0 = background,
    value = instance + 1. mesh.ply and articulation.json are written last, after the Blender pass, so an object that
    fails part-way through is not taken as complete by a resumed build."""
    obj_dir = os.path.join(data_root, obj)
    obj = obj.strip("/")
    key = obj.replace("/", "__")
    raw_dir = os.path.join(root, "raw", obj)
    renders_dir = os.path.join(root, "renders", key)
    cond_dir = os.path.join(root, "renders_cond", key)
    seg_dir = os.path.join(cond_dir, "seg")
    parts_dir = os.path.join(raw_dir, "parts")
    for d in (os.path.join(cond_dir, "imgs"), seg_dir, parts_dir, renders_dir):
        os.makedirs(d, exist_ok=True)

    diffuse_tree, base_part_id, part_meshes, countertop = load_object(obj_dir, missing_top)
    n_parts = len(diffuse_tree)
    print(f"\nObject : {obj}  ({n_parts} parts)")
    if countertop is not None:
        print(f"  Added countertop slab (assigned to base part {base_part_id})")

    # rigid groups: parts merged through 'fixed' joints share one instance id
    part_group = compute_rigid_groups(diffuse_tree)
    unique_groups = sorted(set(part_group.values()))
    group_inst = {g: i for i, g in enumerate(unique_groups)}
    part_inst = {pid: group_inst[part_group[pid]] for pid in range(n_parts)}
    if len(unique_groups) > 255:
        raise ValueError(f"{obj}: {len(unique_groups)} instances exceed the uint8 "
                         "id-mask limit of 255 (0 is reserved for background)")

    # normalize everything to [-0.5, 0.5]^3
    center, scale = normalize_meshes(part_meshes, countertop)
    offset = (-center * scale).tolist()
    print(f"  Normalized: center={np.round(center, 4).tolist()}  scale={scale:.4f}")
    with open(os.path.join(raw_dir, "transform.json"), "w") as f:
        json.dump({
            "center": center.tolist(),
            "scale": scale,
            "offset": offset,
            "convention": "v_norm = (v_obj - center) * scale = v_obj * scale + offset",
        }, f, indent=2)

    buf = flat_buffers(part_meshes, countertop, part_inst, base_part_id)
    vertices = buf["vertices"]
    device = torch.device("cuda")
    v_t = torch.tensor(vertices, device=device)
    f_t = torch.tensor(buf["faces"], device=device)
    fi_t = torch.tensor(buf["face_inst"], device=device)
    vr_t = torch.tensor(buf["vert_rec"], device=device)
    vf_t = torch.tensor(buf["vert_face"], device=device)

    # conditioning cameras + instance masks
    cond_scale = max(1.0, min_camera_radius(vertices, FOV_DEG) / 1.9)
    if cond_scale > 1.0:
        print(f"  Camera radius bumped x{cond_scale:.2f} (bounding sphere would clip the frustum)")
    poses = sample_camera_poses(n_imgs, seed, radius_scale=cond_scale)
    mvps, cond_c2ws, cond_cam = poses_to_mvps(poses, FOV_DEG, device)
    write_transforms(cond_dir, cond_c2ws, float(np.deg2rad(FOV_DEG)), scale, offset,
                     file_paths=[f"imgs/{i:02d}.png" for i in range(len(poses))])
    glctx = dr.RasterizeCudaContext()
    seg_ids = render_seg(glctx, v_t, f_t, fi_t, mvps, vr_t, resolution, resolution,
                         cull=cull_inputs(v_t, f_t, vf_t, cond_cam))
    for i, ids in enumerate(seg_ids):
        Image.fromarray(ids.numpy(), "L").save(os.path.join(seg_dir, f"{i:02d}.png"))

    # feature-view cameras: assembly + every instance, same poses
    f_radius = max(FEATURE_RADIUS, min_camera_radius(vertices, FEATURE_FOV_DEG))
    f_c2ws = [look_at_c2w(p) for p in feature_camera_poses(N_FEATURE_VIEWS, seed, radius=f_radius)]
    part_render_dirs = {g: os.path.join(root, "renders", f"{key}__part_{group_inst[g]}") for g in unique_groups}
    for folder in [renders_dir] + list(part_render_dirs.values()):
        os.makedirs(folder, exist_ok=True)
        write_transforms(folder, f_c2ws, float(np.deg2rad(FEATURE_FOV_DEG)), scale, offset)

    # metadata.json: instance -> mask value, color, joint type, label
    instances = {}
    for g, inst in group_inst.items():
        jt = diffuse_tree[g].get("joint", {}).get("type", "fixed")
        instances[inst] = {
            "mask_value": inst + 1,
            "color": list(PART_COLORS[inst % len(PART_COLORS)]),
            "joint_type": jt,
            "label": part_label(diffuse_tree[g], jt),
        }
    with open(os.path.join(raw_dir, "metadata.json"), "w") as f:
        json.dump({"instances": instances}, f, indent=2)

    # per-instance GLBs + part mesh.ply (part geometry as is: faces hidden in the assembly are real part surface)
    print("  Exporting part GLBs...")
    for g in unique_groups:
        inst = group_inst[g]
        geoms = {}
        for pid in range(n_parts):
            if part_group[pid] != g:
                continue
            for j, mesh in enumerate(part_meshes[pid]):
                geoms[f"part{pid}_{j}"] = mesh
        if countertop is not None and part_group[base_part_id] == g:
            geoms["countertop"] = countertop
        if not geoms:
            print(f"  WARNING: instance {inst} (group {g}) has no geometry")
            continue
        out_path = os.path.join(parts_dir, f"part_{inst}.glb")
        export_glb_metal0(geoms, out_path)
        jt = diffuse_tree[g].get("joint", {}).get("type", "fixed")
        print(f"    part_{inst} (group {g}, {jt}): {len(geoms)} objs -> {os.path.getsize(out_path) / 1024:.1f} KB")
        part_ply = trimesh.util.concatenate(
            [trimesh.Trimesh(vertices=m.vertices, faces=m.faces, process=False) for m in geoms.values()])
        part_ply.merge_vertices()
        part_ply.vertices = out_pts(part_ply.vertices)
        part_ply.export(os.path.join(part_render_dirs[g], "mesh.ply"))

    assembly_path = os.path.join(raw_dir, "assembly.glb")
    export_glb_metal0({name: mesh for name, mesh, _ in buf["records"]}, assembly_path)
    print(f"  assembly.glb: {len(buf['records'])} records ({os.path.getsize(assembly_path) / 1024:.1f} KB)")

    # Blender RGB: assembly GLB at the feature and conditioning cameras, each part GLB at the feature cameras
    print("  RGB via Blender...")
    with tempfile.TemporaryDirectory() as tmp:
        asm = dedup_coincident_glb(assembly_path, os.path.join(tmp, "assembly_dedup.glb"))
        for out_dir in (renders_dir, cond_dir):
            blender_render_views(asm, os.path.join(out_dir, "transforms.json"), out_dir, resolution=resolution)
        for g in unique_groups:
            inst = group_inst[g]
            pglb = os.path.join(parts_dir, f"part_{inst}.glb")
            if os.path.exists(pglb):
                pded = dedup_coincident_glb(pglb, os.path.join(tmp, f"part_{inst}_dedup.glb"))
                blender_render_views(pded, os.path.join(part_render_dirs[g], "transforms.json"), part_render_dirs[g],
                                     resolution=resolution)

    # interior removal -> mesh_input GLB + assembly mesh.ply
    print("  Interior removal...")
    keep, combined, stats = remove_interior(glctx, buf, v_t, f_t)
    mesh_input_dir = os.path.join(raw_dir, "mesh_input")
    os.makedirs(mesh_input_dir, exist_ok=True)
    geoms, f_off = {}, 0
    for name, mesh, n_f in buf["records"]:
        sub = submesh(mesh, keep[f_off:f_off + n_f])
        f_off += n_f
        if sub is not None:
            geoms[name] = sub
    mesh_input_path = os.path.join(mesh_input_dir, f"{os.path.basename(obj)}.glb")
    export_glb_metal0(geoms, mesh_input_path)
    print(f"    mesh_input: kept {stats['n_kept']:,}/{stats['n_faces']:,} faces in {len(geoms)} records")
    kept_faces = combined.faces[keep]
    used = np.unique(kept_faces)
    remap = np.zeros(len(combined.vertices), dtype=np.int64)
    remap[used] = np.arange(len(used))
    mesh_ply = trimesh.Trimesh(vertices=out_pts(combined.vertices[used]), faces=remap[kept_faces], process=False)
    mesh_ply.export(os.path.join(renders_dir, "mesh.ply"))
    with open(os.path.join(mesh_input_dir, "stats.json"), "w") as f:
        json.dump({"object": obj, **stats}, f, indent=2)

    # articulation.json: per-instance joint in the normalized on-disk frame. Directions are invariant under uniform
    # scale + translation; prismatic ranges are distances (scaled), revolute / continuous ranges are angles.
    articulation = {}
    for g in unique_groups:
        joint = diffuse_tree[g].get("joint", {})
        jtype = joint.get("type", "fixed")
        info = {"label": part_label(diffuse_tree[g], jtype), "joint_type": jtype}
        if jtype in ANIMATED_JOINTS:
            axis = joint.get("axis", {})
            origin = np.asarray(axis.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
            info["axis_origin"] = out_pts((origin - center) * scale).tolist()
            info["axis_direction"] = out_pts(axis.get("direction", [0.0, 1.0, 0.0])).tolist()
            if jtype == "continuous":
                info["range"] = [0.0, CONTINUOUS_ANIM_DEGREES]
            elif jtype == "prismatic":
                info["range"] = [v * scale for v in joint.get("range", [0, 0])]
            else:
                info["range"] = joint.get("range", [0, 0])
        else:
            info["axis_origin"] = None
            info["axis_direction"] = None
            info["range"] = None
        articulation[group_inst[g]] = info
    with open(os.path.join(parts_dir, "articulation.json"), "w") as f:
        json.dump({"instances": articulation, "frame": OUT_FRAME, "frame_note": FRAME_NOTE}, f, indent=2)

    print(f"  Done: {key} ({len(poses)} conditioning views, {len(unique_groups)} instances)")
    return key


def is_rendered(obj, root):
    """An object is done when mesh.ply, transforms.json and articulation.json exist (render_object writes mesh.ply and
    articulation.json last, so a failed render leaves the object to be redone)."""
    key = obj.replace("/", "__")
    return (os.path.isfile(os.path.join(root, "renders", key, "mesh.ply"))
            and os.path.isfile(os.path.join(root, "renders", key, "transforms.json"))
            and os.path.isfile(os.path.join(root, "raw", obj, "parts", "articulation.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render articulated objects into the dataset layout "
                                                 "(Blender RGB, nvdiffrast masks)")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--obj", help="one object path under --data_root, e.g. StorageFurniture/45776")
    which.add_argument("--split_file", help='every object of a split file {"train": [...], "test": [...]}; objects '
                                            'already rendered are skipped')
    parser.add_argument("--data_root", required=True, help="source root")
    parser.add_argument("--root", required=True, help="dataset root (renders/, renders_cond/, raw/, ...)")
    parser.add_argument("--rank", type=int, default=0, help="with --split_file: render every world_size-th object "
                                                            "from this one (one job per rank)")
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--n_imgs", type=int, default=20, help="conditioning views")
    parser.add_argument("--seed", type=int, default=-1,
                        help="camera seed; -1 derives a stable per-object seed from the object path")
    parser.add_argument("--resolution", type=int, default=512, help="image side in pixels")
    parser.add_argument("--missing_top", default=DEFAULT_MISSING_TOP,
                        help="object ids that get a countertop slab")
    args = parser.parse_args()
    if args.obj:
        render_object(args.obj, args.data_root, args.root, args.n_imgs, obj_seed(args.obj, args.seed),
                      args.resolution, args.missing_top)
        sys.exit(0)

    with open(args.split_file) as f:
        objs = [o.strip("/") for v in json.load(f).values() for o in v]
    objs = objs[args.rank::args.world_size]
    todo = [o for o in objs if not is_rendered(o, args.root)]
    print(f"{len(objs)} objects, {len(objs) - len(todo)} already rendered, {len(todo)} to render")
    failed = []
    for n, o in enumerate(todo):
        print(f"[{n + 1}/{len(todo)}] {o}")
        try:
            render_object(o, args.data_root, args.root, args.n_imgs, obj_seed(o, args.seed), args.resolution,
                          args.missing_top)
        except Exception as e:
            print(f"FAILED {o}: {e!r}")
            failed.append(o)
    print(f"rendered {len(todo) - len(failed)}, failed {len(failed)}" + (": " + " ".join(failed) if failed else ""))
    sys.exit(1 if failed else 0)
