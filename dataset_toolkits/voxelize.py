"""Voxelize every assembly and part of a dataset root at 64^3 in the TRELLIS grid.

    python dataset_toolkits/voxelize.py --root <dataset root>
"""

import os
import glob
import argparse

import numpy as np
import open3d as o3d
import utils3d


def voxelize_mesh(ply_path, resolution=64):
    """Voxel centers (N, 3) of a mesh in [-0.5, 0.5]^3, or None for an empty mesh. Same voxelization as the upstream
    TRELLIS toolkit (open3d, vertices clamped to the unit cube); all meshes of an object share its normalized frame, so
    part voxels sit at their place in the object's grid."""
    mesh = o3d.io.read_triangle_mesh(ply_path)
    if len(mesh.triangles) == 0:
        return None
    # clamp vertices to the range [-0.5, 0.5]
    vertices = np.clip(np.asarray(mesh.vertices), -0.5 + 1e-6, 0.5 - 1e-6)
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=1 / resolution,
        min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    vertices = np.array([voxel.grid_index for voxel in voxel_grid.get_voxels()])
    assert np.all(vertices >= 0) and np.all(vertices < resolution), \
        "Some vertices are out of bounds"
    return (vertices + 0.5) / resolution - 0.5


def find_keys(root):
    """Keys (renders/ subfolder names, parts included) that have a mesh.ply."""
    hits = glob.glob(os.path.join(root, "renders", "*", "mesh.ply"))
    return sorted(os.path.basename(os.path.dirname(h)) for h in hits)


def main():
    parser = argparse.ArgumentParser(description="Voxelize assemblies and parts (64^3, TRELLIS grid)")
    parser.add_argument("--root", required=True,
                        help="dataset root; reads renders/<key>/mesh.ply (assemblies and parts), writes voxels/<key>.ply")
    parser.add_argument("--resolution", type=int, default=64, help="grid resolution")
    parser.add_argument("--overwrite", action="store_true", help="re-voxelize existing outputs")
    args = parser.parse_args()

    keys = find_keys(args.root)
    if not keys:
        print(f"No renders/<key>/mesh.ply under {args.root}")
        return
    voxels_dir = os.path.join(args.root, "voxels")
    os.makedirs(voxels_dir, exist_ok=True)

    for key in keys:
        out = os.path.join(voxels_dir, f"{key}.ply")
        if os.path.exists(out) and not args.overwrite:
            print(f"  {key}: exists, skipping")
            continue
        pts = voxelize_mesh(os.path.join(args.root, "renders", key, "mesh.ply"), args.resolution)
        if pts is None:
            print(f"  {key}: empty mesh, skipped")
            continue
        utils3d.io.write_ply(out, pts)
        print(f"  {key}: {len(pts):,} voxels")


if __name__ == "__main__":
    main()
