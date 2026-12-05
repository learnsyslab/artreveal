"""Build metadata.csv of a dataset root (one row per assembly and per part) and merge the train / test split.

    python dataset_toolkits/build_metadata.py --root <dataset root> --split_file <splits.json>
"""

import os
import json
import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

DEFAULT_SPLIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "singapo_pm_split.json")


def read_split(split_file):
    """{object: split} from a flat split file."""
    with open(split_file) as f:
        splits = json.load(f)
    return {obj.strip('/'): name for name, objs in splits.items() for obj in objs}


def _count_pngs(d):
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d) if f.endswith(".png"))


def _ply_num_verts(path):
    """Vertex count from a .ply header only (no body parse). 0 if absent.
    Equals the SLAT latent's voxel count (slat_enc preserves coords), and is
    what SLat uses for memory-balanced batching ('num_voxels' column)."""
    if not os.path.exists(path):
        return 0
    try:
        with open(path, "rb") as f:
            for line in f:
                if line.startswith(b"element vertex"):
                    return int(line.split()[-1])
                if line.startswith(b"end_header"):
                    break
    except Exception:
        pass
    return 0


def _n_views(render_dir):
    tf = os.path.join(render_dir, "transforms.json")
    if not os.path.exists(tf):
        return 0
    try:
        with open(tf) as f:
            return len(json.load(f).get("frames", []))
    except Exception:
        return 0


def find_keys(root):
    """{base_key: [instance ids]} from the folders of <root>/renders."""
    renders_root = os.path.join(root, "renders")
    objects = {}
    if not os.path.isdir(renders_root):
        return objects
    for name in sorted(os.listdir(renders_root)):
        if not os.path.isdir(os.path.join(renders_root, name)):
            continue
        if "__part_" in name:
            base, part = name.rsplit("__part_", 1)
            objects.setdefault(base, []).append(int(part))
        else:
            objects.setdefault(name, [])
    for parts in objects.values():
        parts.sort()
    return objects


def scan_object(root, key, part_ids):
    """One row per key (assembly + parts) for this object.

    Columns: sha256 (= key), local_path, rendered, voxelized, num_voxels, is_assembly / assembly_key (part rows point to
    their object's key), instance (-1 = assembly), n_views, cond_rendered (the assembly has imgs/ and seg/, propagated
    to its part rows), mask_value / label / joint_type (from metadata.json; assembly rows get label 'assembly' and
    mask_value -1) and the interior-removal statistics."""
    obj_dir = os.path.join(root, "raw", key.replace("__", os.sep))
    obj_rel = os.path.relpath(obj_dir, root).replace(os.sep, "/")
    if obj_rel.startswith("raw/"):
        obj_rel = obj_rel[len("raw/"):]
    path_parts = obj_rel.split("/")
    cond = os.path.join(root, "renders_cond", key)

    instances = {}
    meta_fp = os.path.join(obj_dir, "metadata.json")
    if os.path.exists(meta_fp):
        try:
            with open(meta_fp) as f:
                instances = json.load(f).get("instances", {})
        except Exception:
            pass
    n_instances = len(instances)

    mesh_input_dir = os.path.join(obj_dir, "mesh_input")
    mesh_input_glbs = [f for f in os.listdir(mesh_input_dir)
                       if f.endswith(".glb")] if os.path.isdir(mesh_input_dir) else []

    ir = {"ir_n_faces": 0, "ir_n_segments": 0, "ir_removed_frac": float("nan"),
          "ir_visible_frac": float("nan"), "ir_n_warnings": 0, "ir_warnings": ""}
    stats_fp = os.path.join(mesh_input_dir, "stats.json")
    if os.path.exists(stats_fp):
        try:
            with open(stats_fp) as f:
                s = json.load(f)
            ir.update({
                "ir_n_faces": s.get("n_faces", 0),
                "ir_n_segments": s.get("n_segments", 0),
                "ir_removed_frac": s.get("removed_frac", float("nan")),
                "ir_visible_frac": s.get("visible_frac", float("nan")),
                "ir_n_warnings": len(s.get("warnings", [])),
                "ir_warnings": "; ".join(s.get("warnings", [])),
            })
        except Exception:
            pass

    parts_dir = os.path.join(obj_dir, "parts")
    n_part_glbs = sum(1 for f in os.listdir(parts_dir)
                      if f.startswith("part_") and f.endswith(".glb")) \
        if os.path.isdir(parts_dir) else 0

    n_cond_imgs = _count_pngs(os.path.join(cond, "imgs"))
    n_seg = _count_pngs(os.path.join(cond, "seg"))
    cond_rendered = n_cond_imgs > 0 and n_seg > 0

    rows = []
    for inst_id in [-1] + part_ids:
        k = key if inst_id < 0 else f"{key}__part_{inst_id}"
        render_dir = os.path.join(root, "renders", k)
        if inst_id < 0:
            if mesh_input_glbs:
                local_path = os.path.relpath(
                    os.path.join(mesh_input_dir, mesh_input_glbs[0]), root)
            else:
                local_path = os.path.relpath(os.path.join(obj_dir, "assembly.glb"), root)
        else:
            local_path = os.path.relpath(
                os.path.join(parts_dir, f"part_{inst_id}.glb"), root)
        inst_meta = instances.get(str(inst_id), {})
        row = {
            "sha256": k,
            "object": obj_rel,
            "is_assembly": inst_id < 0,
            "assembly_key": key,                 # part rows point back to their object
            "instance": inst_id,                 # -1 = full assembly
            "local_path": local_path.replace(os.sep, "/"),
            "rendered": _n_views(render_dir) > 0,
            "n_views": _n_views(render_dir),
            "voxelized": os.path.exists(os.path.join(root, "voxels", f"{k}.ply")),
            "num_voxels": _ply_num_verts(os.path.join(root, "voxels", f"{k}.ply")),
            "cond_rendered": cond_rendered,
            # seg pngs encode instances as mask_value (0 = background)
            "mask_value": -1 if inst_id < 0 else inst_meta.get("mask_value", inst_id + 1),
            "label": "assembly" if inst_id < 0 else inst_meta.get("label", ""),
            "joint_type": "" if inst_id < 0 else inst_meta.get("joint_type", ""),
        }
        if inst_id < 0:  # object-level bookkeeping on the assembly row only
            row.update({
                "category": path_parts[0] if path_parts else "",
                "obj_id": path_parts[-1] if path_parts else "",
                "n_instances": n_instances,
                "n_cond_imgs": n_cond_imgs,
                "n_seg": n_seg,
                "seg_rgb": _count_pngs(os.path.join(cond, "seg_rgb")) > 0,
                "assembly": os.path.exists(os.path.join(obj_dir, "assembly.glb")),
                "mesh_input": len(mesh_input_glbs) > 0,
                "n_part_glbs": n_part_glbs,
                "parts_complete": n_part_glbs > 0 and n_part_glbs == n_instances,
                "articulation": os.path.exists(os.path.join(parts_dir, "articulation.json")),
                **ir,
            })
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Build metadata.csv of a dataset root")
    parser.add_argument("--root", required=True,
                        help="Dataset root (renders/, renders_cond/, raw/, voxels/, ...)")
    parser.add_argument("--split_file", type=str, default=DEFAULT_SPLIT_FILE,
                        help="flat split file {\"train\": [obj, ...], \"test\": [...]} (objects as source-relative "
                             "paths) merged as the 'split' column ('' disables); objects without renders are listed "
                             "in <root>/missing_objects.txt")
    args = parser.parse_args()

    split_map = {}
    if args.split_file and os.path.exists(args.split_file):
        split_map = read_split(args.split_file)

    objects = find_keys(args.root)
    print(f"Found {len(objects)} objects "
          f"({sum(len(p) for p in objects.values())} part renders) under {args.root}/renders")
    if not objects:
        return

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        row_lists = list(tqdm(
            ex.map(lambda kv: scan_object(args.root, kv[0], kv[1]), objects.items()),
            total=len(objects), desc="Scanning objects"))
    metadata = pd.DataFrame([r for rows in row_lists for r in rows]).set_index("sha256")
    metadata["split"] = metadata["object"].map(split_map).fillna("")

    # stage outputs keyed by file existence (same truth as 'voxelized'):
    # features/<model>/<key>.npz -> feature_<model>,
    # ss_latents/<model>/<key>.npz -> ss_latent_<model>,
    # latents/<model>/<key>.npz -> latent_<model>
    for subdir, prefix in [("features", "feature_"), ("ss_latents", "ss_latent_"),
                           ("latents", "latent_")]:
        stage_root = os.path.join(args.root, subdir)
        if not os.path.isdir(stage_root):
            continue
        for model in sorted(os.listdir(stage_root)):
            model_dir = os.path.join(stage_root, model)
            if not os.path.isdir(model_dir):
                continue
            done = {os.path.splitext(f)[0] for f in os.listdir(model_dir) if f.endswith(".npz")}
            metadata[f"{prefix}{model}"] = metadata.index.isin(done)

    # keep the columns of an existing metadata.csv that this scan does not produce
    csv_fp = os.path.join(args.root, "metadata.csv")
    if os.path.exists(csv_fp):
        prev = pd.read_csv(csv_fp).set_index("sha256")
        extra_cols = [c for c in prev.columns if c not in metadata.columns]
        if extra_cols:
            print(f"Preserving columns from previous metadata.csv: {extra_cols}")
            metadata = metadata.join(prev[extra_cols], how="left")
    metadata.to_csv(csv_fp)

    assemblies = metadata[metadata["instance"] < 0]
    lines = [
        "Statistics:",
        f"  - Objects               : {len(assemblies)}",
        f"  - Rows (incl. parts)    : {len(metadata)}",
        f"  - rendered              : {int(metadata['rendered'].sum())}",
        f"  - voxelized             : {int(metadata['voxelized'].sum())}",
        *[f"  - {c:<22}: {int(metadata[c].sum())}"
          for c in metadata.columns
          if c.startswith(("feature_", "ss_latent_", "latent_"))],
        f"  - cond imgs             : {int((assemblies['n_cond_imgs'] > 0).sum())}",
        f"  - cond_rendered         : {int(metadata['cond_rendered'].sum())} rows",
        f"  - assembly.glb          : {int(assemblies['assembly'].sum())}",
        f"  - mesh_input glb        : {int(assemblies['mesh_input'].sum())}",
        f"  - parts complete        : {int(assemblies['parts_complete'].sum())}",
        f"  - articulation.json     : {int(assemblies['articulation'].sum())}",
        f"  - interior-removal warnings: {int((assemblies['ir_n_warnings'] > 0).sum())} objects",
    ]
    if assemblies["ir_removed_frac"].notna().any():
        frac = assemblies["ir_removed_frac"].dropna()
        lines.append(f"  - removed_frac mean/median/max: "
                     f"{frac.mean():.3f} / {frac.median():.3f} / {frac.max():.3f}")
    parts = metadata[metadata["instance"] >= 0]
    for jt, n in parts["joint_type"].value_counts(dropna=False).items():
        lines.append(f"  - joint_type {jt or '(missing)'}: {n}")
    for cat, n in assemblies["category"].value_counts().items():
        lines.append(f"  - {cat}: {n}")

    # expected vs present objects of the split file
    if split_map:
        present = set(assemblies["object"])
        missing = [(o, s) for o, s in split_map.items() if o not in present]
        for split_name in sorted(set(split_map.values())):
            n_exp = sum(1 for s in split_map.values() if s == split_name)
            n_mis = sum(1 for _, s in missing if s == split_name)
            lines.append(f"  - split {split_name}: {n_exp - n_mis}/{n_exp} present")
        missing_fp = os.path.join(args.root, "missing_objects.txt")
        if missing:
            with open(missing_fp, "w") as f:
                f.writelines(f"{o}\t{s}\n" for o, s in missing)
            lines.append(f"  - missing objects listed in {missing_fp}")
        elif os.path.exists(missing_fp):
            os.remove(missing_fp)

    stats = "\n".join(lines) + "\n"
    with open(os.path.join(args.root, "statistics.txt"), "w") as f:
        f.write(stats)
    print(stats)


if __name__ == "__main__":
    main()
