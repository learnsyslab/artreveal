# Data Preparation

These scripts turn a folder of articulated objects into a training root. Stages 1 to 7 build what the rest-state models
train on: renders, voxels, SS and SLat latents, metadata and the list of parts hidden at rest.
We build two roots, PartNet-Mobility (the SINGAPO release and split) and RevealTrain.

Requirements: the ArtReveal environment, a CUDA GPU, Blender 4.x for all RGB images (`BLENDER=/path/to/blender`), and
the TRELLIS encoders and DINOv2, fetched on first use.

## Source format

One folder per object, `<SRC>/<object path>/` (e.g. `StorageFurniture/46044` or `augmented_data/Table/v1/34178-1`), in
the PartNet-Mobility layout of SINGAPO:

```
object.json      {"diffuse_tree": [{"id", "parent", "name", "joint": {"type", "range", "axis": {"origin", "direction"}},
                                    "objs": ["objs/<part>.obj", ...]}, ...]}
objs/*.obj       textured meshes with their MTL files, Y-up, +z front
textures/        the images the MTL files reference
```

`joint.type` is `fixed`, `revolute`, `prismatic` or `continuous`; revolute ranges are in degrees, prismatic ranges in
object units. A part on a `fixed` joint becomes part of its parent. The `name` is the label when it is one of `base`,
`door`, `drawer`, `shelf`, `tray`, `knob`; otherwise the label follows the joint type.

## Build

The stages run in order; the commands for PartNet-Mobility are in the main README (Training data). `render_object.py`
takes one object (`--obj`) or every object of a split file (`--split_file`, split into cluster jobs with `--rank` and
`--world_size`); the other stages run once per root. RevealTrain uses the same
stages, with its family-level split (variants of one family share a split) converted to a flat split file by
`convert_splits.py`; its objects are made by our dataset-construction agent and will be released later.

| # | Stage | Script | Writes |
|:-:|:--|:--|:--|
| 1 | render | `render_object.py` | `renders/`, `renders_cond/`, `raw/` |
| 2 | voxelize | `voxelize.py` | `voxels/` |
| 3 | metadata and split | `build_metadata.py` | `metadata.csv` |
| 4 | SS latents | `encode_ss_latent.py` | `ss_latents/` |
| 5 | SLat latents | `encode_slat_latent.py` | `latents/` |
| 6 | metadata (latent columns) | `build_metadata.py` | `metadata.csv` |
| 7 | hidden parts | `hidden_parts.py` | `enclosed_parts_300px.json` |

Objects are normalized to `[-0.5, 0.5]^3`, and everything in the voxel and latent domain is in the Z-up grid of TRELLIS.
`<key>` is the object path with `/` replaced by `__`, e.g. `StorageFurniture__45776`. Each script's `-h` describes its
options and outputs.

RGB images depend on the Blender version and Cycles noise; everything else is deterministic for a given source and seed.
