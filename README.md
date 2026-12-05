# ArtReveal: Articulated Object Generation with Progressive Updates to Newly Revealed Structure

[![Project Page](https://img.shields.io/badge/Project-Page-2b6cb0)](https://learnsyslab.github.io/artreveal/) [![arXiv](https://img.shields.io/badge/arXiv-2611.36394-b31b1b)](https://arxiv.org/abs/2611.36394) [![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-rest--state-ffcc4d)](https://huggingface.co/yunjinli/artreveal-rest-state-model) [![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Space-ffcc4d)](https://huggingface.co/spaces/yunjinli/artreveal)

ArtReveal generates an articulated 3D asset (part meshes with textures, joints with types, axes and ranges) from one
photo with part masks, and updates it when a later photo reveals new structure. The code builds on TRELLIS.

## News

- **2026-12-05** Released rest-state training code.
- **2026-12-01** Released the PartNet-Mobility-only rest-state model [`artreveal-rest-state-model-pm-only`](https://huggingface.co/yunjinli/artreveal-rest-state-model-pm-only) (ArtReveal-PM in the paper).
- **2026-11-28** Initial code release: rest-state generation and part masks, with the rest-state model [`artreveal-rest-state-model`](https://huggingface.co/yunjinli/artreveal-rest-state-model) and the [demo](https://huggingface.co/spaces/yunjinli/artreveal) on Hugging Face.
- **2026-11-26** Paper on [arXiv](https://arxiv.org/abs/2611.36394).

## TODOs

- [x] Rest-state generation: inference code and the rest-state models (PartNet-Mobility and RevealTrain, and PartNet-Mobility only)
- [x] Part masks (automatic with VLM + SAM3)
- [x] Training code: rest-state generation
- [x] Data processing toolkit: rest-state generation
- [ ] Progressive updates from close-up observations: inference code
- [ ] Final ArtReveal checkpoint
- [ ] Training code and data processing toolkit: progressive updates
- [ ] RevealTrain and RevealBench datasets
- [ ] Agentic pipeline for building articulated datasets

## Installation

- OS: Linux x86-64
- GPU: NVIDIA GPU with 24 GB or more
- CUDA 12.8 toolkit (`CUDA_HOME` in `pixi.toml` points at `/usr/local/cuda-12.8`, change it to your CUDA path)

Install with [pixi](https://pixi.sh):

```bash
git clone https://github.com/learnsyslab/artreveal.git
cd artreveal

pixi install -a        # all environments of pixi.toml
pixi run setup         # once: compiles flash-attn, nvdiffrast, utils3d, diffoctreerast and the Gaussian rasterizer
```

## Generation from one photo

```bash
pixi run artreveal photo.jpg --out out/     # part masks -> articulated asset -> URDF
pixi run artreveal cond.npz  --out out/     # with your own part masks
pixi run artreveal out/                     # continue, or redo what changed (--redo masks|generate|urdf|all)
```

- Check `out/masks/overview.png` once the part masks are made. Wrong masks are the most common failure on real
  photos, and `--check-masks` stops right after them.
- The input `cond.npz` holds the photo `rgb` (H, W, 3) uint8, the part masks `masks` (P, H, W) bool (part 0 the body),
  `object_mask` (H, W) bool and `has_objmask` (`artreveal/pipelines/inputs.py`). The part-mask tools below write it.
- The lower-level command for scripts is `pixi run inference generate --model <model> --image cond.npz --out out/`.

### In Python

```python
from artreveal.pipelines import ArtRevealPipeline
from artreveal.pipelines.assets import generate_asset, write_asset
from artreveal.pipelines.inputs import load_cond_npz, build_cond_and_masks

pipe = ArtRevealPipeline.from_pretrained('yunjinli/artreveal-rest-state-model')

rgb, part_masks, object_mask = load_cond_npz('cond.npz')    # photo (H, W, 3), masks (P, H, W) with part 0 the body
image, masks = build_cond_and_masks(rgb, part_masks, foreground=object_mask)
asset = generate_asset(pipe, image, masks, seed=1)
for part, joint in asset['joints'].items():
    print(part, (joint or {}).get('joint_type'))             # fixed, revolute or prismatic

write_asset(pipe, asset, 'out/')                              # out/A/part<id>.glb, out/A/articulation.json
```

Run it from the repository root with `pixi run python script.py`.

Outputs:

```
out/A/part<id>.glb          one textured mesh per part (grid frame, glTF y-up)
out/A/articulation.json     every part's joint: type, axis origin and direction (grid frame, z up), range
out/A/occupancy.npz         every part's 64^3 occupancy
out/result.json             the stage list scripts/export_urdf.py reads
out/urdf_A/                 the URDF with its meshes (OBJ with textures)
out/view.html               the asset in the browser: drag a part to open it on its joint
```

`view.html` is one file with the meshes embedded, so it can be opened anywhere and shared. `--view` opens it when the
run finishes, and `pixi run artreveal out/ --view` reopens an earlier result.

### Faster export (optional)

With [CuMesh](https://github.com/JeffreyXiang/CuMesh) installed, the mesh simplification and the UV unwrap of the GLB
export run on the GPU (about 5x faster). `pixi run artreveal` uses it when it is installed, `inference.py` with
`--cumesh`.

```bash
git clone --recursive https://github.com/JeffreyXiang/CuMesh.git && cd CuMesh
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 \
    <artreveal>/.pixi/envs/default/bin/pip install . --no-build-isolation --no-deps   # adapt CUDA_HOME and TORCH_CUDA_ARCH_LIST (12.0 = RTX 50xx, 8.9 = RTX 40xx) to your GPU
```

## Released models

| Model | Trained on |
|---|---|
| [`yunjinli/artreveal-rest-state-model`](https://huggingface.co/yunjinli/artreveal-rest-state-model) (default) | PartNet-Mobility and RevealTrain (rest-state generation only) |
| [`yunjinli/artreveal-rest-state-model-pm-only`](https://huggingface.co/yunjinli/artreveal-rest-state-model-pm-only) | PartNet-Mobility only, SINGAPO split (ArtReveal-PM in the paper, for comparisons with methods trained on the same data) |

Pick one with `--model`, e.g. `pixi run artreveal photo.jpg --model yunjinli/artreveal-rest-state-model-pm-only`.

### Rest-state results

Single-image rest-state generation on the SINGAPO test splits of PartNet-Mobility (PM, 77 objects) and ACD (135 objects, never seen in training), each rendered from two random views. Part-level dgIoU and dCD (x100, lower is better) in the rest state (RS) and averaged over articulated states (AS), from the rest-state table of the [paper](https://arxiv.org/abs/2611.36394), best in bold. The default model is not in this table.

| Method | PM dgIoU RS | PM dgIoU AS | PM dCD RS | PM dCD AS | ACD dgIoU RS | ACD dgIoU AS | ACD dCD RS | ACD dCD AS |
|---|---|---|---|---|---|---|---|---|
| [SINGAPO](https://arxiv.org/abs/2410.16499) | 17.12 | 19.41 | 0.49 | 2.20 | 62.67 | 63.60 | 4.78 | 6.78 |
| [Articulate-Anything](https://arxiv.org/abs/2410.13882) | 28.93 | 31.22 | 2.99 | 6.68 | 76.19 | 77.19 | 7.06 | 10.46 |
| [PWM-ArtGen](https://arxiv.org/abs/2607.02045) | 48.58 | 49.58 | 1.88 | 4.86 | 67.29 | 68.43 | 6.20 | 7.23 |
| [URDF-Anything+](https://arxiv.org/abs/2603.14010) | 61.38 | 62.05 | 5.63 | 11.72 | 75.05 | 75.60 | 7.75 | 11.52 |
| [PhysX-Anything](https://arxiv.org/abs/2511.13648) | 45.53 | 46.56 | 8.98 | 14.64 | 67.90 | 68.50 | 15.63 | 24.69 |
| [TRELLIS+Particulate](https://arxiv.org/abs/2512.11798) | 51.94 | 52.93 | 7.40 | 11.33 | 75.69 | 76.29 | 8.98 | 13.58 |
| [SPARK](https://arxiv.org/abs/2512.01629) | 34.43 | 35.56 | 1.96 | 11.45 | 69.31 | 70.18 | 5.27 | 11.00 |
| [PAct](https://arxiv.org/abs/2602.14965) | 18.65 | 20.53 | 0.82 | 2.82 | 44.19 | 45.91 | 2.91 | 4.51 |
| **ArtReveal-PM** ([`artreveal-rest-state-model-pm-only`](https://huggingface.co/yunjinli/artreveal-rest-state-model-pm-only)) | 15.01 | **16.70** | 0.39 | 1.96 | **32.84** | **35.14** | 1.19 | 2.09 |
| [ArtReveal](https://arxiv.org/abs/2611.36394) (full model, to be released) | **14.97** | 16.92 | **0.38** | **1.79** | 33.82 | 35.57 | **1.14** | **1.80** |

## Part masks

### Automatic (VLM + SAM3)

```bash
python examples/real/auto_masks.py --image photo.jpg --out <photo dir> [--vlm claude-cli|anthropic|codex] [--model M]
# writes <photo dir>/masks_auto/pair_rest/cond.npz (the input of `inference generate`) and masks_auto/overview.png
```

A vision-language model names the object, its parts and the clutter, SAM3 segments these phrases, three answers of the
model label every instance by majority vote, and RMBG-2.0 cuts out the object. Part ids: 0 the body, 1..K the parts
from left to right. Every stage is cached in `<photo dir>/masks_auto/` (`--redo describe,sam3,pick` recomputes it).

| `--vlm` | needs | default model |
|---|---|---|
| `claude-cli` (default) | the Claude Code CLI, logged in once (`claude`) | `opus` |
| `anthropic` | the Anthropic Python SDK (`pip install anthropic`) and `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| `codex` | the Codex CLI, logged in once (`codex login`) | the CLI's default |

SAM3 ([`facebook/sam3`](https://huggingface.co/facebook/sam3)) and RMBG-2.0 ([`briaai/RMBG-2.0`](https://huggingface.co/briaai/RMBG-2.0)) are gated on Hugging Face: request access once and log in
with `hf auth login`.

## Training data

The rest-state models train on PartNet-Mobility as preprocessed by [SINGAPO](https://github.com/3dlg-hcvc/singapo), with
its split (`dataset_toolkits/singapo_pm_split.json` is SINGAPO's `data/data_split.json`). Download its PartNet-Mobility
data and augmented training data into one folder:

```bash
SRC=data/singapo_pm
mkdir -p $SRC
wget https://aspis.cmpt.sfu.ca/projects/singapo/data/pm.zip                 # ~13 GB
wget https://aspis.cmpt.sfu.ca/projects/singapo/data/augmented_train.zip    # ~76 GB
unzip -q pm.zip -d $SRC                 # the category folders
unzip -q augmented_train.zip -d $SRC    # augmented_data/ and augmented_data_complex/
```

Then build the training root step by step with Blender 4.x:

```bash
export BLENDER=/path/to/blender
SRC=data/singapo_pm; ROOT=data/partnet_mobility; SPLIT=dataset_toolkits/singapo_pm_split.json

# 1. render every object of the split (a cluster can split it into jobs with --rank r --world_size n)
pixi run python dataset_toolkits/render_object.py --split_file $SPLIT --data_root $SRC --root $ROOT

# 2. voxels, metadata with the split, SS and SLat latents, metadata with the latent columns, parts hidden at rest
pixi run python dataset_toolkits/voxelize.py --root $ROOT
pixi run python dataset_toolkits/build_metadata.py --root $ROOT --split_file $SPLIT
pixi run python dataset_toolkits/encode_ss_latent.py --output_dir $ROOT
pixi run python dataset_toolkits/encode_slat_latent.py --output_dir $ROOT
pixi run python dataset_toolkits/build_metadata.py --root $ROOT --split_file $SPLIT
pixi run python dataset_toolkits/hidden_parts.py --root $ROOT
```

The rendering skips objects that are already rendered, so it can be rerun after an interruption; it ends with the list
of objects that failed. The stages, the source format and the options of each script are in
[`dataset_toolkits/README.md`](dataset_toolkits/README.md).

## Training

Rest-state generation trains in two stages, SS (occupancy of every part) and SLat (part latents and the articulation
head), each from pretrained weights:

```bash
# initial weights: TRELLIS's SS flow model with a part-mask embedding, OmniPart's SLat flow model
pixi run python dataset_toolkits/make_ss_flow_init.py --verify
pixi run python dataset_toolkits/make_slat_flow_init.py --verify

pixi run train --config configs/artreveal/phase1_ss.json --data_dir data/partnet_mobility --output_dir outputs/phase1_ss ## --num_gpus 4 when on cluster
pixi run train --config configs/artreveal/phase1_slat.json --data_dir data/partnet_mobility --output_dir outputs/phase1_slat ## --num_gpus 4 when on cluster
```

Then collect the EMA weights of both runs into a model folder and generate with it:

```bash
pixi run python scripts/make_model_folder.py --ss_run outputs/phase1_ss --slat_run outputs/phase1_slat --out models/pm
pixi run artreveal photo.jpg --model models/pm --out out/
```

With the configs ([SS 40k steps](./configs/artreveal/phase1_ss.json), [SLat 80k steps](./configs/artreveal/phase1_slat.json)) this gives the model [`artreveal-rest-state-model-pm-only`](https://huggingface.co/yunjinli/artreveal-rest-state-model-pm-only).

## Citation

```bibtex
@article{li2026artreveal,
  title={{ArtReveal}: Articulated Object Generation with Progressive Updates to Newly Revealed Structure},
  author={Li, Jim Yun-Jin and Bogenberger, Benjamin and Schl{\"u}ter, Niklas and Schoellig, Angela P},
  journal={arXiv preprint arXiv:2611.36394},
  year={2026}
}
```

## License

The code is MIT (`LICENSE`). Third-party code and models keep their own licenses (`THIRD_PARTY_LICENSES.md`). The
released models are under MIT (see their model cards: [default](https://huggingface.co/yunjinli/artreveal-rest-state-model),
[PartNet-Mobility only](https://huggingface.co/yunjinli/artreveal-rest-state-model-pm-only)).
