# ArtReveal: Articulated Object Generation with Progressive Updates to Newly Revealed Structure

[![Project Page](https://img.shields.io/badge/Project-Page-2b6cb0)](https://learnsyslab.github.io/artreveal/) [![arXiv](https://img.shields.io/badge/arXiv-2611.36394-b31b1b)](https://arxiv.org/abs/2611.36394) [![Code](https://img.shields.io/badge/GitHub-Code-181717?logo=github)](https://github.com/learnsyslab/artreveal) [![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-rest--state-ffcc4d)](https://huggingface.co/yunjinli/artreveal-rest-state-model) [![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Space-ffcc4d)](https://huggingface.co/spaces/yunjinli/artreveal)

ArtReveal generates an articulated 3D asset (part meshes with textures, joints with types, axes and ranges) from one
photo with part masks, and updates it when a later photo reveals new structure. The code builds on TRELLIS.

## Installation

- OS: Linux x86-64
- GPU: NVIDIA GPU with 24 GB or more
- CUDA 12.8 toolkit (`CUDA_HOME` in `pixi.toml` points at `/usr/local/cuda-12.8`, change it to your CUDA path)

Install with [pixi](https://pixi.sh):

```bash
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
`--cumesh`. Separately, `--bake_steps 500` shortens the texture bake (default 2500). CuMesh is built against the
environment's PyTorch, for your GPU (`TORCH_CUDA_ARCH_LIST`, e.g. `12.0` for an RTX 50xx, `8.9` for an RTX 40xx):

```bash
git clone --recursive https://github.com/JeffreyXiang/CuMesh.git && cd CuMesh
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 \
    <artreveal>/.pixi/envs/default/bin/pip install . --no-build-isolation --no-deps
```

## Released models

| Model | Trained on |
|---|---|
| [`yunjinli/artreveal-rest-state-model`](https://huggingface.co/yunjinli/artreveal-rest-state-model) (default) | PartNet-Mobility and RevealTrain (rest-state generation only) |
| [`yunjinli/artreveal-rest-state-model-pm-only`](https://huggingface.co/yunjinli/artreveal-rest-state-model-pm-only) | PartNet-Mobility only, SINGAPO split (ArtReveal-PM in the paper, for comparisons with methods trained on the same data) |

Pick one with `--model`, e.g. `pixi run artreveal photo.jpg --model yunjinli/artreveal-rest-state-model-pm-only`.

## Part masks

### From your SAM2 prompts (no account needed)

```bash
pixi run artreveal photo.jpg --out out/ --part 625,90,822,690 --part 690,740 --part 880,735
python examples/real/sam2_masks.py --image photo.jpg --out <dir> --part ...   # the masks alone
```

One `--part` per movable part (door, drawer, flap), in photo pixels: `x,y` a point on it, `x,y;x,y;-x,y` several points
(`-` = not on the part), or `x0,y0,x1,y1` a box. SAM2 proposes three masks per prompt and keeps the one it rates best.
`masks/prompts.png` shows all three (kept one framed), append `:k` to keep the k-th instead. The object is cut out by
RMBG-2.0, or by a SAM2 prompt with `--object`. RMBG-2.0 is gated: accept its terms once at
https://huggingface.co/briaai/RMBG-2.0 and log in with `hf auth login`. Everything of the object outside the parts is
the body. Without `--part`,
`sam2_masks.py` writes `grid.png`, the photo with pixel coordinates. SAM2 (`facebook/sam2.1-hiera-large`, Apache 2.0)
loads through transformers.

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

SAM3 runs in the `sam3` environment, with weights from the gated Hugging Face repository `facebook/sam3` (request
access there). They download on first use, or set `$SAM3_CHECKPOINT`. RMBG-2.0 is BRIA's background-removal model,
released for non-commercial use (gated: accept its terms on its Hugging Face page once).

## Release plan

- [x] Rest-state generation: inference code and the rest-state model (trained on PartNet-Mobility and RevealTrain)
- [x] Part masks (SAM2 prompts, or automatic with VLM + SAM3)
- [ ] Progressive updates from close-up observations: inference code
- [ ] Final ArtReveal checkpoint
- [ ] Training code
- [ ] Data processing toolkit

## Citation

```bibtex
@misc{li2026artreveal,
  title         = {ArtReveal: Articulated Object Generation with Progressive Updates to Newly Revealed Structure},
  author        = {Jim Yun-Jin Li and Benjamin Bogenberger and Niklas Schl{\"u}ter and Angela P. Schoellig},
  year          = {2026},
  eprint        = {2611.36394},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.36394},
}
```

## License

The code is MIT (`LICENSE`). Third-party code and models keep their own licenses (`THIRD_PARTY_LICENSES.md`). The
rest-state model is released under MIT (see its [model card](https://huggingface.co/yunjinli/artreveal-rest-state-model)).
