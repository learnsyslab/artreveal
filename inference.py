"""Generate an articulated asset from a cond.npz (photo + part masks); installed modules add commands."""
import argparse
import importlib
import importlib.util
import os

import numpy as np
import torch

from artreveal import pipelines
from artreveal.pipelines.assets import generate_asset, write_asset
from artreveal.pipelines.inputs import load_cond_npz, build_cond_and_masks
from artreveal.utils.postprocessing_utils import require_cumesh

torch.set_grad_enabled(False)

COMMAND_MODULES = ['artreveal.pipelines.session_cli']      # add_commands(sub, common), when the module is installed


def cmd_generate(a, pipe):
    rgb, ms, om = load_cond_npz(a.image)
    img, masks = build_cond_and_masks(rgb, ms, foreground=om if om is not None else np.any(ms, 0))
    A = generate_asset(pipe, img, masks, seed=a.seed, steps=a.steps, ss_steps=a.ss_steps, slat_steps=a.slat_steps,
                       ss_cfg=a.ss_cfg, slat_cfg=a.slat_cfg)
    print('joints:', {k: (j or {}).get('joint_type') for k, j in A['joints'].items()})
    write_asset(pipe, dict(A, slots=sorted(A['slots'])), a.out, simplify=a.simplify, texture_size=a.texture_size,
                bake_steps=a.bake_steps, cumesh=a.cumesh)
    print('wrote', os.path.join(a.out, 'A'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--model', required=True, help='Hugging Face repo or local folder with config.json')
    common.add_argument('--out', required=True)
    common.add_argument('--seed', type=int, default=0)
    common.add_argument('--steps', type=int, default=25, help='sampling steps of both stages')
    common.add_argument('--ss_steps', type=int, default=None, help='sampling steps of the sparse-structure stage (default: --steps)')
    common.add_argument('--slat_steps', type=int, default=None, help='sampling steps of the SLat stage (default: --steps)')
    common.add_argument('--ss_cfg', type=float, default=7.0)
    common.add_argument('--slat_cfg', type=float, default=3.0)
    common.add_argument('--simplify', type=float, default=0.95, help='GLB export: fraction of mesh faces removed before the bake')
    common.add_argument('--texture_size', type=int, default=1024)
    common.add_argument('--bake_steps', type=int, default=2500,
                        help='GLB export: texture-bake optimization steps (500 is ~3x faster, textures barely change)')
    common.add_argument('--cumesh', action='store_true',
                        help='GLB export: mesh simplification and UV unwrap on the GPU with CuMesh (~4x faster export)')
    g = sub.add_parser('generate', parents=[common], help='the asset A from one photo (cond.npz)',
                       description='Generate the articulated asset A from one photo with part masks (cond.npz, see '
                                   'artreveal/pipelines/inputs.py). Writes <out>/A/ (part<slot>.glb, articulation.json, '
                                   'occupancy.npz) and <out>/result.json; scripts/export_urdf.py turns it into a URDF.')
    g.add_argument('--image', required=True, help='rest photo cond.npz')
    g.set_defaults(func=cmd_generate, pipeline='ArtRevealPipeline')
    for name in COMMAND_MODULES:
        if importlib.util.find_spec(name) is not None:
            importlib.import_module(name).add_commands(sub, common)
    a = ap.parse_args()
    if a.cumesh:
        require_cumesh()                                                 # before loading the model
    os.makedirs(a.out, exist_ok=True)
    pipe = getattr(pipelines, a.pipeline).from_pretrained(a.model)
    print(f'decoder warm-up {pipe.warmup():.1f} s')                     # the first real decode would take ~10 s longer
    a.func(a, pipe)


if __name__ == '__main__':
    main()
