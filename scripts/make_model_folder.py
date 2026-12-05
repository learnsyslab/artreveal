r"""Make a model folder for inference.py from the two training runs of a phase (SS and SLat).

    python scripts/make_model_folder.py --ss_run outputs/phase1_ss --slat_run outputs/phase1_slat \
        --out models/artreveal [--ss_step 20000] [--slat_step 20000] [--link]
"""
import argparse
import glob
import json
import os
import re
import shutil

SLAT_DEC_MESH = 'microsoft/TRELLIS-image-large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16'
SLAT_DEC_GS = 'microsoft/TRELLIS-image-large/ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16'


def ema_ckpt(run: str, name: str, step):
    """<run>/ckpts/<name>_ema<rate>_step<step>.pt, the latest step if step is None."""
    files = glob.glob(os.path.join(run, 'ckpts', f'{name}_ema*_step*.pt'))
    if not files:
        raise SystemExit(f'no {name} EMA checkpoint in {run}/ckpts')
    by_step = {int(re.search(r'_step(\d+)\.pt$', f).group(1)): f for f in files}
    s = max(by_step) if step is None else int(step)
    if s not in by_step:
        raise SystemExit(f'{run}: no {name} EMA checkpoint at step {s} (have {sorted(by_step)})')
    return by_step[s]


def main():
    """The model classes and their arguments come from the runs' config.json, the TRELLIS decoders from the SS config's
    `pretrained_ss_dec`, the SLat normalization and label vocabulary from the SLat config. LoRA adapters in the SLat
    checkpoint are merged when the folder is loaded."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--ss_run', required=True, help='SS training run (config.json, ckpts/)')
    ap.add_argument('--slat_run', required=True,
                    help='SLat training run (config.json, ckpts/ with the articulation head)')
    ap.add_argument('--out', required=True,
                    help='model folder; writes config.json and the EMA weights it names (ss_flow.pt, slat_flow.pt, '
                         'articulation_head.pt)')
    ap.add_argument('--ss_step', type=int, default=None, help='SS checkpoint step (default: the latest)')
    ap.add_argument('--slat_step', type=int, default=None, help='SLat checkpoint step (default: the latest)')
    ap.add_argument('--link', action='store_true', help='symlink the weights instead of copying them')
    a = ap.parse_args()
    ss_cfg = json.load(open(os.path.join(a.ss_run, 'config.json')))
    sl_cfg = json.load(open(os.path.join(a.slat_run, 'config.json')))
    os.makedirs(a.out, exist_ok=True)
    files = {'ss_flow.pt': ema_ckpt(a.ss_run, 'denoiser', a.ss_step),
             'slat_flow.pt': ema_ckpt(a.slat_run, 'denoiser', a.slat_step),
             'articulation_head.pt': ema_ckpt(a.slat_run, 'articulation_head', a.slat_step)}
    for dst, src in files.items():
        d = os.path.join(a.out, dst)
        if os.path.lexists(d):
            os.remove(d)
        (os.symlink if a.link else shutil.copy)(os.path.abspath(src), d)
    spec = lambda cfg, key, w: dict(name=cfg['models'][key]['name'], args=cfg['models'][key]['args'], weights=w)
    ss_dec = ss_cfg['dataset']['args']['pretrained_ss_dec']
    args = dict(ss_flow_model=spec(ss_cfg, 'denoiser', 'ss_flow.pt'),
                slat_flow_model=spec(sl_cfg, 'denoiser', 'slat_flow.pt'),
                articulation_head=spec(sl_cfg, 'articulation_head', 'articulation_head.pt'),
                decoders=dict(ss_dec=ss_dec, ss_enc=ss_dec.replace('ss_dec', 'ss_enc'),
                              slat_dec_mesh=SLAT_DEC_MESH, slat_dec_gs=SLAT_DEC_GS),
                slat_normalization=sl_cfg['dataset']['args']['normalization'],
                label_vocab=sl_cfg['dataset']['args'].get('label_vocab', 'v2'),
                image_cond_model='dinov2_vitl14_reg')
    json.dump(dict(name='ArtRevealPipeline', args=args), open(os.path.join(a.out, 'config.json'), 'w'), indent=2)
    print('wrote', a.out, {k: os.path.relpath(v) for k, v in files.items()})


if __name__ == '__main__':
    main()
