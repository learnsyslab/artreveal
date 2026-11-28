"""Photo, cond.npz or earlier output -> part masks -> articulated asset -> URDF; unchanged stages are skipped."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO_MASKS = os.path.join(ROOT, 'examples', 'real', 'auto_masks.py')
SAM2_MASKS = os.path.join(ROOT, 'examples', 'real', 'sam2_masks.py')
EXPORT_URDF = os.path.join(ROOT, 'scripts', 'export_urdf.py')
PHOTO_EXT = ('.jpg', '.jpeg', '.png', '.webp')
STAGES = ['masks', 'generate', 'urdf', 'view']
DEFAULT_MODEL = 'yunjinli/artreveal-rest-state-model'


def sha(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, str) and os.path.isfile(p):
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def model_id(model: str) -> str:
    """A local model folder is identified by its config.json (or pipeline.json), a Hugging Face repository by its name."""
    for name in ('config.json', 'pipeline.json'):
        if os.path.isfile(os.path.join(model, name)):
            return sha(os.path.join(model, name))
    return model


class State:
    """<out>/stages.json: per stage the fingerprint of its inputs and its outputs."""

    def __init__(self, out: str):
        self.path = os.path.join(out, 'stages.json')
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else {}

    def done(self, stage: str, fp: str, outputs) -> bool:
        s = self.d.get(stage)
        return bool(s) and s['fingerprint'] == fp and all(os.path.exists(o) for o in outputs)

    def record(self, stage: str, fp: str, outputs, **info):
        self.d[stage] = dict(fingerprint=fp, outputs=list(outputs), finished=time.strftime('%Y-%m-%d %H:%M:%S'), **info)
        json.dump(self.d, open(self.path, 'w'), indent=2)

    def drop_after(self, stage: str):
        """A stage that ran again invalidates the later ones."""
        for s in STAGES[STAGES.index(stage) + 1:]:
            self.d.pop(s, None)


def resolve_input(src: str, out: str):
    """-> (photo or None, cond.npz or None) from a photo, a cond.npz, or a folder holding one of them (an earlier output:
    its masks/cond.npz and the photo recorded in stages.json)."""
    if os.path.isfile(src):
        if src.lower().endswith(PHOTO_EXT):
            return os.path.abspath(src), None
        if src.endswith('.npz'):
            return None, os.path.abspath(src)
        raise SystemExit(f'{src}: expected a photo ({", ".join(PHOTO_EXT)}) or a cond.npz')
    if os.path.isdir(src):
        st = State(src).d
        photo = (st.get('masks') or {}).get('photo')
        if photo and os.path.exists(photo):
            return photo, None
        for c in (os.path.join(src, 'masks', 'cond.npz'), os.path.join(src, 'cond.npz')):
            if os.path.exists(c):
                return None, os.path.abspath(c)
        photos = sorted(f for f in os.listdir(src) if f.lower().endswith(PHOTO_EXT))
        if len(photos) == 1:
            return os.path.join(os.path.abspath(src), photos[0]), None
        raise SystemExit(f'{src}: no cond.npz, and {len(photos)} photos (expected one)')
    raise SystemExit(f'{src} does not exist')


def stage_masks(a, st: State, photo: str) -> str:
    cond = os.path.join(a.out, 'masks', 'cond.npz')
    d = os.path.join(a.out, 'masks')
    if a.part:                                                          # your SAM2 prompts
        fp = sha(photo, 'sam2', a.part, a.object)
        if 'masks' not in a.redo and st.done('masks', fp, [cond]):
            print(f'masks: up to date ({cond})')
            return cond
        cmd = [sys.executable, SAM2_MASKS, '--image', photo, '--out', d]
        cmd += [f'--part={p}' for p in a.part] + ([f'--object={a.object}'] if a.object else [])
        print('masks:', ' '.join(cmd))
        subprocess.run(cmd, check=True)
        st.record('masks', fp, [cond], photo=photo, part=a.part, object=a.object)
        st.drop_after('masks')
        print(f'masks: wrote {cond}; check {os.path.join(d, "prompts.png")} and {os.path.join(d, "overview.png")}')
        return cond
    fp = sha(photo, a.vlm, a.vlm_model)
    if 'masks' not in a.redo and st.done('masks', fp, [cond]):
        print(f'masks: up to date ({cond})')
        return cond
    if not os.path.exists(AUTO_MASKS):
        raise SystemExit('a photo needs part masks, and the automatic masks are not part of this installation: '
                         'give SAM2 prompts with --part, or a cond.npz with your own masks (see README.md)')
    cmd = [sys.executable, AUTO_MASKS, '--image', photo, '--out', d, '--vlm', a.vlm]
    cmd += ['--model', a.vlm_model] if a.vlm_model else []
    cmd += ['--redo', 'describe,sam3,pick'] if 'masks' in a.redo else []
    print('masks:', ' '.join(cmd))
    subprocess.run(cmd, check=True)                                     # own process: SAM3 / RMBG free the GPU after
    shutil.copy(os.path.join(d, 'masks_auto', 'pair_rest', 'cond.npz'), cond)
    shutil.copy(os.path.join(d, 'masks_auto', 'overview.png'), os.path.join(d, 'overview.png'))
    st.record('masks', fp, [cond], photo=photo, vlm=a.vlm)
    st.drop_after('masks')
    print(f'masks: wrote {cond}; check {os.path.join(d, "overview.png")}')
    return cond


def stage_generate(a, st: State, cond: str):
    art = os.path.join(a.out, 'A', 'articulation.json')
    opts = dict(seed=a.seed, steps=a.steps, ss_cfg=a.ss_cfg, slat_cfg=a.slat_cfg)
    fp = sha(cond, model_id(a.model), opts)
    if 'generate' not in a.redo and st.done('generate', fp, [art]):
        print(f'generate: up to date ({os.path.dirname(art)})')
        return
    import numpy as np
    import torch
    from artreveal.pipelines import ArtRevealPipeline
    from artreveal.pipelines.assets import generate_asset, write_asset
    from artreveal.pipelines.inputs import load_cond_npz, build_cond_and_masks
    from artreveal.utils.postprocessing_utils import require_cumesh
    torch.set_grad_enabled(False)
    cumesh = a.cumesh
    if cumesh is None:                                                  # auto: when CuMesh is installed
        try:
            require_cumesh(); cumesh = True
        except (SystemExit, Exception):
            cumesh = False
    elif cumesh:
        require_cumesh()
    rgb, ms, om = load_cond_npz(cond)
    img, masks = build_cond_and_masks(rgb, ms, foreground=om if om is not None else np.any(ms, 0))
    pipe = ArtRevealPipeline.from_pretrained(a.model)
    pipe.warmup()
    A = generate_asset(pipe, img, masks, seed=a.seed, steps=a.steps, ss_cfg=a.ss_cfg, slat_cfg=a.slat_cfg)
    print('generate: joints', {k: (j or {}).get('joint_type') for k, j in A['joints'].items()})
    write_asset(pipe, dict(A, slots=sorted(A['slots'])), a.out, simplify=a.simplify, texture_size=a.texture_size,
                bake_steps=a.bake_steps, cumesh=cumesh)
    st.record('generate', fp, [art], cond=cond, model=a.model, cumesh=cumesh, **opts)
    st.drop_after('generate')
    print(f'generate: wrote {os.path.dirname(art)}')


def stage_urdf(a, st: State):
    d = os.path.join(a.out, 'urdf_A')
    fp = sha(os.path.join(a.out, 'A', 'articulation.json'), a.urdf_units)
    if 'urdf' not in a.redo and st.done('urdf', fp, [d]):
        print(f'urdf: up to date ({d})')
        return
    subprocess.run([sys.executable, EXPORT_URDF, a.out, '--units', a.urdf_units, '--out', d], check=True)
    st.record('urdf', fp, [d])


def stage_view(a, st: State) -> str:
    from artreveal.view import write_html
    page = os.path.join(a.out, 'view.html')
    fp = sha(os.path.join(a.out, 'A', 'articulation.json'), *sorted(os.listdir(os.path.join(a.out, 'A'))))
    if 'view' not in a.redo and st.done('view', fp, [page]):
        return page
    write_html(os.path.join(a.out, 'A'), page, title=f'ArtReveal: {os.path.basename(os.path.normpath(a.out))}')
    st.record('view', fp, [page])
    return page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='a photo, a cond.npz, or a folder (an earlier --out)')
    ap.add_argument('--model', default=DEFAULT_MODEL,
                    help=f'Hugging Face repository or local folder with config.json (default: {DEFAULT_MODEL})')
    ap.add_argument('--out', default=None, help='output folder (default: the input folder)')
    ap.add_argument('--redo', default='', help=f'comma list of stages to run again: {", ".join(STAGES)}, or all (a stage reruns by itself when '
                         'its inputs changed; outputs: masks/, A/, urdf_A/, view.html)')
    ap.add_argument('--check-masks', action='store_true', help='stop after the masks (look at masks/overview.png)')
    ap.add_argument('--view', action='store_true',
                    help='open <out>/view.html in the browser at the end: the asset with its parts to drag open')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--ss_cfg', type=float, default=7.0)
    ap.add_argument('--slat_cfg', type=float, default=3.0)
    ap.add_argument('--part', action='append', default=[],
                    help='SAM2 prompt of one movable part, in photo pixels (repeatable): x,y  or  x,y;-x,y (- = not on '
                         'the part)  or  x0,y0,x1,y1 (box); append :1-3 to keep another of SAM2\'s three proposals. '
                         'Without --part the masks are automatic (VLM + SAM3)')
    ap.add_argument('--object', default=None, help='SAM2 prompt of the whole object (default: background removal)')
    ap.add_argument('--vlm', default='claude-cli', choices=['claude-cli', 'anthropic', 'codex'], help='VLM of the masks')
    ap.add_argument('--vlm_model', default=None, help='model of the VLM (default: the backend\'s)')
    ap.add_argument('--simplify', type=float, default=0.95)
    ap.add_argument('--texture_size', type=int, default=1024)
    ap.add_argument('--bake_steps', type=int, default=2500)
    ap.add_argument('--cumesh', default=None, action=argparse.BooleanOptionalAction,
                    help='GPU mesh simplification and UV unwrap with CuMesh (default: when installed)')
    ap.add_argument('--urdf_units', default='grid', choices=['grid', 'metric'])
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)                         # stage lines in order with the subprocesses'
    if a.out is None:
        if not os.path.isdir(a.input):
            ap.error('--out is needed unless the input is an output folder')
        a.out = a.input
    os.makedirs(a.out, exist_ok=True)
    a.redo = set(STAGES) if a.redo == 'all' else {s for s in a.redo.split(',') if s}
    if a.redo - set(STAGES):
        ap.error(f'--redo: unknown stages {sorted(a.redo - set(STAGES))}')
    st = State(a.out)
    photo, cond = resolve_input(a.input, a.out)
    prev = st.d.get('masks') or {}
    if photo and not a.part and prev.get('part') and prev.get('photo') == photo:     # an earlier run's SAM2 prompts
        a.part, a.object = prev['part'], a.object or prev.get('object')
    if photo:
        cond = stage_masks(a, st, photo)
        if a.check_masks:
            print('stopped after the masks (--check-masks); run again without it to continue')
            return
    stage_generate(a, st, cond)
    stage_urdf(a, st)
    page = stage_view(a, st)
    print(f'done: {a.out}/A (assets), {a.out}/urdf_A (URDF), {page} (viewer)')
    if a.view:
        import webbrowser
        if not webbrowser.open('file://' + os.path.abspath(page)):
            print(f'no browser here: copy {page} to a machine with one and open it there')


if __name__ == '__main__':
    main()
