"""Automatic part masks of a photo with SAM3 and a vision-language model (prompts in prompts/)."""
import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
NEW_TYPES = ('drawer', 'shelf', 'tray', 'door')               # types of revealed parts
S518 = 518                                                    # side of the square model input
PRIO = ['NEW', 'R', 'PART', 'OBJECT', 'FIXED', 'FOREIGN', 'SKIP']   # tie-break order of the vote
VLM_TOOLS_OFF = 'Bash Edit Write Read Glob Grep WebFetch WebSearch Agent Task NotebookEdit'
VLM_SYSTEM = ('You are a vision assistant. Answer about the attached images directly, in the exact output format '
              'requested. Do not use tools.')
PALETTE = np.array([[230, 60, 60], [60, 110, 230], [50, 200, 80], [240, 190, 40], [180, 60, 200], [40, 200, 200],
                    [250, 120, 30]])


class PairRun:
    """State of one pair: photos, the output folder, the log and the results of the stages run so far."""

    def __init__(self, pair: str, out: str, model: str, redo: set, sam3_python: str, tiny_frac: float, photos: dict,
                 vlm: str = 'claude-cli'):
        self.pair = os.path.abspath(pair)
        self.out = f'{self.pair}/{out}'
        os.makedirs(self.out, exist_ok=True)
        self.model, self.redo, self.sam3_python, self.tiny_frac = model, redo, sam3_python, tiny_frac
        self.vlm = vlm                  # VLM backend (VLM_BACKENDS)
        self.photo_paths = photos
        self.photos = {t: np.array(Image.open(p).convert('RGB')) for t, p in photos.items()}
        self.log = open(f'{self.out}/log.txt', 'a')
        self.allow = {}                 # per photo: pixels the hole filling may add to the object (None = no limit)
        self.rmbg = None

    def say(self, *x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        self.log.write(s + '\n')
        self.log.flush()


# ---------------------------------------------------------------------------------------------------------------- VLM
VLM_DEFAULT_MODEL = {'claude-cli': 'opus', 'anthropic': 'claude-opus-5-5', 'codex': None}   # None: the CLI's default


def _png(img) -> bytes:
    im = Image.fromarray(img)
    im.thumbnail((1100, 1100))
    b = io.BytesIO()
    im.save(b, format='PNG')
    return b.getvalue()


def _vlm_claude_cli(run, prompt, images) -> str:
    """One print-mode turn of the Claude Code CLI (`claude`, logged in), tools disabled."""
    content = []
    for label, img in images:
        content += [{"type": "text", "text": label},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.b64encode(_png(img)).decode()}}]
    content.append({"type": "text", "text": prompt})
    cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--no-session-persistence", "--disallowedTools", VLM_TOOLS_OFF, "--append-system-prompt", VLM_SYSTEM,
           "--model", run.model]
    r = subprocess.run(cmd, input=json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n",
                       capture_output=True, text=True, timeout=900)
    ev = [json.loads(line) for line in r.stdout.splitlines() if line.strip().startswith('{')]
    res = next((e for e in ev if e.get('type') == 'result'), None)
    if r.returncode or res is None or res.get('is_error'):
        raise RuntimeError(f'claude CLI failed: {r.stderr[-1500:]} {res}')
    return res['result']


def _vlm_anthropic(run, prompt, images) -> str:
    """One Messages API call (Anthropic SDK; the key from ANTHROPIC_API_KEY or an `ant auth login` profile). A policy
    decline is rerun on a fallback model inside the same call (server-side fallback)."""
    try:
        import anthropic
    except ImportError:
        raise SystemExit('--vlm anthropic needs the Anthropic Python SDK: pip install anthropic')
    if getattr(run, '_client', None) is None:
        run._client = anthropic.Anthropic()
    content = []
    for label, img in images:
        content += [{"type": "text", "text": label},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.standard_b64encode(_png(img)).decode()}}]
    content.append({"type": "text", "text": prompt})
    r = run._client.beta.messages.create(model=run.model, max_tokens=16000, system=VLM_SYSTEM,
                                         messages=[{"role": "user", "content": content}],
                                         betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if r.stop_reason == 'refusal':
        raise RuntimeError(f'the model declined: {r.stop_details}')
    return ''.join(b.text for b in r.content if b.type == 'text')


def _vlm_codex(run, prompt, images) -> str:
    """One non-interactive turn of the Codex CLI (`codex exec`, logged in), read-only sandbox, images attached in order."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        files, legend = [], []
        for k, (label, img) in enumerate(images):
            f = os.path.join(d, f'image{k + 1}.png'); open(f, 'wb').write(_png(img)); files.append(f)
            legend.append(f'Image {k + 1}: {label}')
        out = os.path.join(d, 'answer.txt')
        cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--sandbox", "read-only", "-o", out]
        cmd += sum([["-i", f] for f in files], []) + (["-m", run.model] if run.model else [])
        text = VLM_SYSTEM + '\n\nThe attached images, in order:\n' + '\n'.join(legend) + '\n\n' + prompt
        r = subprocess.run(cmd + ["-"], input=text, capture_output=True, text=True, timeout=900)
        if r.returncode or not os.path.exists(out):
            raise RuntimeError(f'codex exec failed: {r.stderr[-1500:]}')
        return open(out).read()


VLM_BACKENDS = {'claude-cli': _vlm_claude_cli, 'anthropic': _vlm_anthropic, 'codex': _vlm_codex}


def vlm(run: PairRun, prompt: str, images, tag: str) -> str:
    """One VLM turn with images (each downscaled to at most 1100 px), through the backend of `--vlm`: the Claude Code
    CLI, the Anthropic API or the Codex CLI. The prompt and the answer are saved to <out>/<tag>.txt."""
    ans = VLM_BACKENDS[run.vlm](run, prompt, images)
    open(f'{run.out}/{tag}.txt', 'w').write(prompt + '\n\n===== ANSWER =====\n' + ans)
    return ans


def parse_labels(ans: str, ids) -> dict:
    """`<ID>: <LABEL>` lines of an answer -> {ID: LABEL}, labels upper-case without spaces (e.g. NEW:TRAY, R2)."""
    lab = {}
    for k, v in re.findall(r'^\s*`?([A-Z]\d+)`?\s*[:=-]\s*`?([A-Za-z]+(?:\s*:\s*[a-z]+|\d+)?)', ans, re.M):
        if k in ids:
            lab[k] = v.replace(' ', '').upper()
    return lab


def vlm_vote(run: PairRun, prompt: str, images, tag: str, ids, masks: dict, groupable: set, n: int = 3) -> dict:
    """n independent answers in parallel, majority vote per physical item.

    Shown part / revealed-concept instances overlapping at IoU > 0.5 (the same part found by the specific and the plain
    phrase) form one group; other instances (e.g. the whole object, which can overlap a large door) stay alone. An answer's
    label for a group is its strongest label for any member (PRIO order); the group's majority label goes to the member most
    often given that label, then the larger one, and the other members become SKIP (or keep FOREIGN / FIXED). Votes are
    saved to <out>/<tag>_votes.json.
    """
    with ThreadPoolExecutor(n) as ex:
        answers = list(ex.map(lambda i: vlm(run, prompt, images, f'{tag}_{i}'), range(n)))
    labs = [parse_labels(x, ids) for x in answers]
    rank = lambda v: next((i for i, p in enumerate(PRIO) if v.startswith(p)), 9)
    groups, seen = [], set()
    for k in sorted(ids, key=lambda k: -masks[k].sum()):
        if k in seen:
            continue
        g = [k] + ([j for j in ids if j not in seen and j != k and j in groupable and
                    (masks[k] & masks[j]).sum() / max((masks[k] | masks[j]).sum(), 1) > 0.5] if k in groupable else [])
        seen.update(g)
        groups.append(g)
    out, votes = {}, {}
    for g in groups:
        per = [min((l[j] for j in g if j in l), key=rank) for l in labs if any(j in l for j in g)]
        c = Counter(per)
        votes['+'.join(g)] = dict(c)
        if not c:
            continue
        top = max(c.values())
        lab = min([v for v, m in c.items() if m == top], key=rank)
        best = max(g, key=lambda j: (sum(l.get(j) == lab for l in labs), masks[j].sum()))
        out[best] = lab
        for j in g:
            if j != best:
                out[j] = 'SKIP' if lab not in ('FOREIGN', 'FIXED') else lab
    json.dump(votes, open(f'{run.out}/{tag}_votes.json', 'w'), indent=1)
    split = {k: v for k, v in votes.items() if len(v) > 1}
    run.say(f'  {tag}: {n} answers, {len(groups)} items, {len(split)} not unanimous', split if split else '')
    return out


# ----------------------------------------------------------------------------------------------------- 1. describe
PROMPTS = os.path.join(HERE, 'prompts')


def prompt(name: str, **fields) -> str:
    """The prompt prompts/<name>.txt with its {field} placeholders filled in."""
    text = open(os.path.join(PROMPTS, f'{name}.txt')).read().rstrip('\n')
    for k, v in fields.items():
        text = text.replace('{' + k + '}', str(v))
    return text


def describe_json(run: PairRun, prompt: str, images, tag: str) -> dict:
    """One description (cached in <tag>.json, --redo describe recomputes it)."""
    if os.path.exists(f'{run.out}/{tag}.json') and 'describe' not in run.redo:
        D = json.load(open(f'{run.out}/{tag}.json'))
    else:
        D = json.loads(re.search(r'\{.*\}', vlm(run, prompt, images, tag), re.S).group(0))
        json.dump(D, open(f'{run.out}/{tag}.json', 'w'), indent=1)
    run.say(f'{tag}:', json.dumps(D))
    return D


def describe_rest(run: PairRun) -> dict:
    """Stage 1 on the rest photo alone (cached in describe_rest.json); nothing is revealed yet."""
    return describe_json(run, prompt('describe_rest'), [('Photo (rest):', run.photos['rest'])], 'describe_rest')


def concepts(run: PairRun, D: dict):
    """SAM3 prompts from the description. D is normalized in place: 'revealed' becomes the flat list of phrases, and clutter
    that shares a word with a part, a revealed item or a mounted piece is dropped (the segmenter would find the part itself).

    Sets run.D, run.rev (revealed items with phrases and type), run.rev_type (phrase -> type), run.mounted (mounted and fixed
    pieces, joined to the object by geometry), run.full_prompts (object, mounted pieces, clutter: segmented on the photo)
    and run.crop_prompts (per photo: part phrases, '<object> <noun>' and, on the close-up, revealed phrases: segmented on
    the object crop; the plain noun recovers whole parts when the specific phrase only finds a window or a handle).
    """
    dedup = lambda L: list(dict.fromkeys(L))
    rev = [r if isinstance(r, dict) else {'phrases': [r], 'type': 'tray'} for r in D.get('revealed', [])]
    D['revealed'] = [ph for r in rev for ph in r['phrases']]
    run.rev_type = {ph: r['type'] for r in rev for ph in r['phrases']}
    words = lambda x: set(re.findall(r'[a-z]+', x.lower())) - {'the', 'a', 'of', 'with', D['object'].lower()}
    part_words = (set().union(*[words(x) for x in D['parts'] + D.get('part_nouns', []) + D['revealed']])
                  if (D['parts'] or D['revealed']) else set())
    D['clutter'] = [c for c in D['clutter'] if not (words(c) & part_words)]
    mounted = [m for m in dedup(D.get('mounted', []) + D.get('fixed', [])) if m != D['object']][:5]
    D['clutter'] = [c for c in D['clutter'] if c not in mounted and
                    not (words(c) & set().union(*[words(m) for m in mounted]) if mounted else False)]
    run.D, run.rev, run.mounted = D, rev, mounted
    run.full_prompts = dedup([D['object']] + mounted + [c for c in D['clutter'][:6] if c != D['object']])
    plain = dedup([f"{D['object']} {n}" for n in D.get('part_nouns', [])])
    run.crop_prompts = {'rest': dedup(D['parts'] + plain), 'closeup': dedup(D['parts'] + plain + D['revealed'])}
    run.prompts = {t: run.full_prompts + run.crop_prompts[t] for t in ('rest', 'closeup')}


# ---------------------------------------------------------------------------------------------------------- 2. SAM3
def sam3(run: PairRun, img_path: str, f: str, texts):
    """SAM3 instances of `texts` on one image (cached in the npz f): [(prompt index, instance index, text, mask, score)]."""
    if not os.path.exists(f) or 'sam3' in run.redo:
        r = subprocess.run([run.sam3_python, f'{HERE}/sam3_instances.py', img_path, f] + texts, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'SAM3 failed on {img_path}: {r.stderr[-2000:]}')
    z = np.load(f)
    h, w = z['shape']
    out = []
    for p, text in enumerate(z['prompts']):
        i = 0
        while f'm_{p}_{i}' in z:
            out.append((p, i, str(text), np.unpackbits(z[f'm_{p}_{i}'])[:h * w].reshape(h, w).astype(bool), float(z[f's_{p}_{i}'])))
            i += 1
    return out


def segment(run: PairRun, t: str):
    """Stage 2: SAM3 on photo t. Sets run.inst[t] = [(ID, text, full-resolution mask, score)] (ID = prompt letter +
    instance index; tiny instances dropped) and run.crops[t] = the object crop box (x0, y0, x1, y1): the object-concept
    instances scoring at least half the best one, with a 20 % margin."""
    run.inst, run.crops = getattr(run, 'inst', {}), getattr(run, 'crops', {})
    nf = len(run.full_prompts)
    for t in (t,):
        H, W = run.photos[t].shape[:2]
        L = []
        full = sam3(run, run.photo_paths[t], f'{run.out}/sam3_{t}.npz', run.full_prompts)
        for p, i, text, m, s in full:
            if m.sum() > 0.0005 * H * W:
                L.append((f'{chr(65 + p)}{i}', text, m, s))
        objs = [x for x in full if x[0] == 0]
        if objs:
            top = max(x[4] for x in objs)
            ys, xs = np.nonzero(np.any([x[3] for x in objs if x[4] >= 0.5 * top], 0))
            mx, my = 0.2 * np.ptp(xs), 0.2 * np.ptp(ys)
            cb = (max(0, int(xs.min() - mx)), max(0, int(ys.min() - my)), min(W, int(xs.max() + mx)), min(H, int(ys.max() + my)))
        else:
            cb = (0, 0, W, H)
        run.crops[t] = cb
        Image.fromarray(run.photos[t][cb[1]:cb[3], cb[0]:cb[2]]).save(f'{run.out}/crop_{t}.png')
        for p, i, text, m, s in sam3(run, f'{run.out}/crop_{t}.png', f'{run.out}/sam3_{t}_crop.npz', run.crop_prompts[t]):
            big = np.zeros((H, W), bool)
            big[cb[1]:cb[3], cb[0]:cb[2]] = m
            if big.sum() > 0.0003 * H * W:
                L.append((f'{chr(65 + nf + p)}{i}', text, big, s))
        run.inst[t] = L
        run.say(t, 'crop', cb, 'instances:', ', '.join(f'{k}={txt}({s:.2f})' for k, txt, _, s in L))


def auto_labels(run: PairRun, t: str):
    """Instances the VLM is not asked about. Mounted pieces -> MOUNTED; instances mostly outside the object crop ->
    FOREIGN; beyond the 8 best of their concept -> FOREIGN (clutter concepts) or SKIP (many small instances of one concept
    dilute the answers). Sets run.auto[t] (these labels) and run.shown[t] (the IDs shown to the VLM)."""
    run.auto, run.shown = getattr(run, 'auto', {}), getattr(run, 'shown', {})
    for t in (t,):
        x0, y0, x1, y1 = run.crops[t]
        run.auto[t], run.shown[t] = {}, []
        for text in run.prompts[t]:
            L = [x for x in run.inst[t] if x[1] == text]
            inside = []
            if text in run.mounted:
                run.auto[t].update({k: 'MOUNTED' for k, _, _, _ in L})
                continue
            for k, _, m, sc in L:
                if m[y0:y1, x0:x1].sum() < 0.5 * m.sum():
                    run.auto[t][k] = 'FOREIGN'
                else:
                    inside.append((k, sc))
            inside.sort(key=lambda x: -x[1])
            for k, _ in inside[8:]:
                run.auto[t][k] = 'FOREIGN' if text in run.full_prompts[1:] else 'SKIP'
            run.shown[t] += [k for k, _ in inside[:8]]
        run.say(t, f'{len(run.shown[t])} instances shown to the VLM, {len(run.auto[t])} labelled automatically')


def overlays(run: PairRun, t: str):
    """One numbered overlay per prompt, so that instances of one prompt never hide each other; part concepts are shown on
    the object crop."""
    img = run.photos[t]
    ims = []
    C = np.array([[230, 60, 60], [60, 110, 230], [50, 200, 80], [240, 190, 40], [180, 60, 200], [40, 200, 200],
                  [250, 120, 30], [140, 140, 140]])
    for text in run.prompts[t]:
        L = [x for x in run.inst[t] if x[1] == text and x[0] in run.shown[t]]
        if not L:
            continue
        ov = img.astype(float) * 0.5
        for j, (k, _, m, s) in enumerate(L):
            ov[m] = img[m] * 0.35 + C[j % 8] * 0.65
        ov = ov.clip(0, 255).astype(np.uint8)
        for j, (k, _, m, s) in enumerate(L):
            ys, xs = np.nonzero(m)
            cy, cx = int(np.median(ys)), int(np.median(xs))
            cv2.putText(ov, k, (cx - 40, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 12)
            cv2.putText(ov, k, (cx - 40, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255, 255, 255), 4)
        if text in run.crop_prompts[t]:
            x0, y0, x1, y1 = run.crops[t]
            ov = ov[y0:y1, x0:x1]
        ims.append((f'Instances of "{text}" (IDs {", ".join(x[0] for x in L)}):', ov))
    return ims


def _instance_maps(run: PairRun, t: str):
    return ({k: m for k, _, m, _ in run.inst[t]},
            {k for k, txt, _, _ in run.inst[t] if txt in run.crop_prompts[t]})


# ------------------------------------------------------------------------------------------------- 3a. pick (rest)
def pick_rest(run: PairRun) -> dict:
    """Stage 3 on the rest photo: labels of all rest instances (cached in pick_rest.json)."""
    D, ids_r = run.D, run.shown['rest']
    if os.path.exists(f'{run.out}/pick_rest.json') and 'pick' not in run.redo:
        lab_r = json.load(open(f'{run.out}/pick_rest.json'))
    else:
        masks, groupable = _instance_maps(run, 'rest')
        ans = vlm_vote(run, prompt('label_rest', description=D['description'], object=D['object'], ids=', '.join(ids_r)),
                       [('Rest photo (clean):', run.photos['rest'])] + overlays(run, 'rest'),
                       'pick_rest', ids_r, masks, groupable)
        lab_r = {**run.auto['rest'], **ans}
        json.dump(lab_r, open(f'{run.out}/pick_rest.json', 'w'), indent=1)
    run.say('rest labels:', lab_r)
    return lab_r


# ------------------------------------------------------------------------------------------------- 4. object mask
def side_clip(run: PairRun, obj, U, foreign):
    """A foreign instance touching the parts on the left / right: drop object pixels beyond the parts' boundary on that
    side, only in the rows where they touch (plus 3 % of the height). The boundary is a line fitted to the parts' per-row
    extreme pixels in those rows (seams are slanted in perspective); it is never extrapolated over the whole object."""
    if not foreign.any():
        return obj
    H, W = obj.shape
    near = ndi.binary_dilation(U, iterations=int(0.01 * W) + 3) & foreign
    if not near.any():
        return obj
    yy = np.arange(H)[:, None]
    xx = np.arange(W)[None]
    for side in ('L', 'R'):
        rows = [r for r in np.where(U.any(1) & near.any(1))[0]
                if ((np.where(near[r])[0] < np.where(U[r])[0].min()).any() if side == 'L'
                    else (np.where(near[r])[0] > np.where(U[r])[0].max()).any())]
        if len(rows) < 0.05 * H:
            continue
        rows = np.array(rows)
        ext = np.array([np.where(U[r])[0].min() if side == 'L' else np.where(U[r])[0].max() for r in rows])
        k, b = np.polyfit(rows, ext, 1)
        line = k * yy + b
        pad = int(0.03 * H)
        band = (yy >= rows.min() - pad) & (yy <= rows.max() + pad)
        obj = obj & ~(band & ((xx < line - 2) if side == 'L' else (xx > line + 2)))
        run.say(f'  clipped the {side} side at the seam to a foreign instance, rows {rows.min()}-{rows.max()}')
    return obj


def rmbg_box(run: PairRun, img, box):
    """RMBG-2.0 foreground of the photo inside box (the network is loaded on first use)."""
    sys.path.insert(0, HERE)
    from rmbg import foreground_in_box, load_rmbg
    if run.rmbg is None:
        run.rmbg = load_rmbg()
    return foreground_in_box(img, box, run.rmbg)


def object_mask(run: PairRun, t: str, part_ids, lab: dict):
    """Object silhouette on photo t (full resolution).

    The SAM3 object instance is chosen by geometry, not by the VLM: among the object-concept instances and the VLM's OBJECT
    picks, the highest-scoring one that contains >= 90 % of the parts (candidates the VLM labelled SKIP / FOREIGN only when
    none other qualifies; none when all of them were rejected). Mounted and fixed pieces that touch the instance or the
    parts are joined to it, transitively. RMBG runs in a box around everything with a 15 % margin (a partial instance must
    not crop the body), FOREIGN instances (other than items held inside a part) are removed, the sides are clipped at seams
    to foreign furniture and the connected piece holding the parts is kept. The instance trims the result only when it
    explains >= 85 % of it, and is added back when the cut-out covers less than 70 % of it.
    """
    D, img = run.D, run.photos[t]
    H, W = img.shape[:2]
    I = {k: m for k, _, m, _ in run.inst[t]}
    S = {k: s for k, _, _, s in run.inst[t]}
    U = np.any([I[k] for k in part_ids], 0) if part_ids else np.zeros((H, W), bool)
    cands = [k for k, txt, _, _ in run.inst[t] if txt == D['object']] + [k for k, v in lab.items() if v == 'OBJECT']
    vlm_obj = [k for k, v in lab.items() if v == 'OBJECT']
    good = [k for k in dict.fromkeys(cands) if (I[k] & U).sum() >= 0.9 * U.sum()] if U.any() else vlm_obj   # no parts:
    # trust the VLM's OBJECT pick, never the best-scoring candidate (it can be a neighboring piece of furniture)
    acc = [k for k in good if lab.get(k) not in ('SKIP', 'FOREIGN')]
    if U.any() and good and not acc:                       # every candidate rejected (e.g. the only object instance is the
        run.say(f'  {t}: all object candidates rejected by the VLM -> none used')   # open drawer): no instance
        good = []
    else:
        good = acc or good
    osam = I[max(good, key=lambda k: S[k])] if good else None

    # FOREIGN instances (the vote: not the target) win over the object instance: an instance spanning the target and its
    # neighbor is cut back to the target. Items held inside a part (bins in an open drawer) are never foreign.
    P0 = U.copy()                                          # the parts alone
    hulls = np.zeros((H, W), bool)
    for k in part_ids:
        hulls |= cv2.fillConvexPoly(np.zeros((H, W), np.uint8), cv2.convexHull(np.argwhere(I[k])[:, ::-1].astype(np.int32)), 1).astype(bool)
    fk = [k for k, v in lab.items() if v == 'FOREIGN' and (I[k] & hulls).sum() < 0.8 * I[k].sum()]
    foreign = np.any([I[k] for k in fk], 0) if fk else np.zeros((H, W), bool)
    hard = foreign & ~ndi.binary_dilation(P0, iterations=2)  # foreign pixels that are not on a part
    if osam is not None and (osam & hard).sum() > 0.02 * osam.sum():
        run.say(f'  {t}: {100 * (osam & hard).sum() / osam.sum():.0f} % of the object instance is FOREIGN -> cut from it')
        osam = osam & ~ndi.binary_dilation(hard, iterations=3)

    # mounted fixtures and named fixed pieces belong to the object: joined, transitively, when they touch the instance / parts
    # (not a piece that lies mostly beside a FOREIGN instance, e.g. the side panel of a neighboring cabinet)
    mounted = [k for k, v in lab.items() if v == 'MOUNTED' and S[k] >= 0.5]
    near_foreign = ndi.binary_dilation(hard, iterations=int(0.01 * max(H, W)) + 2)
    off = [k for k in mounted if (I[k] & near_foreign).sum() > 0.5 * I[k].sum()]
    if off:
        run.say(f'  {t}: mounted / fixed pieces beside FOREIGN instances, not joined: {off}')
        mounted = [k for k in mounted if k not in off]
    mt = []
    synth = False
    grow = U | (osam if osam is not None else False)
    while grow.any():
        gd = ndi.binary_dilation(grow, iterations=int(0.01 * max(H, W)) + 2)
        new = [k for k in mounted if k not in mt and (I[k] & gd).sum() >= min(0.02 * I[k].sum(), 500)]
        if not new:
            break
        mt += new
        grow = grow | np.any([I[k] for k in new], 0)
    if mt:
        run.say(f'  {t}: mounted / fixed pieces joined to the object: {mt}')
        M_ = np.any([I[k] for k in mt], 0)
        U = U | M_
        synth = osam is None                               # no object instance: parts + pieces stand in for it
        osam = osam | M_ if osam is not None else U.copy()

    fixed = [I[k] for k, v in lab.items() if v == 'FIXED']
    core = U | (osam if osam is not None else False) | (np.any(fixed, 0) if fixed else False)
    if not core.any():                                     # no parts, no object pick: the best object-concept instance
        oc = [k for k, txt, _, _ in run.inst[t] if txt == D['object']]
        if not oc:                                         # nothing found at all: fail instead of using the whole frame
            raise SystemExit(f'{t}: no object found (SAM3 has no {D["object"]!r} instance, and the vote kept no part, OBJECT '
                             f'or FIXED instance); check {run.out}/describe.json and the pick_{t}_*.txt answers, or give '
                             f'the masks by hand')
        osam = I[max(oc, key=lambda k: S[k])]
        core = osam
        run.say(f'  {t}: no parts / OBJECT pick, falling back to the best object instance')

    ys, xs = np.nonzero(core)
    bw, bh = np.ptp(xs), np.ptp(ys)
    box = (max(0, int(xs.min() - 0.15 * bw)), max(0, int(ys.min() - 0.15 * bh)),
           min(W, int(xs.max() + 0.15 * bw)), min(H, int(ys.max() + 0.15 * bh)))
    obj = rmbg_box(run, img, box)
    run.say(f'  {t}: object instance {max(good, key=lambda k: S[k]) if good else None}, BRIA box {box}, {obj.sum()} px')
    obj &= ~ndi.binary_dilation(foreign & ~core, iterations=3)
    obj = side_clip(run, obj, U, foreign & ~core)
    lab_cc, n = ndi.label(obj)
    keep = np.unique(lab_cc[(U if U.any() else core) & obj])
    obj = np.isin(lab_cc, keep[keep > 0])

    run.allow[t] = None
    if osam is not None:
        od = ndi.binary_dilation(osam, iterations=int(0.006 * max(H, W)) + 2) | U   # the parts count as explained
        expl = (obj & od).sum() / max(obj.sum(), 1)
        tight = ndi.binary_dilation(osam, iterations=2) | U  # trim and hole filling follow the instance's own edge
        run.allow[t] = tight | hulls
        if expl >= 0.85 or synth:                          # an instance built from named pieces always trims
            obj &= tight
        run.say(f'  {t}: object instance explains {expl:.2f} of the cut-out -> {"trim to it" if expl >= 0.85 or synth else "not used"}')
        cov = (obj & osam).sum() / max(osam.sum(), 1)
        if cov < 0.7:                                      # RMBG lost much of the instance (e.g. a close-up filling the photo)
            obj |= osam & ~ndi.binary_dilation(foreign & ~core, iterations=3)
            run.say(f'  {t}: the cut-out covers only {cov:.2f} of the object instance -> instance added')
    filled = ndi.binary_fill_holes(obj | U)
    obj = (obj | U) | (filled & run.allow[t]) if run.allow[t] is not None else filled
    if (obj & hard).any():                                 # hole filling must not bring FOREIGN pixels back
        obj &= ~ndi.binary_dilation(hard, iterations=3)
        obj |= P0
        lab_cc, n = ndi.label(obj)
        keep = np.unique(lab_cc[P0 & obj]) if P0.any() else np.unique(lab_cc[obj])
        obj = np.isin(lab_cc, keep[keep > 0])
    run.say(f'  {t}: object {obj.sum()} px')
    return obj


# ------------------------------------------------------------------------------------------------- 5. part masks
def dedup_parts(keys, I):
    """Two picks of the same part (specific phrase + plain phrase): IoU > 0.5 -> keep the larger instance."""
    keep = []
    for k in sorted(keys, key=lambda k: -I[k].sum()):
        if all((I[k] & I[j]).sum() / max((I[k] | I[j]).sum(), 1) <= 0.5 for j in keep):
            keep.append(k)
    return [k for k in keys if k in keep]


def to518(m):
    """Full-resolution mask -> 518 x 518: padded to a square (centered), resized bilinearly, thresholded at half."""
    H, W = m.shape
    S = max(H, W)
    big = np.zeros((S, S), np.uint8)
    big[(S - H) // 2:(S - H) // 2 + H, (S - W) // 2:(S - W) // 2 + W] = m * 255
    return np.array(Image.fromarray(big).resize((S518, S518), Image.BILINEAR)) > 127


def rgb518(img):
    """Photo -> 518 x 518 on white, padded to a square like to518, resized with Lanczos."""
    H, W = img.shape[:2]
    S = max(H, W)
    big = np.full((S, S, 3), 255, np.uint8)
    big[(S - H) // 2:(S - H) // 2 + H, (S - W) // 2:(S - W) // 2 + W] = img
    return np.array(Image.fromarray(big).resize((S518, S518), Image.LANCZOS))


def write_cond(run: PairRun, t: str, obj, parts, path: str) -> dict:
    """Writes cond.npz of photo t: rgb on white outside the object, object_mask, masks (body first, then `parts` in order),
    has_objmask.

    At 518: bites in the outline are filled (inside the instance's edge when it has one); overlapping parts go to the
    smaller one; a 5 x 5 majority vote over {body, parts} cleans speckled borders; each part keeps its main piece(s); on the
    close-up, the object pixels inside a part's convex hull join it (at most +50 %, items held in an open drawer); small body
    pieces enclosed by one part (hinges, rods, handles) go to that part; thin body seams between two parts are in no mask
    but stay in the object; body specks below 30 px are dropped.
    """
    allow = run.allow[t]
    o5 = to518(obj)
    o5f = ndi.binary_fill_holes(o5 | ndi.binary_closing(np.pad(o5, 8), iterations=4)[8:-8, 8:-8])
    o5 = o5 | (o5f & to518(allow)) if allow is not None else o5f
    P5 = [ndi.binary_fill_holes(ndi.binary_closing(to518(m), iterations=2)) & o5 for m in parts]
    for i in range(len(P5)):                               # overlaps: the smaller instance wins
        for j in range(len(P5)):
            if i != j and P5[i].sum() < P5[j].sum():
                P5[j] &= ~P5[i]
    if P5:                                                 # 5 x 5 majority vote over {body, parts} inside the object
        lab = np.zeros(o5.shape, int)
        for i, p in enumerate(P5):
            lab[p] = i + 1
        votes = np.stack([ndi.uniform_filter(((lab == i) & o5).astype(float), 5) for i in range(len(P5) + 1)])
        lab = np.where(o5, votes.argmax(0), 0)
        P5 = [(lab == i + 1) & o5 for i in range(len(P5))]
    for i, p in enumerate(P5):                             # each part's main piece(s): stray bits go to the body
        cc, n = ndi.label(p)
        if n > 1:
            sz = ndi.sum(p, cc, range(1, n + 1))
            P5[i] = np.isin(cc, [j + 1 for j, v in enumerate(sz) if v >= 0.2 * sz.max()])
    if t == 'closeup':                                     # what lies inside a close-up part's convex hull belongs to it
        for i, p in enumerate(P5):
            if p.sum() < 50:
                continue
            hull = cv2.fillConvexPoly(np.zeros(o5.shape, np.uint8), cv2.convexHull(np.argwhere(p)[:, ::-1].astype(np.int32)), 1).astype(bool)
            add = hull & o5 & ~np.any(P5, 0)
            if 0 < add.sum() <= 0.5 * p.sum():
                P5[i] = p | add
                run.say(f'  {t}: slot {i + 1} takes {int(add.sum())} px inside its hull')
    anyp = np.any(P5, 0) if P5 else np.zeros_like(o5)
    base = o5 & ~anyp
    lab_cc, n = ndi.label(base)
    moved = 0
    for c in range(1, n + 1):                              # small body pieces enclosed by one part
        comp = lab_cc == c
        if comp.sum() > 400:
            continue
        ring = ndi.binary_dilation(comp, iterations=2) & ~comp & o5
        cnt = [int((ring & p).sum()) for p in P5]
        if not cnt or not ring.sum():
            continue
        second = sorted(cnt)[-2] if len(cnt) > 1 else 0
        if max(cnt) >= 0.7 * ring.sum() and second <= 0.15 * ring.sum():
            P5[int(np.argmax(cnt))] |= comp
            base &= ~comp
            moved += int(comp.sum())
    near = np.sum([ndi.binary_dilation(p, iterations=3) for p in P5], 0) if P5 else np.zeros(o5.shape, int)
    seam = base & ~ndi.binary_opening(base, iterations=2) & (near >= 2)
    base &= ~seam
    run.say(f'  {t}: {moved} px of small base pieces given to the part they sit on')
    lab_cc, n = ndi.label(base)
    sz = ndi.sum(base, lab_cc, range(1, n + 1))
    base = np.isin(lab_cc, [i + 1 for i, s in enumerate(sz) if s >= 30])
    masks = np.stack([base] + P5)
    rgb = rgb518(run.photos[t])
    rgb[~o5] = 255
    np.savez(path, rgb=rgb, object_mask=o5, masks=masks, has_objmask=np.bool_(True))
    run.say(f'  {t}: wrote {path}: object {o5.sum()} px, slots', [int(m.sum()) for m in masks],
            f'seams {int((o5 & ~masks.any(0)).sum())} px')
    return dict(np.load(path))


def rest_masks(run: PairRun, lab_r: dict, out_name: str):
    """Stages 4-5 on the rest photo: the rest parts (deduplicated, left to right) and <out>_rest/cond.npz. Returns
    (rest part IDs, rest cond arrays)."""
    I_r = {k: m for k, _, m, _ in run.inst['rest']}
    rest_parts = sorted(dedup_parts([k for k, v in lab_r.items() if v == 'PART'], I_r), key=lambda k: np.nonzero(I_r[k])[1].mean())
    obj_r = object_mask(run, 'rest', rest_parts, lab_r)
    # a 'part' covering > 85 % of the object is the whole front: replace it by its largest duplicate (part-concept instance
    # at IoU > 0.5) below that size, else drop it
    for k in [k for k in rest_parts if (I_r[k] & obj_r).sum() > 0.85 * obj_r.sum()]:
        alt = [j for j, txt, m, _ in run.inst['rest'] if txt in run.crop_prompts['rest'] and j != k
               and (m & obj_r).sum() <= 0.85 * obj_r.sum() and (m & I_r[k]).sum() / max((m | I_r[k]).sum(), 1) > 0.5]
        rest_parts = [x for x in rest_parts if x != k] + ([max(alt, key=lambda j: I_r[j].sum())] if alt else [])
        run.say(f'  rest part {k} covers > 85 % of the object -> {max(alt, key=lambda j: I_r[j].sum()) if alt else "dropped"}')
    rest_parts = sorted(rest_parts, key=lambda k: np.nonzero(I_r[k])[1].mean())
    tiny = [k for k in rest_parts if I_r[k].sum() < run.tiny_frac * obj_r.sum()]
    if tiny:
        run.say('  tiny parts -> base:', tiny)
        rest_parts = [k for k in rest_parts if k not in tiny]
    run.say('rest parts (left to right):', rest_parts)
    rd = f'{run.pair}/{out_name}_rest'
    os.makedirs(rd, exist_ok=True)
    return rest_parts, write_cond(run, 'rest', obj_r, [I_r[k] for k in rest_parts], f'{rd}/cond.npz')


def overview(run: PairRun, paths, out_png: str):
    """One row per cond.npz: every mask tinted on the photo, the background lightened."""
    rows = []
    for path in paths:
        z = np.load(path)
        rgb = z['rgb'].astype(float)
        o = z['object_mask']
        row = []
        for i, mm in enumerate(z['masks']):
            im = rgb * 0.35 + 255 * 0.4 * (~o)[..., None]
            im[mm] = rgb[mm] * 0.35 + PALETTE[i % 7] * 0.65
            row.append(im)
        rows.append(np.concatenate(row, 1))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    Image.fromarray(np.concatenate(rows, 0).clip(0, 255).astype(np.uint8)).save(out_png)
    run.say('overview', out_png)


def main_rest(a):
    """auto_masks on one rest photo: the part masks of the rest stages only, as <out>/masks_auto/pair_rest/cond.npz (the
    input of `inference.py generate --image`)."""
    os.makedirs(a.out, exist_ok=True)
    run = PairRun(a.out, 'masks_auto', a.model or VLM_DEFAULT_MODEL[a.vlm], set(a.redo.split(',')), a.sam3_python, a.tiny_frac,
                  photos={'rest': os.path.abspath(a.image)}, vlm=a.vlm)
    Dr = describe_rest(run)
    concepts(run, dict(Dr, revealed=[]))
    segment(run, 'rest')
    auto_labels(run, 'rest')
    rest_masks(run, pick_rest(run), 'masks_auto/pair')
    cond = f'{run.pair}/masks_auto/pair_rest/cond.npz'
    overview(run, [cond], f'{run.pair}/masks_auto/overview.png')
    run.say(f'wrote {cond} and {run.pair}/masks_auto/overview.png; next: python inference.py generate --image {cond} ...')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pair', nargs='?', help='sequence folder (sequence.json); or --image for one rest photo')
    ap.add_argument('--image', default=None, help='one rest photo: part masks of the rest photo only (with --out)')
    ap.add_argument('--out', default=None, help='output folder of --image')
    ap.add_argument('--vlm', default='claude-cli', choices=sorted(VLM_BACKENDS),
                    help='VLM backend: claude-cli (Claude Code, logged in), anthropic (Anthropic API, ANTHROPIC_API_KEY) or '
                         'codex (Codex CLI, logged in)')
    ap.add_argument('--model', default=None,
                    help='model of the VLM calls (default: opus for claude-cli, claude-opus-5-5 for anthropic, the Codex '
                         'CLI default for codex)')
    sam3_env = os.path.join(HERE, '..', '..', '.pixi', 'envs', 'sam3', 'bin', 'python')
    ap.add_argument('--sam3_python', default=os.environ.get('SAM3_PYTHON', sam3_env if os.path.exists(sam3_env) else 'python'),
                    help='Python of the SAM3 environment (default: $SAM3_PYTHON, else the pixi environment sam3, else python)')
    ap.add_argument('--tiny_frac', type=float, default=0.0,
                    help='rest parts below this fraction of the object go to the body (e.g. 0.01 drops knobs; default off)')
    ap.add_argument('--redo', default='', help='comma list of cached stages to recompute: describe, sam3, pick, pick_closeup')
    a = ap.parse_args()
    if a.image:
        if not a.out:
            ap.error('--image needs --out')
        return main_rest(a)
    if not a.pair or not os.path.exists(os.path.join(a.pair, 'sequence.json')):
        raise SystemExit(f'{a.pair} has no sequence.json')
    try:
        from auto_masks_sequence import main_sequence           # the sequence stages (close-up, registration views)
    except ImportError:
        raise SystemExit('a sequence needs auto_masks_sequence.py, which is not part of this installation; use --image')
    main_sequence(a)


if __name__ == '__main__':
    main()
