"""Part masks of a photo from SAM2 point / box prompts, one prompt per movable part."""
import argparse
import os
import sys
import types

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from auto_masks import PALETTE, overview, write_cond  # noqa: E402
from rmbg import foreground_in_box, load_rmbg  # noqa: E402

SAM2_REPO = 'facebook/sam2.1-hiera-large'


class Sam2:
    """SAM2 image predictor on one image: set_image once, then point / box prompts."""

    def __init__(self, device='cuda'):
        from transformers import Sam2Model, Sam2Processor
        self.proc = Sam2Processor.from_pretrained(SAM2_REPO)
        self.model = Sam2Model.from_pretrained(SAM2_REPO).to(device).eval()
        self.device = device

    @torch.no_grad()
    def set_image(self, img: np.ndarray):
        px = self.proc(images=Image.fromarray(img), return_tensors='pt')['pixel_values'].to(self.device)
        self.emb = self.model.get_image_embeddings(px)
        self.size = list(img.shape[:2])

    @torch.no_grad()
    def predict(self, points=None, labels=None, box=None):
        """One prompt (points [[x, y], ...] with labels 1 = on / 0 = off, and / or a box [x0, y0, x1, y1]) ->
        three masks (3, H, W) bool and SAM2's IoU estimates (3,)."""
        kw = dict(original_sizes=[self.size], return_tensors='pt')
        if points:
            kw.update(input_points=[[points]], input_labels=[[labels]])
        if box:
            kw.update(input_boxes=[[box]])
        p = self.proc(**kw)
        p = {k: v.to(self.device) for k, v in p.items() if k != 'original_sizes'}
        out = self.model(image_embeddings=self.emb, multimask_output=True, **p)
        # SAM2's input is the image stretched to 1024 x 1024 (no padding): the low-res logits resize straight back
        logits = torch.nn.functional.interpolate(out.pred_masks[0], self.size, mode='bilinear', align_corners=False)
        return (logits[0] > 0).cpu().numpy(), out.iou_scores[0, 0].cpu().numpy()


def parse_prompt(s: str):
    """'x,y;-x,y' / 'x0,y0,x1,y1', optionally ':k' -> (points, labels, box, k (0-based) or None)."""
    s, _, k = s.partition(':')
    if k and k not in ('1', '2', '3'):
        raise SystemExit(f'prompt {s}:{k}: the mask number is 1, 2 or 3')
    pts, labels, box = [], [], None
    for item in s.split(';'):
        v = [float(t) for t in item.lstrip('-').split(',')]
        if len(v) == 4 and not item.startswith('-'):
            box = v
        elif len(v) == 2:
            pts.append(v)
            labels.append(0 if item.startswith('-') else 1)
        else:
            raise SystemExit(f'prompt {item!r}: expected x,y or x0,y0,x1,y1')
    return pts, labels, box, int(k) - 1 if k else None


def largest_piece(m: np.ndarray) -> np.ndarray:
    cc, n = ndi.label(m)
    return cc == (np.argmax(ndi.sum(m, cc, range(1, n + 1))) + 1) if n > 1 else m


def segment(sam: Sam2, prompt: str):
    """-> (kept mask, the three proposals, their scores, the kept index)."""
    pts, labels, box, k = parse_prompt(prompt)
    M, iou = sam.predict(pts, labels, box)
    k = int(np.argmax(iou)) if k is None else k
    return largest_piece(M[k]), M, iou, k


def grid_png(img: np.ndarray, path: str):
    """The photo with a labelled pixel grid (~10 lines along the long side), to read prompt coordinates off."""
    im = img.copy()
    H, W = im.shape[:2]
    step = max(H, W) / 10
    step = int(min((1, 2, 5, 10), key=lambda f: abs(f * 10 ** np.floor(np.log10(step)) - step)) * 10 ** np.floor(np.log10(step)))
    fs = max(H, W) / 1600
    for x in range(0, W, step):
        cv2.line(im, (x, 0), (x, H), (255, 255, 255), 1)
        cv2.putText(im, str(x), (x + 3, int(24 * fs) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * fs, (255, 0, 0), max(1, int(2 * fs)))
    for y in range(step, H, step):
        cv2.line(im, (0, y), (W, y), (255, 255, 255), 1)
        cv2.putText(im, str(y), (3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * fs, (255, 0, 0), max(1, int(2 * fs)))
    Image.fromarray(im).save(path)


def prompts_png(img, rows, path, h=360):
    """One row per prompt: SAM2's three proposals tinted, the prompt drawn, the kept one framed, scores in the corner."""
    out = []
    for name, prompt, M, iou, k in rows:
        pts, labels, box, _ = parse_prompt(prompt)
        r = max(6, img.shape[0] // 120)
        tiles = []
        for j in range(3):
            t = img.astype(float) * 0.45
            t[M[j]] = img[M[j]] * 0.4 + PALETTE[1] * 0.6
            t = t.clip(0, 255).astype(np.uint8)
            for (x, y), l in zip(pts, labels):
                cv2.circle(t, (int(x), int(y)), r, (60, 220, 60) if l else (230, 60, 60), -1)
            if box:
                cv2.rectangle(t, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (60, 220, 60), r // 2)
            t = cv2.resize(t, (int(img.shape[1] * h / img.shape[0]), h))
            cv2.rectangle(t, (0, 0), (t.shape[1] - 1, h - 1), (255, 210, 0) if j == k else (40, 40, 40), 6 if j == k else 1)
            cv2.putText(t, f'{name}:{j + 1}  {iou[j]:.2f}', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            tiles.append(t)
        out.append(np.concatenate(tiles, 1))
    Image.fromarray(np.concatenate(out, 0)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', required=True, help='photo of the object, parts closed')
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', action='append', default=[], help="SAM2 prompt of one movable part, in photo pixels (repeatable): 'x,y' a point, 'x,y;x,y;-x,y' "
                         "several ('-' = not on the part; write --part=-x,y when it starts with '-'), 'x0,y0,x1,y1' a "
                         "box; ':k' keeps SAM2's k-th of three proposals (default: its best). Without --part: grid.png, "
                         "the photo with pixel coordinates")
    ap.add_argument('--object', default=None, help='SAM2 prompt of the whole object, same syntax (default: background removal). Everything of the object outside the parts is the body')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    img = np.array(Image.open(a.image).convert('RGB'))
    H, W = img.shape[:2]
    if not a.part:
        grid_png(img, os.path.join(a.out, 'grid.png'))
        raise SystemExit(f'no --part prompts: read the pixel coordinates of the parts off {a.out}/grid.png')
    if a.object is None:                                     # before SAM2 loads: the two never share the GPU
        net = load_rmbg()
        obj = largest_piece(foreground_in_box(img, (0, 0, W, H), net))
        del net
        torch.cuda.empty_cache()
    sam = Sam2()
    sam.set_image(img)
    rows, parts = [], []
    for i, p in enumerate(a.part):
        m, M, iou, k = segment(sam, p)
        parts.append(m)
        rows.append((f'part {i + 1}', p, M, iou, k))
        print(f'part {i + 1} ({p}): proposal {k + 1} of 3 (SAM2 IoU {iou[k]:.2f}), {int(m.sum())} px')
    if a.object is not None:
        obj, M, iou, k = segment(sam, a.object)
        rows.append(('object', a.object, M, iou, k))
    obj = obj | np.any(parts, 0)
    prompts_png(img, rows, os.path.join(a.out, 'prompts.png'))
    order = np.argsort([np.nonzero(m)[1].mean() for m in parts], kind='stable')   # left to right, as auto_masks.py
    run = types.SimpleNamespace(allow={'rest': None}, photos={'rest': img}, say=print)
    cond = os.path.join(a.out, 'cond.npz')
    write_cond(run, 'rest', obj, [parts[i] for i in order], cond)
    overview(run, [cond], os.path.join(a.out, 'overview.png'))
    print(f'wrote {cond}; check {a.out}/prompts.png and {a.out}/overview.png')


if __name__ == '__main__':
    main()
