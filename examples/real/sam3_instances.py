"""SAM3 concept-prompted instance masks of one photo; run by auto_masks.py in the SAM3 environment."""
import os
import sys

import numpy as np

SAM3_REPO = 'facebook/sam3'
SAM3_FILE = 'sam3.pt'
CONF = 0.3                          # instance confidence threshold
IMGSZ = 1024                        # SAM3 inference resolution


def sam3_checkpoint() -> str:
    """Path of sam3.pt: $SAM3_CHECKPOINT if set, else $SAM3_CHECKPOINT_DIR/sam3.pt, downloaded there on first use."""
    if os.environ.get('SAM3_CHECKPOINT'):
        return os.environ['SAM3_CHECKPOINT']
    d = os.environ.get('SAM3_CHECKPOINT_DIR', os.path.expanduser('~/.cache/artreveal/sam3'))
    p = os.path.join(d, SAM3_FILE)
    if not os.path.exists(p):
        from huggingface_hub import hf_hub_download
        os.makedirs(d, exist_ok=True)
        hf_hub_download(repo_id=SAM3_REPO, filename=SAM3_FILE, local_dir=d)
    return p


class Sam3:
    """The ultralytics SAM3 semantic predictor, loaded once and queried with one text concept at a time."""

    def __init__(self, conf: float = CONF, imgsz: int = IMGSZ):
        from ultralytics.models.sam import SAM3SemanticPredictor
        self.predictor = SAM3SemanticPredictor(overrides=dict(
            conf=conf, task='segment', mode='predict', imgsz=imgsz,
            model=sam3_checkpoint(), half=True, save=False, verbose=False,
        ))

    def segment(self, image_path: str, text: str):
        """[(boolean mask at the photo's resolution, score)] for one concept prompt. The image is passed by path, which
        avoids any RGB / BGR ambiguity of array sources."""
        import cv2
        out = []
        for r in self.predictor(source=str(image_path), text=[text], stream=False):
            if r.masks is None:
                continue
            data = r.masks.data.cpu().numpy()                          # (N, h, w) at the model resolution
            H, W = r.orig_shape
            scores = r.boxes.conf.cpu().numpy().tolist() if r.boxes is not None and r.boxes.conf is not None else [1.0] * len(data)
            for m, sc in zip(data, scores):
                out.append((cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool), float(sc)))
        return out


def main():
    img, out, prompts = sys.argv[1], sys.argv[2], sys.argv[3:]
    sam = Sam3()                                                        # one call per prompt, instances above CONF kept
    res, shape = {}, None
    for p, text in enumerate(prompts):
        for i, (m, sc) in enumerate(sam.segment(img, text)):
            shape = m.shape
            res[f'm_{p}_{i}'] = np.packbits(m)
            res[f's_{p}_{i}'] = np.float32(sc)
        print(f'{os.path.basename(img)} "{text}": {sum(k.startswith(f"m_{p}_") for k in res)} instances', flush=True)
    if shape is None:
        from PIL import Image
        w, h = Image.open(img).size
        shape = (h, w)
    # m_<p>_<i>: instance i of prompt p (boolean mask at the photo's resolution, np.packbits), s_<p>_<i>: its score
    np.savez_compressed(out, shape=np.array(shape), prompts=np.array(prompts), **res)


if __name__ == '__main__':
    main()
