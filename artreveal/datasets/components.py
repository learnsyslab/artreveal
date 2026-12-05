from typing import *
from abc import abstractmethod
import os
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class StandardDatasetBase(Dataset):
    """
    Base class for standard datasets.

    Args:
        roots (str): paths to the dataset
    """

    def __init__(self,
        roots: str,
    ):
        super().__init__()
        self.roots = roots.split(',')
        self.instances = []
        self.metadata = pd.DataFrame()
        
        self._stats = {}
        for root in self.roots:
            key = os.path.basename(root)
            self._stats[key] = {}
            metadata = pd.read_csv(os.path.join(root, 'metadata.csv'))
            self._stats[key]['Total'] = len(metadata)
            metadata, stats = self.filter_metadata(metadata)
            self._stats[key].update(stats)
            self.instances.extend([(root, sha256) for sha256 in metadata['sha256'].values])
            metadata.set_index('sha256', inplace=True)
            self.metadata = pd.concat([self.metadata, metadata])
            
    @abstractmethod
    def filter_metadata(self, metadata: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        pass
    
    @abstractmethod
    def get_instance(self, root: str, instance: str) -> Dict[str, Any]:
        pass
        
    def __len__(self):
        return len(self.instances)

    def __getitem__(self, index) -> Dict[str, Any]:
        try:
            root, instance = self.instances[index]
            return self.get_instance(root, instance)
        except Exception as e:
            print(e)
            return self.__getitem__(np.random.randint(0, len(self)))
        
    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Total instances: {len(self)}')
        lines.append(f'  - Sources:')
        for key, stats in self._stats.items():
            lines.append(f'    - {key}:')
            for k, v in stats.items():
                lines.append(f'      - {k}: {v}')
        return '\n'.join(lines)


class ImageConditionedMixin:
    def __init__(self, roots, *, image_size=518, cond_subdir='renders_cond', **kwargs):
        self.image_size = image_size
        self.cond_subdir = cond_subdir
        super().__init__(roots, **kwargs)
    
    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        metadata = metadata[metadata[f'cond_rendered']]
        stats['Cond rendered'] = len(metadata)
        return metadata, stats
    
    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
       
        image_root = os.path.join(root, self.cond_subdir, instance)
        with open(os.path.join(image_root, 'transforms.json')) as f:
            metadata = json.load(f)
        n_views = len(metadata['frames'])
        view = np.random.randint(n_views)
        metadata = metadata['frames'][view]

        image_path = os.path.join(image_root, metadata['file_path'])
        image = Image.open(image_path)

        alpha = np.array(image.getchannel(3))
        bbox = np.array(alpha).nonzero()
        bbox = [bbox[1].min(), bbox[0].min(), bbox[1].max(), bbox[0].max()]
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        hsize = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2
        aug_size_ratio = 1.2
        aug_hsize = hsize * aug_size_ratio
        aug_center_offset = [0, 0]
        aug_center = [center[0] + aug_center_offset[0], center[1] + aug_center_offset[1]]
        aug_bbox = [int(aug_center[0] - aug_hsize), int(aug_center[1] - aug_hsize), int(aug_center[0] + aug_hsize), int(aug_center[1] + aug_hsize)]
        image = image.crop(aug_bbox)

        image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        alpha = image.getchannel(3)
        image = image.convert('RGB')
        image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
        alpha = torch.tensor(np.array(alpha)).float() / 255.0
        image = image * alpha.unsqueeze(0)
        pack['cond'] = image
       
        return pack


def load_view(img_dir: str, view: Optional[int], image_size: int, return_meta: bool = False):
    """
    One render of a render folder (`transforms.json` frames, RGBA images, `seg/` instance maps of the same name).

    Crop = the full-object alpha bbox enlarged 1.2x (square), LANCZOS resize for the RGB, NEAREST for the seg map, so every
    part mask of one object shares the framing of its image.

    Args:
        img_dir: render folder
        view: frame index (taken modulo the frame count); None draws one uniformly with np.random
        image_size: side S of the conditioning image
        return_meta: also return the camera of the frame

    Returns:
        cond (3, S, S) RGB * alpha, seg (S, S) int instance map, seg_raw full-resolution instance map, and with
        return_meta {'c2w' (4, 4) OpenGL camera-to-world in the grid frame, 'fov' camera_angle_x (rad), 'wh' full-res
        (W, H), 'box' the crop box [x0, y0, x1, y1] in full-res pixels}.
    """
    frames = json.load(open(os.path.join(img_dir, 'transforms.json')))['frames']
    if view is None:
        view = np.random.randint(len(frames))
    frame = frames[view % len(frames)]
    image = Image.open(os.path.join(img_dir, frame['file_path']))
    seg_raw = np.array(Image.open(os.path.join(img_dir, 'seg', os.path.basename(frame['file_path']))))
    alpha = np.array(image.getchannel(3))
    nz = alpha.nonzero()
    if len(nz[0]) == 0:
        raise ValueError(f'empty alpha in {img_dir} view {view}')
    bbox = [nz[1].min(), nz[0].min(), nz[1].max(), nz[0].max()]
    center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
    hsize = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2 * 1.2
    aug_bbox = [int(center[0] - hsize), int(center[1] - hsize), int(center[0] + hsize), int(center[1] + hsize)]
    image = image.crop(aug_bbox).resize((image_size, image_size), Image.Resampling.LANCZOS)
    seg = np.array(Image.fromarray(seg_raw).crop(aug_bbox).resize((image_size, image_size), Image.Resampling.NEAREST))
    a = torch.tensor(np.array(image.getchannel(3))).float() / 255.0
    rgb = torch.tensor(np.array(image.convert('RGB'))).permute(2, 0, 1).float() / 255.0
    if return_meta:
        meta = {'c2w': np.asarray(frame['transform_matrix'], np.float32), 'fov': float(frame['camera_angle_x']),
                'wh': (seg_raw.shape[1], seg_raw.shape[0]), 'box': [float(b) for b in aug_bbox]}
        return rgb * a.unsqueeze(0), seg, seg_raw, meta
    return rgb * a.unsqueeze(0), seg, seg_raw
