"""DINOv2 feature extraction and SLat encoding in one pass per object, without writing the features to disk.

    python dataset_toolkits/encode_slat_latent.py --output_dir <dataset root>
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import copy
import json
import argparse

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import utils3d
from tqdm import tqdm
from easydict import EasyDict as edict
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from torchvision import transforms
from PIL import Image

import artreveal.models as models
import artreveal.modules.sparse as sp


torch.set_grad_enabled(False)


def get_data(frames, sha256):
    """Load + preprocess the render views for one object (from extract_feature.py)."""
    with ThreadPoolExecutor(max_workers=16) as executor:
        def worker(view):
            image_path = os.path.join(opt.output_dir, 'renders', sha256, view['file_path'])
            try:
                image = Image.open(image_path)
            except Exception:
                print(f"Error loading image {image_path}")
                return None
            image = image.resize((518, 518), Image.Resampling.LANCZOS)
            image = np.array(image).astype(np.float32) / 255
            image = image[:, :, :3] * image[:, :, 3:]
            image = torch.from_numpy(image).permute(2, 0, 1).float()

            c2w = torch.tensor(view['transform_matrix'])
            c2w[:3, 1:3] *= -1
            extrinsics = torch.inverse(c2w)
            fov = view['camera_angle_x']
            intrinsics = utils3d.torch.intrinsics_from_fov_xy(torch.tensor(fov), torch.tensor(fov))
            return {'image': image, 'extrinsics': extrinsics, 'intrinsics': intrinsics}

        for data in executor.map(worker, frames):
            if data is not None:
                yield data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, required=True,
                        help='dataset root (metadata.csv, renders/, voxels/); writes '
                             'latents/<feature model>_<encoder>/<key>.npz {feats, coords}')
    parser.add_argument('--model', type=str, default='dinov2_vitl14_reg',
                        help='DINOv2 feature model')
    parser.add_argument('--enc_pretrained', type=str,
                        default='microsoft/TRELLIS-image-large/ckpts/slat_enc_swin8_B_64l8_fp16',
                        help='Pretrained SLAT encoder')
    parser.add_argument('--instances', type=str, default=None,
                        help='text file of keys to encode, one per line (default: every rendered, voxelized entry '
                             'of metadata.csv without a latent)')
    parser.add_argument('--batch_size', type=int, default=32, help='views per DINOv2 batch')
    parser.add_argument('--rank', type=int, default=0, help='shard index (one process per GPU)')
    parser.add_argument('--world_size', type=int, default=1, help='number of shards')
    opt = parser.parse_args()
    opt = edict(vars(opt))

    feature_name = opt.model
    latent_name = f'{feature_name}_{opt.enc_pretrained.split("/")[-1]}'
    os.makedirs(os.path.join(opt.output_dir, 'latents', latent_name), exist_ok=True)

    # models: DINOv2 (features) + SLAT encoder (features -> latent)
    dinov2_model = torch.hub.load('facebookresearch/dinov2', opt.model)
    dinov2_model.eval().cuda()
    transform = transforms.Compose([
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    n_patch = 518 // 14
    encoder = models.from_pretrained(opt.enc_pretrained).eval().cuda()

    if not os.path.exists(os.path.join(opt.output_dir, 'metadata.csv')):
        raise ValueError('metadata.csv not found')
    metadata = pd.read_csv(os.path.join(opt.output_dir, 'metadata.csv'))
    if opt.instances is not None:
        with open(opt.instances, 'r') as f:
            instances = f.read().splitlines()
        metadata = metadata[metadata['sha256'].isin(instances)]
    else:
        if f'latent_{latent_name}' in metadata.columns:
            metadata = metadata[metadata[f'latent_{latent_name}'] == False]
        metadata = metadata[metadata['voxelized'] == True]
        metadata = metadata[metadata['rendered'] == True]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]
    records = []

    # skip objects whose latent already exists
    sha256s = list(metadata['sha256'].values)
    for sha256 in copy.copy(sha256s):
        if os.path.exists(os.path.join(opt.output_dir, 'latents', latent_name, f'{sha256}.npz')):
            records.append({'sha256': sha256, f'latent_{latent_name}': True})
            sha256s.remove(sha256)

    # Per entry (assembly or part): the 150 feature views under renders/<key>/ -> DINOv2 patch tokens -> projected onto
    # the voxels of voxels/<key>.ply and bilinearly sampled -> mean over views -> SLat encoder (the extract_feature.py +
    # encode_latent.py steps of the TRELLIS toolkit).
    load_queue = Queue(maxsize=4)
    try:
        with ThreadPoolExecutor(max_workers=8) as loader_executor, \
             ThreadPoolExecutor(max_workers=8) as saver_executor:
            def loader(sha256):
                try:
                    with open(os.path.join(opt.output_dir, 'renders', sha256, 'transforms.json')) as f:
                        frames = json.load(f)['frames']
                    data = []
                    for datum in get_data(frames, sha256):
                        datum['image'] = transform(datum['image'])
                        data.append(datum)
                    positions = utils3d.io.read_ply(
                        os.path.join(opt.output_dir, 'voxels', f'{sha256}.ply'))[0]
                    load_queue.put((sha256, data, positions))
                except Exception as e:
                    print(f"Error loading data for {sha256}: {e}")
            loader_executor.map(loader, sha256s)

            def saver(sha256, pack):
                np.savez_compressed(
                    os.path.join(opt.output_dir, 'latents', latent_name, f'{sha256}.npz'), **pack)
                records.append({'sha256': sha256, f'latent_{latent_name}': True})

            for _ in tqdm(range(len(sha256s)), desc="Extracting SLAT latents"):
                sha256, data, positions = load_queue.get()
                positions = torch.from_numpy(positions).float().cuda()
                indices = ((positions + 0.5) * 64).long()
                assert torch.all(indices >= 0) and torch.all(indices < 64), "voxel out of bounds"
                N, n_views = positions.shape[0], len(data)

                # accumulate per-voxel features over views (no all-view buffer)
                feat_sum = torch.zeros(N, 1024, device='cuda')
                for i in range(0, n_views, opt.batch_size):
                    batch = data[i:i + opt.batch_size]
                    bs = len(batch)
                    images = torch.stack([d['image'] for d in batch]).cuda()
                    extr = torch.stack([d['extrinsics'] for d in batch]).cuda()
                    intr = torch.stack([d['intrinsics'] for d in batch]).cuda()
                    feats = dinov2_model(images, is_training=True)['x_prenorm']
                    patchtokens = feats[:, dinov2_model.num_register_tokens + 1:] \
                        .permute(0, 2, 1).reshape(bs, 1024, n_patch, n_patch)
                    uv = utils3d.torch.project_cv(positions, extr, intr)[0] * 2 - 1   # (bs,N,2)
                    sampled = F.grid_sample(
                        patchtokens, uv.unsqueeze(1), mode='bilinear', align_corners=False
                    ).squeeze(2).permute(0, 2, 1)                                     # (bs,N,1024)
                    feat_sum += sampled.sum(0)

                # mean over views, rounded to fp16 to match the two-step pipeline
                feat = (feat_sum / n_views).half().float()

                st = sp.SparseTensor(
                    feats=feat,
                    coords=torch.cat([torch.zeros(N, 1, dtype=torch.int, device='cuda'),
                                      indices.int()], dim=1),
                )
                latent = encoder(st, sample_posterior=False)
                assert torch.isfinite(latent.feats).all(), "Non-finite latent"
                pack = {
                    'feats': latent.feats.cpu().numpy().astype(np.float32),
                    'coords': latent.coords[:, 1:].cpu().numpy().astype(np.uint8),
                }
                saver_executor.submit(saver, sha256, pack)

            saver_executor.shutdown(wait=True)
    except Exception as e:
        print(f"Error during processing: {e}")

    pd.DataFrame.from_records(records).to_csv(
        os.path.join(opt.output_dir, f'latent_{latent_name}_{opt.rank}.csv'), index=False)
