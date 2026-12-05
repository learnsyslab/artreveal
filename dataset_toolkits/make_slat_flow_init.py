r"""Initialization checkpoint of the phase-1 SLat denoiser (PartSLatFlowModel) from OmniPart's part-synthesis SLat model.

    python dataset_toolkits/make_slat_flow_init.py --verify

The OmniPart weights are downloaded from Hugging Face on first use (--omnipart takes a local file too).
"""

import os
import sys
import argparse

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from artreveal import models                       # noqa: E402
import artreveal.modules.sparse as sp               # noqa: E402


MODEL_KEYS = ('resolution', 'in_channels', 'model_channels', 'cond_channels', 'out_channels',
              'num_blocks', 'num_heads', 'mlp_ratio', 'patch_size', 'num_io_res_blocks',
              'io_block_channels', 'pe_mode', 'use_fp16', 'use_skip_connection', 'share_mod',
              'qk_rms_norm', 'qk_rms_norm_cross')
NOT_IN_INIT = ('mask_emb.weight',)                  # zero-initialized by the model, absent from the OmniPart weights


OMNIPART = 'omnipart/OmniPart/slat_flow_model/model.safetensors'


def resolve_weights(path):
    """A local file as is; otherwise <user>/<repo>/<file in the repo> on Hugging Face, downloaded once into its cache."""
    if os.path.isfile(path):
        return path
    from huggingface_hub import hf_hub_download
    user, repo, filename = path.split('/', 2)
    return hf_hub_download(f'{user}/{repo}', filename)


def model_args_from(base):
    return {k: getattr(base, k) for k in MODEL_KEYS}


def surgery_omnipart(path, margs):
    """OmniPart 9-channel stage-2 state_dict -> PartSLatFlowModel state_dict (8 channels, without NOT_IN_INIT).

    OmniPart's stage-2 model is the same 24-block backbone, finetuned from the TRELLIS SLat flow model, with the same
    part embedding (part_pe (51, 1024), row 0 = the whole-object entry, part_pe_proj):
        backbone, part_pe, part_pe_proj      copied as is (part_pe_proj is learned, so the result is not the
                                             pretrained TRELLIS denoiser)
        input_layer.weight (128, 9) -> (128, 8), out_layer.weight / bias (9, .) -> (8, .)
                                             the 8 latent channels are kept; OmniPart's 9th channel is a voxel tag
        mask_group_emb*                      dropped (OmniPart's mask-group conditioning)
    mask_emb is not in the result: it keeps the model's zero initialization when the trainer loads the file. The model
    arguments are those of the TRELLIS SLat flow model, which OmniPart shares apart from the 9 channels."""
    from safetensors.torch import load_file
    omni = load_file(path)
    tgt = {k: v for k, v in models.PartSLatFlowModel(**margs).state_dict().items() if k not in NOT_IN_INIT}
    in_ch, out_ch = margs['in_channels'], margs['out_channels']
    sd, copied, sliced = {}, [], []
    for k, ref in tgt.items():
        assert k in omni, f"target key {k} missing from OmniPart checkpoint"
        if omni[k].shape == ref.shape:
            sd[k] = omni[k].clone(); copied.append(k)
        elif k == 'input_layer.weight':
            sd[k] = omni[k][:, :in_ch].clone(); sliced.append(k)
        elif k in ('out_layer.weight', 'out_layer.bias'):
            sd[k] = omni[k][:out_ch].clone(); sliced.append(k)
        else:
            raise RuntimeError(f"unexpected shape mismatch {k}: {tuple(omni[k].shape)} vs {tuple(ref.shape)}")
        assert sd[k].shape == ref.shape, k
    dropped = sorted(set(omni) - set(tgt))
    print(f"  copied as is: {len(copied)} tensors (incl. part_pe, part_pe_proj; "
          f"part_pe_proj |w|max = {sd['part_pe_proj.weight'].abs().max():.3f})")
    print(f"  sliced 9->{in_ch}: {sliced}")
    print(f"  dropped (OmniPart only): {dropped}")
    return sd


def random_object(res, n_parts, n_per_part, in_ch, obj_id, gen):
    """One object: n_parts entries in consecutive rows, sharing about half their coordinates."""
    coords, layouts, start = [], [], 0
    shared = torch.randperm(res ** 3, generator=gen)[:n_per_part // 2]
    for _ in range(n_parts):
        own = torch.randperm(res ** 3, generator=gen)[:n_per_part - len(shared)]
        flat = torch.cat([shared, own]).unique()          # unique within the entry
        xyz = torch.stack([flat // res ** 2, (flat // res) % res, flat % res], dim=1).int()
        coords.append(torch.cat([torch.full((len(xyz), 1), obj_id, dtype=torch.int32), xyz], dim=1))
        layouts.append(slice(start, start + len(xyz)))
        start += len(xyz)
    coords = torch.cat(coords)
    return coords, torch.randn(len(coords), in_ch, generator=gen), layouts


def full_masks(n):
    """Full-foreground masks of n entries (the mask tag is zero at initialization, any mask gives the same output)."""
    return torch.ones(n, 518, 518).cuda()


@torch.no_grad()
def verify(base, margs, out_path):
    """Load the result into PartSLatFlowModel (only mask_emb missing), run one object with one entry against the TRELLIS
    denoiser (the difference is reported, it is not zero), and check that a batch of two objects (2 and 3 entries
    sharing coordinates) gives the same output as the objects run one by one, within the drift of the pretrained
    model."""
    model = models.PartSLatFlowModel(**margs)
    res = model.load_state_dict(torch.load(out_path, weights_only=True), strict=False)
    assert sorted(res.missing_keys) == sorted(NOT_IN_INIT) and not res.unexpected_keys, res
    base.cuda().eval()
    model.cuda().eval()
    gen = torch.Generator().manual_seed(0)
    n_tokens = model.cond_prefix_tokens + 37 * 37         # dinov2_vitl14_reg @ 518

    # 1. one object, one entry, against the TRELLIS denoiser (different weights: the gap is reported)
    coords, feats, lay = random_object(base.resolution, 1, 256, base.in_channels, 0, gen)
    x = sp.SparseTensor(coords=coords, feats=feats).cuda()
    t = torch.tensor([500.0]).cuda()
    cond = torch.randn(1, n_tokens, base.cond_channels, generator=gen).cuda()
    diff = (base(x, t, cond).feats - model(x, t, cond, part_layouts=[lay], part_masks=full_masks(1)).feats).abs().max().item()
    print(f"  verify 1: load OK (missing only {list(NOT_IN_INIT)}); max |TRELLIS base - init| = {diff:.3e} "
          f"(non-zero: different weights)")

    # 2. two objects with 2 and 3 entries sharing coordinates: batched == one by one
    objs = [random_object(base.resolution, n, 200, base.in_channels, b, gen) for b, n in enumerate((2, 3))]
    coords = torch.cat([o[0] for o in objs]); feats = torch.cat([o[1] for o in objs])
    layouts = [o[2] for o in objs]
    x = sp.SparseTensor(coords=coords, feats=feats).cuda()
    t = torch.tensor([300.0, 800.0]).cuda()
    cond = torch.randn(2, n_tokens, base.cond_channels, generator=gen).cuda()

    def drift(m, batched, part_model):
        """max |batched - per-object| over both objects."""
        d = 0.0
        for b, (c, f, lay) in enumerate(objs):
            c = c.clone(); c[:, 0] = 0
            xb = sp.SparseTensor(coords=c, feats=f).cuda()
            kw = {'part_layouts': [lay], 'part_masks': full_masks(len(lay))} if part_model else {}
            single = m(xb, t[b:b + 1], cond[b:b + 1], **kw).feats
            d = max(d, (batched[x.layout[b]] - single).abs().max().item())
        return d
    out, body = model(x, t, cond, part_layouts=layouts, part_masks=full_masks(5), return_features=True)
    model_drift = drift(model, out.feats, True)
    base_drift = drift(base, base(x, t, cond).feats, False)
    assert torch.equal(out.coords, x.coords), "output rows do not align with the input"
    assert out.shape[0] == 2 and body.shape[0] == 5, \
        f"expected 2 objects out / 5 entries in body, got {out.shape[0]} / {body.shape[0]}"
    print(f"  verify 2: out {tuple(out.feats.shape)}, body batch entries = {body.shape[0]}")
    print(f"            batched-vs-single drift: model {model_drift:.3e} vs pretrained base {base_drift:.3e}")
    assert model_drift <= 2 * max(base_drift, 1e-3), \
        "the model drifts far more than the pretrained base under batching (cross-object leak?)"
    print("  verify: OK")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--omnipart', default=OMNIPART,
                   help='OmniPart SLat flow weights: a local model.safetensors or <user>/<repo>/<file> on Hugging Face')
    p.add_argument('--pretrained',
                   default='microsoft/TRELLIS-image-large/ckpts/slat_flow_img_dit_L_64l8p2_fp16',
                   help='TRELLIS SLat flow model: source of the model arguments and the reference of --verify')
    p.add_argument('--out', default='ckpts_init/slat_flow_part_init.pt',
                   help='output checkpoint, read by the trainer through the config entry '
                        '"finetune_ckpt": {"denoiser": "<out>"}')
    p.add_argument('--verify', action='store_true',
                   help='check the result against the pretrained model and batched against one-by-one outputs')
    args = p.parse_args()

    base = models.from_pretrained(args.pretrained)
    margs = model_args_from(base)
    omnipart = resolve_weights(args.omnipart)
    print(f"source: OmniPart {omnipart}")
    sd = surgery_omnipart(omnipart, margs)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(sd, args.out)
    print(f"Saved {args.out}")
    if args.verify:
        verify(base, margs, args.out)


if __name__ == '__main__':
    main()
