"""Initialization checkpoint of the phase-1 SS denoiser (PartSSFlowModel) from the pretrained TRELLIS SS flow model.

    python dataset_toolkits/make_ss_flow_init.py --out ckpts_init/ss_flow_part_init.pt --verify
"""
import os
import sys
import argparse

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from artreveal import models  # noqa: E402


def verify(base, out_path):
    """With one part per object the initialized model reproduces the pretrained denoiser (random inputs, random masks);
    the masks have no effect on a multi-part object; assembly conditioning is refused."""
    part = models.PartSSFlowModel(
        resolution=base.resolution,
        in_channels=base.in_channels,
        model_channels=base.model_channels,
        cond_channels=base.cond_channels,
        out_channels=base.out_channels,
        num_blocks=base.num_blocks,
        num_heads=base.num_heads,
        mlp_ratio=base.mlp_ratio,
        patch_size=base.patch_size,
        pe_mode=base.pe_mode,
        use_fp16=base.use_fp16,
        share_mod=base.share_mod,
        qk_rms_norm=base.qk_rms_norm,
        qk_rms_norm_cross=base.qk_rms_norm_cross,
    )
    part.load_state_dict(torch.load(out_path, weights_only=True))
    base.cuda().eval()
    part.cuda().eval()

    torch.manual_seed(0)
    B, R, C = 2, base.resolution, base.in_channels
    n_tokens = part.cond_prefix_tokens + 37 * 37  # dinov2_vitl14_reg @ 518
    t = torch.rand(B).cuda() * 1000
    cond = torch.randn(B, n_tokens, base.cond_channels).cuda()
    with torch.no_grad():
        # 1. one part per object: the pretrained denoiser, whatever the mask
        x = torch.randn(B, C, R, R, R).cuda()
        mask = (torch.rand(B, 518, 518) > 0.5).float().cuda()
        diff = (base(x, t, cond) - part(x, t, cond, part_mask=mask, num_parts=1)).abs().max().item()
        print(f"  verify 1: max |base - part| = {diff:.3e} (1 part per object, random masks)")
        assert diff < 1e-3, "the initialized model does not reproduce the pretrained one"
        # 2. three parts per object: the zero mask embedding leaves the output unchanged
        K = 3
        x = torch.randn(B * K, C, R, R, R).cuda()
        mask = (torch.rand(B * K, 518, 518) > 0.5).float().cuda()
        diff = (part(x, t, cond, num_parts=K) - part(x, t, cond, part_mask=mask, num_parts=K)).abs().max().item()
        print(f"  verify 2: max |no mask - random masks| = {diff:.3e} ({K} parts per object)")
        assert diff == 0.0, "the mask embedding is not a no-op at initialization"
    # 3. the model refuses assembly conditioning instead of ignoring it
    try:
        part(x, t, cond, part_mask=mask, num_parts=K, z_assembly=torch.randn_like(x))
    except ValueError as e:
        print(f"  verify 3: z_assembly rejected ({str(e)[:60]})")
    else:
        raise AssertionError("z_assembly was accepted; the model must reject it")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pretrained',
                        default='microsoft/TRELLIS-image-large/ckpts/ss_flow_img_dit_L_16l8_fp16',
                        help='pretrained TRELLIS SS flow model')
    parser.add_argument('--out', default='ckpts_init/ss_flow_part_init.pt',
                        help='output checkpoint, read by the trainer through the config entry '
                             '"finetune_ckpt": {"denoiser": "<out>"}')
    parser.add_argument('--verify', action='store_true',
                        help='check the initialized model against the pretrained one on random inputs')
    args = parser.parse_args()

    base = models.from_pretrained(args.pretrained)
    sd = base.state_dict()
    assert 'mask_emb.weight' not in sd, \
        "the pretrained checkpoint already has mask_emb; expected the single-object denoiser"
    # The only added parameter is the part-mask embedding mask_emb.weight (2, cond_channels), zeros, so the mask tag is
    # a no-op at initialization. The input layer is unchanged (the model takes no assembly conditioning).
    w = sd['input_layer.weight']
    sd['mask_emb.weight'] = torch.zeros(2, base.cond_channels, dtype=w.dtype)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(sd, args.out)
    print(f"wrote {args.out}")
    print(f"  input_layer.weight: {tuple(w.shape)} unchanged (in_channels {base.in_channels})")
    print(f"  mask_emb.weight: (2, {base.cond_channels}) zeros")
    if args.verify:
        verify(base, args.out)


if __name__ == '__main__':
    main()
