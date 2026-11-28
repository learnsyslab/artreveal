"""Minimal LoRA (Hu et al. 2021) for nn.Linear layers without the peft dependency (PAct's SLat recipe: r=16, alpha=32,
targets to_qkv / to_q / to_kv / to_out)."""
from typing import Iterable, Dict
import math
import torch
import torch.nn as nn

DEFAULT_TARGETS = ('to_qkv', 'to_q', 'to_kv', 'to_out')


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B (A x), A: (r, in) gaussian(0, 1/r), B: (out, r) zeros -> identity at init.

    State-dict keys: `<name>.base.weight`, `<name>.base.bias`, `<name>.lora_A`, `<name>.lora_B`; `merge_state_dict`
    folds them back into plain `<name>.weight` keys so a checkpoint loads into the unwrapped model.
    """
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.randn(self.r, base.in_features, device=base.weight.device, dtype=base.weight.dtype) / math.sqrt(self.r))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, device=base.weight.device, dtype=base.weight.dtype))
        for p in self.base.parameters():
            p.requires_grad_(False)

    @property
    def weight(self):            # some callers read .weight for shapes / dtype
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        return y + torch.nn.functional.linear(torch.nn.functional.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale

    def merged_weight(self):
        return self.base.weight + (self.lora_B @ self.lora_A).to(self.base.weight.dtype) * self.scale


def apply_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, targets: Iterable[str] = DEFAULT_TARGETS,
               freeze_rest: bool = True, verbose: bool = True) -> int:
    """Wrap every nn.Linear attribute named in `targets` (anywhere in the module tree) with LoRALinear; freeze all other
    parameters when `freeze_rest`. Returns the number of wrapped layers."""
    targets = set(targets)
    if freeze_rest:
        for p in model.parameters():
            p.requires_grad_(False)
    n = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(mod, name, LoRALinear(child, r, alpha)); n += 1
    if verbose:
        tr = sum(p.numel() for p in model.parameters() if p.requires_grad); tot = sum(p.numel() for p in model.parameters())
        print(f'[lora] wrapped {n} linear layers (r={r}, alpha={alpha}, targets={sorted(targets)}); trainable {tr / 1e6:.2f}M of {tot / 1e6:.1f}M params ({100 * tr / max(tot, 1):.2f}%)')
    return n


def merge_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Fold LoRA adapters into plain Linear weights: {x.base.weight, x.base.bias, x.lora_A, x.lora_B} -> {x.weight, x.bias}.
    A state dict without adapters is returned unchanged."""
    if not any(k.endswith('.lora_A') for k in sd):
        return sd
    out = {}
    prefixes = {k[:-len('.lora_A')] for k in sd if k.endswith('.lora_A')}
    for k, v in sd.items():
        if k.endswith('.lora_A') or k.endswith('.lora_B'):
            continue
        for p in prefixes:
            if k.startswith(p + '.base.'):
                k = p + '.' + k[len(p + '.base.'):]
                break
        out[k] = v
    for p in prefixes:
        A, B = sd[p + '.lora_A'].float(), sd[p + '.lora_B'].float()
        r = A.shape[0]
        # alpha is not stored; PAct / our default alpha = 2 r -> scale 2. Store alpha per layer if this ever changes.
        out[p + '.weight'] = (out[p + '.weight'].float() + (B @ A) * (32.0 / r)).to(sd[p + '.base.weight'].dtype)
    return out


def has_lora(sd: Dict[str, torch.Tensor]) -> bool:
    return any(k.endswith('.lora_A') for k in sd)
