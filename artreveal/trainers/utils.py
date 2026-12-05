import torch
import torch.nn as nn


# FP16 utils
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

def make_master_params(model_params):
    """
    Copy model parameters into a inflated tensor of full-precision parameters.
    """
    master_params = _flatten_dense_tensors(
        [param.detach().float() for param in model_params]
    )
    master_params = nn.Parameter(master_params)
    master_params.requires_grad = True
    return [master_params]


def unflatten_master_params(model_params, master_params):
    """
    Unflatten the master parameters to look like model_params.
    """
    return _unflatten_dense_tensors(master_params[0].detach(), model_params)


def model_params_to_master_params(model_params, master_params):
    """
    Copy the model parameter data into the master parameters.
    """
    master_params[0].detach().copy_(
        _flatten_dense_tensors([param.detach().float() for param in model_params])
    )


def master_params_to_model_params(model_params, master_params):
    """
    Copy the master parameter data back into the model parameters.
    """
    for param, master_param in zip(
        model_params, _unflatten_dense_tensors(master_params[0].detach(), model_params)
    ):
        param.detach().copy_(master_param)


def model_grads_to_master_grads(model_params, master_params):
    """
    Copy the gradients from the model parameters into the master parameters
    from make_master_params().
    """
    master_params[0].grad = _flatten_dense_tensors(
        [param.grad.data.detach().float() for param in model_params]
    )
    

def zero_grad(model_params):
    for param in model_params:
       if param.grad is not None:
            if param.grad.grad_fn is not None:
                param.grad.detach_()
            else:
                param.grad.requires_grad_(False)
            param.grad.zero_()
            

def tolerant_state_dict(model, ckpt, name='model', verbose=True):
    """
    Make `ckpt` loadable into `model` when the architecture differs slightly: keys missing from the checkpoint or with
    a different shape keep the model's initialization (or the value of `model.adapt_legacy_param` when the model can
    widen the tensor), unexpected keys are dropped.

    Returns:
        (fixed_ckpt, reset_names, old_numel): reset_names are the parameter / buffer names that did not come from the
        checkpoint unchanged, old_numel[name] the element count the name had in the checkpoint (0 if absent); the
        optimizer state remap needs both. Every deviation is printed when `verbose`.
    """
    sd = model.state_dict()
    fixed, reset, old_numel = {}, [], {}
    for k, v in sd.items():
        if k not in ckpt:
            if verbose: print(f'Warning: [{name}] {k} not in checkpoint -> fresh init')
            fixed[k] = v; reset.append(k); old_numel[k] = 0
        elif tuple(ckpt[k].shape) != tuple(v.shape):
            old_numel[k] = ckpt[k].numel()
            adapted = model.adapt_legacy_param(k, ckpt[k], v) if hasattr(model, 'adapt_legacy_param') else None
            if adapted is not None:
                if verbose: print(f'Note: [{name}] {k} widened {tuple(ckpt[k].shape)} -> {tuple(v.shape)}')
                fixed[k] = adapted
            else:
                if verbose: print(f'Warning: [{name}] {k} shape {tuple(ckpt[k].shape)} in checkpoint vs {tuple(v.shape)} in model -> fresh init')
                fixed[k] = v
            reset.append(k)
        else:
            fixed[k] = ckpt[k]; old_numel[k] = v.numel()
    for k in ckpt:
        if k not in sd and verbose:
            print(f'Warning: [{name}] {k} in checkpoint but not in model -> dropped')
    return fixed, reset, old_numel


def remap_flat_adam_state(state, old_numels, new_numels):
    """
    Adam moments of one flattened master parameter (fp16_mode inflat_all) after some parameters changed size.
    `old_numels` / `new_numels`: element counts per parameter in flattening order (old 0 = the parameter did not
    exist). Segments whose size is unchanged keep their moments; changed ones start at zero, which is the state Adam
    gives a new parameter. Returns the new state dict, or None if the old segments do not add up to the stored moment
    length (the caller then drops the optimizer state).
    """
    out = dict(state)
    for key in ('exp_avg', 'exp_avg_sq'):
        if key not in state: continue
        old = state[key]
        if old.numel() != sum(old_numels): return None
        pieces, off = [], 0
        for o, n in zip(old_numels, new_numels):
            seg = old[off:off + o]; off += o
            pieces.append(seg if o == n else torch.zeros(n, dtype=old.dtype, device=old.device))
        out[key] = torch.cat(pieces)
    return out
