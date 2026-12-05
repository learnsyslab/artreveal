import os
import re
import copy
import glob
import errno
import atexit
import shutil
import threading
from functools import partial
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np

from .utils import *
from .base import Trainer
from ..utils.general_utils import *
from ..utils.dist_utils import *
from ..utils import grad_clip_utils, elastic_utils


class BasicTrainer(Trainer):
    """
    Trainer for basic training loop.
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint per model name. Tensors missing from it keep their initialization,
            narrower ones are widened by the model's `adapt_legacy_param` when it has one (see utils.tolerant_state_dict).
        prefetch_data (bool): Prefetch the next batch to the GPU.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.
        ckpt_keep_last (int): Keep the newest ckpt_keep_last checkpoint steps (0 = keep all) ...
        ckpt_milestone (int): ... plus every step that is a multiple of ckpt_milestone.

    Environment:
        CKPT_STAGE_DIR: write checkpoints to this (fast, local) directory first and move them to output_dir on a
            background thread, so a slow shared file system never stalls training.
        CKPT_STAGE_KEEP: staged checkpoint steps kept in CKPT_STAGE_DIR (default 1).
    """

    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Models:')
        for name, model in self.models.items():
            lines.append(f'    - {name}: {model.__class__.__name__}')
        lines.append(f'  - Dataset: {indent(str(self.dataset), 2)}')
        lines.append(f'  - Dataloader:')
        lines.append(f'    - Sampler: {self.dataloader.sampler.__class__.__name__}')
        lines.append(f'    - Num workers: {self.dataloader.num_workers}')
        lines.append(f'  - Number of steps: {self.max_steps}')
        lines.append(f'  - Number of GPUs: {self.world_size}')
        lines.append(f'  - Batch size: {self.batch_size}')
        lines.append(f'  - Batch size per GPU: {self.batch_size_per_gpu}')
        lines.append(f'  - Batch split: {self.batch_split}')
        lines.append(f'  - Optimizer: {self.optimizer.__class__.__name__}')
        lines.append(f'  - Learning rate: {self.optimizer.param_groups[0]["lr"]}')
        if self.lr_scheduler_config is not None:
            lines.append(f'  - LR scheduler: {self.lr_scheduler.__class__.__name__}')
        if self.elastic_controller_config is not None:
            lines.append(f'  - Elastic memory: {indent(str(self.elastic_controller), 2)}')
        if self.grad_clip is not None:
            lines.append(f'  - Gradient clip: {indent(str(self.grad_clip), 2)}')
        lines.append(f'  - EMA rate: {self.ema_rate}')
        lines.append(f'  - FP16 mode: {self.fp16_mode}')
        return '\n'.join(lines)
            
    def init_models_and_more(self, **kwargs):
        """
        Initialize models and more.
        """
        if self.world_size > 1:
            # Prepare distributed data parallel. A model without trainable parameters cannot be wrapped by DDP.
            self.training_models = {
                name: (
                    DDP(
                        model,
                        device_ids=[self.local_rank],
                        output_device=self.local_rank,
                        bucket_cap_mb=128,
                        find_unused_parameters=False
                    )
                    if any(p.requires_grad for p in model.parameters()) else model
                )
                for name, model in self.models.items()
            }
        else:
            self.training_models = self.models

        # Build master params
        self.model_params = sum(
            [[p for p in model.parameters() if p.requires_grad] for model in self.models.values()]
        , [])
        if self.fp16_mode == 'amp':
            self.master_params = self.model_params
            self.scaler = torch.GradScaler() if self.fp16_mode == 'amp' else None
        elif self.fp16_mode == 'inflat_all':
            self.master_params = make_master_params(self.model_params)
            self.fp16_scale_growth = self.fp16_scale_growth
            self.log_scale = 20.0
        elif self.fp16_mode is None:
            self.master_params = self.model_params
        else:
            raise NotImplementedError(f'FP16 mode {self.fp16_mode} is not implemented.')

        # Build EMA params
        if self.is_master:
            self.ema_params = [copy.deepcopy(self.master_params) for _ in self.ema_rate]

        # Initialize optimizer
        if hasattr(torch.optim, self.optimizer_config['name']):
            self.optimizer = getattr(torch.optim, self.optimizer_config['name'])(self.master_params, **self.optimizer_config['args'])
        else:
            self.optimizer = globals()[self.optimizer_config['name']](self.master_params, **self.optimizer_config['args'])
        
        # Initalize learning rate scheduler
        if self.lr_scheduler_config is not None:
            if hasattr(torch.optim.lr_scheduler, self.lr_scheduler_config['name']):
                self.lr_scheduler = getattr(torch.optim.lr_scheduler, self.lr_scheduler_config['name'])(self.optimizer, **self.lr_scheduler_config['args'])
            else:
                self.lr_scheduler = globals()[self.lr_scheduler_config['name']](self.optimizer, **self.lr_scheduler_config['args'])

        # Initialize elastic memory controller
        if self.elastic_controller_config is not None:
            assert any([isinstance(model, (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin)) for model in self.models.values()]), \
                'No elastic module found in models, please inherit from ElasticModule or ElasticModuleMixin'
            self.elastic_controller = getattr(elastic_utils, self.elastic_controller_config['name'])(**self.elastic_controller_config['args'])
            for model in self.models.values():
                if isinstance(model, (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin)):
                    model.register_memory_controller(self.elastic_controller)

        # Initialize gradient clipper
        if self.grad_clip is not None:
            if isinstance(self.grad_clip, (float, int)):
                self.grad_clip = float(self.grad_clip)
            else:
                self.grad_clip = getattr(grad_clip_utils, self.grad_clip['name'])(**self.grad_clip['args'])

    def _master_params_to_state_dicts(self, master_params):
        """
        Convert master params to dict of state_dicts.
        """
        if self.fp16_mode == 'inflat_all':
            master_params = unflatten_master_params(self.model_params, master_params)
        state_dicts = {name: model.state_dict() for name, model in self.models.items()}
        master_params_names = sum(
            [[(name, n) for n, p in model.named_parameters() if p.requires_grad] for name, model in self.models.items()]
        , [])
        for i, (model_name, param_name) in enumerate(master_params_names):
            state_dicts[model_name][param_name] = master_params[i]
        return state_dicts

    def _state_dicts_to_master_params(self, master_params, state_dicts):
        """
        Convert a state_dict to master params.
        """
        master_params_names = sum(
            [[(name, n) for n, p in model.named_parameters() if p.requires_grad] for name, model in self.models.items()]
        , [])
        params = [state_dicts[name][param_name] for name, param_name in master_params_names]
        if self.fp16_mode == 'inflat_all':
            model_params_to_master_params(params, master_params)
        else:
            for i, param in enumerate(params):
                master_params[i].data.copy_(param.data)

    def _load_optimizer_state(self, opt_state, reset, old_numel):
        """
        optimizer.load_state_dict, remapping the Adam moments of the parameters tolerant_state_dict did not take from
        the checkpoint. inflat_all: one flat master parameter, so the moment vectors are re-laid-out with zero segments
        for those parameters. Otherwise their per-parameter state entries are dropped. If the remap is impossible the
        optimizer starts fresh with a warning.
        """
        names = sum([[(name, n) for n, p in model.named_parameters() if p.requires_grad] for name, model in self.models.items()], [])
        reset_idx = [i for i, (name, n) in enumerate(names) if n in set(reset.get(name, []))]
        if reset_idx:
            opt_state = copy.deepcopy(opt_state)
            if self.fp16_mode == 'inflat_all':
                new_numels = [dict(self.models[name].named_parameters())[n].numel() for name, n in names]
                old_numels = [old_numel[name].get(n, 0) for name, n in names]
                st = opt_state['state'].get(0)
                remapped = remap_flat_adam_state(st, old_numels, new_numels) if st is not None else None
                if remapped is None:
                    if self.is_master: print('Warning: optimizer state incompatible with the reset parameters; optimizer starts fresh.')
                    opt_state['state'] = {}
                else:
                    opt_state['state'][0] = remapped
            else:
                for i in reset_idx:
                    opt_state['state'].pop(i, None)
            if self.is_master:
                print(f'Note: Adam moments reset for {len(reset_idx)} parameter(s): ' + ', '.join(f'{names[i][0]}.{names[i][1]}' for i in reset_idx))
        try:
            self.optimizer.load_state_dict(opt_state)
        except (ValueError, RuntimeError) as e:
            if self.is_master: print(f'Warning: could not load the optimizer state ({e}); optimizer starts fresh.')

    def load(self, load_dir, step=0):
        """
        Load a checkpoint.
        Should be called by all processes.
        """
        if self.is_master:
            print(f'\nLoading checkpoint from step {step}...', end='')
            
        # Tolerant of small architecture changes between the checkpoint and the config: mismatched tensors keep their
        # initialization with a printed warning, and the optimizer moments of exactly those parameters are reset
        # (_load_optimizer_state).
        model_ckpts, reset, old_numel = {}, {}, {}
        for name, model in self.models.items():
            model_ckpt = torch.load(read_file_dist(os.path.join(load_dir, 'ckpts', f'{name}_step{step:07d}.pt')), map_location=self.device, weights_only=True)
            model_ckpt, reset[name], old_numel[name] = tolerant_state_dict(model, model_ckpt, name, verbose=self.is_master)
            model_ckpts[name] = model_ckpt
            model.load_state_dict(model_ckpt)
            if self.fp16_mode == 'inflat_all':
                model.convert_to_fp16()
        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        del model_ckpts

        if self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = {}
                for name, model in self.models.items():
                    ema_ckpt = torch.load(os.path.join(load_dir, 'ckpts', f'{name}_ema{ema_rate}_step{step:07d}.pt'), map_location=self.device, weights_only=True)
                    ema_ckpts[name] = tolerant_state_dict(model, ema_ckpt, f'{name}_ema{ema_rate}', verbose=False)[0]
                self._state_dicts_to_master_params(self.ema_params[i], ema_ckpts)
                del ema_ckpts
        
        misc_ckpt = torch.load(read_file_dist(os.path.join(load_dir, 'ckpts', f'misc_step{step:07d}.pt')), map_location=torch.device('cpu'), weights_only=False)
        self._load_optimizer_state(misc_ckpt['optimizer'], reset, old_numel)
        self.step = misc_ckpt['step']
        self.data_sampler.load_state_dict(misc_ckpt['data_sampler'])
        if self.fp16_mode == 'amp':
            self.scaler.load_state_dict(misc_ckpt['scaler'])
        elif self.fp16_mode == 'inflat_all':
            self.log_scale = misc_ckpt['log_scale']
        if self.lr_scheduler_config is not None:
            self.lr_scheduler.load_state_dict(misc_ckpt['lr_scheduler'])
        if self.elastic_controller_config is not None:
            # a checkpoint of a run without the elastic block resumes with the controller starting from its own ramp
            if 'elastic_controller' in misc_ckpt:
                self.elastic_controller.load_state_dict(misc_ckpt['elastic_controller'])
            elif self.is_master:
                print("Warning: no 'elastic_controller' in the checkpoint; the memory controller starts from scratch.")
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            self.grad_clip.load_state_dict(misc_ckpt['grad_clip'])
        del misc_ckpt

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print(' Done.')

        if self.world_size > 1:
            self.check_ddp()

    @staticmethod
    def _flush_ckpts(pending):
        """
        Move staged checkpoints from the stage directory to output_dir/ckpts, in order (models, EMA, misc last). Runs on
        a daemon thread so a slow write cannot block the training loop. Each move is a copy to a `.partial` sidecar
        followed by an atomic same-file-system `os.replace`, so ckpts/ only ever holds complete files; an interrupted
        flush leaves a step without its `misc_*.pt`, which resume does not pick.
        """
        for tmp, final in pending:
            try:
                shutil.move(tmp, final + '.partial')
                os.replace(final + '.partial', final)
            except Exception as e:
                print(f'\n[ckpt] flush failed for {os.path.basename(final)}: {e}')
                try:
                    os.remove(final + '.partial')  # don't leave junk on the durable store
                except OSError:
                    pass
                return

    @staticmethod
    def _prune_stage(stage, keep):
        """
        Bound the stage directory: delete all but the newest `keep` staged step groups (models + EMA + misc of one
        step). A flush that never completes never deletes its source, so without this the stage directory fills up.
        Deleting a file a running flush still copies is safe (an unlinked open file stays readable).
        """
        pat = re.compile(r'_step(\d+)\.pt(\.partial)?$')
        groups = {}
        for f in glob.glob(os.path.join(stage, '*_step*.pt*')):
            m = pat.search(f)
            if m:
                groups.setdefault(int(m.group(1)), []).append(f)
        stale = sorted(groups)[:-keep] if keep > 0 else sorted(groups)
        for step in stale:
            for f in groups[step]:
                try:
                    os.remove(f)
                except OSError:
                    pass

    def _prune_durable(self, ckpt_dir):
        """
        Delete old step groups from output_dir/ckpts: keep the newest ckpt_keep_last groups (the current step not
        counted) and every milestone step. Only complete '.pt' files are considered; '.partial' sidecars are left alone.
        """
        if self.ckpt_keep_last <= 0:
            return
        pat = re.compile(r'_step(\d+)\.pt$')
        groups = {}
        for f in glob.glob(os.path.join(ckpt_dir, '*_step*.pt')):
            m = pat.search(f)
            if m and int(m.group(1)) != self.step:
                groups.setdefault(int(m.group(1)), []).append(f)
        steps = sorted(groups)
        protect = set(steps[-self.ckpt_keep_last:]) | {st for st in steps if self.ckpt_milestone > 0 and st % self.ckpt_milestone == 0}
        removed = 0
        for st in steps:
            if st in protect:
                continue
            for f in groups[st]:
                try:
                    os.remove(f); removed += 1
                except OSError:
                    pass
        if removed:
            print(f'\n[ckpt] pruned {removed} files of steps {[st for st in steps if st not in protect]} (keep last {self.ckpt_keep_last} + every {self.ckpt_milestone})')

    def save(self):
        """
        Save a checkpoint.
        Should be called only by the rank 0 process.

        If ``CKPT_STAGE_DIR`` is set, checkpoints are first written there and then moved to ``output_dir`` on a
        background daemon thread. Unset: written straight to ``output_dir``.
        """
        assert self.is_master, 'save() should be called only by the rank 0 process.'
        stage = os.environ.get('CKPT_STAGE_DIR')
        ckpt_dir = os.path.join(self.output_dir, 'ckpts')
        if stage:
            os.makedirs(stage, exist_ok=True)
            # prune before writing, so the stage never holds more than CKPT_STAGE_KEEP groups including this one
            keep = int(os.environ.get('CKPT_STAGE_KEEP', '1'))
            self._prune_stage(stage, keep - 1)
        os.makedirs(ckpt_dir, exist_ok=True)
        self._prune_durable(ckpt_dir)
        print(f'\nSaving checkpoint at step {self.step}...', end='')

        pending = []  # (staged_tmp, final_path), in durable-write order (misc last)

        def compact(state_dict):
            # In inflat_all mode the per-parameter tensors are views into the one flat master buffer shared by all
            # models, and torch.save writes a view's whole storage. Give each such tensor its own (CPU) storage, so a
            # small model is not saved as a copy of the whole buffer. Loading is unaffected.
            return {k: (v.detach().to('cpu', copy=True) if v.untyped_storage().nbytes() > 2 * v.numel() * v.element_size() else v)
                    for k, v in state_dict.items()}

        def emit(ckpt, fname):
            final = os.path.join(ckpt_dir, fname)
            if stage:
                tmp = os.path.join(stage, fname)
                torch.save(ckpt, tmp)
                pending.append((tmp, final))
            else:
                torch.save(ckpt, final)

        try:
            model_ckpts = self._master_params_to_state_dicts(self.master_params)
            for name, model_ckpt in model_ckpts.items():
                emit(compact(model_ckpt), f'{name}_step{self.step:07d}.pt')

            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = self._master_params_to_state_dicts(self.ema_params[i])
                for name, ema_ckpt in ema_ckpts.items():
                    emit(compact(ema_ckpt), f'{name}_ema{ema_rate}_step{self.step:07d}.pt')

            misc_ckpt = {
                'optimizer': self.optimizer.state_dict(),
                'step': self.step,
                'data_sampler': self.data_sampler.state_dict(),
            }
            if self.fp16_mode == 'amp':
                misc_ckpt['scaler'] = self.scaler.state_dict()
            elif self.fp16_mode == 'inflat_all':
                misc_ckpt['log_scale'] = self.log_scale
            if self.lr_scheduler_config is not None:
                misc_ckpt['lr_scheduler'] = self.lr_scheduler.state_dict()
            if self.elastic_controller_config is not None:
                misc_ckpt['elastic_controller'] = self.elastic_controller.state_dict()
            if self.grad_clip is not None and not isinstance(self.grad_clip, float):
                misc_ckpt['grad_clip'] = self.grad_clip.state_dict()
            emit(misc_ckpt, f'misc_step{self.step:07d}.pt')  # last: its presence marks a complete step for resume
        except OSError as e:
            # Stage full: typically a previous flush has not finished and still holds its (already unlinked) files.
            # Skip this checkpoint instead of failing the run; the next interval tries again.
            if stage and e.errno == errno.ENOSPC:
                free = shutil.disk_usage(stage).free
                print(f' SKIPPED: {stage} out of space ({free / 2**30:.1f} GiB free); a previous '
                      f'flush is likely still running. Retrying at the next interval.')
                for f in glob.glob(os.path.join(stage, f'*_step{self.step:07d}.pt*')):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
                return
            raise

        if stage:
            if not hasattr(self, '_flush_threads'):
                self._flush_threads = []
                # on exit, wait (bounded) for the running flushes, so the final checkpoint is not lost with the daemon
                # thread
                atexit.register(lambda: [t.join(timeout=180) for t in self._flush_threads])
            self._flush_threads = [t for t in self._flush_threads if t.is_alive()]
            t = threading.Thread(target=self._flush_ckpts, args=(pending,), daemon=True)
            t.start()
            self._flush_threads.append(t)
            print(' Done (staged, flushing in background).')
        else:
            print(' Done.')

    @torch.no_grad()
    def reset_ema(self):
        """Set every EMA copy to the current (master) weights."""
        if self.is_master:
            for i in range(len(self.ema_params)):
                for e, m in zip(self.ema_params[i], self.master_params):
                    e.copy_(m.detach())
            print(f'EMA reset to the current weights (step {getattr(self, "step", 0)}).')

    def finetune_from(self, finetune_ckpt):
        """
        Finetune from a checkpoint.
        Should be called by all processes.
        """
        if self.is_master:
            print('\nFinetuning from:')
            for name, path in finetune_ckpt.items():
                print(f'  - {name}: {path}')
        
        model_ckpts = {}
        for name, model in self.models.items():
            model_state_dict = model.state_dict()
            if name in finetune_ckpt:
                model_ckpt = torch.load(read_file_dist(finetune_ckpt[name]), map_location=self.device, weights_only=True)
                # keys missing from the checkpoint (parameters new in this model, e.g. a zero-initialized embedding) keep
                # their initialization, unexpected keys are dropped, narrower tensors are widened by adapt_legacy_param
                model_ckpt, _, _ = tolerant_state_dict(model, model_ckpt, name, verbose=self.is_master)
                model_ckpts[name] = model_ckpt
                model.load_state_dict(model_ckpt)
                if self.fp16_mode == 'inflat_all':
                    model.convert_to_fp16()
            else:
                if self.is_master:
                    print(f'Warning: {name} not found in finetune_ckpt, skipped.')
                model_ckpts[name] = model_state_dict
        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        # the EMA copies were made in init_models_and_more from the freshly constructed model: start them at the
        # finetune weights
        self.reset_ema()
        del model_ckpts

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print('Done.')

        if self.world_size > 1:
            self.check_ddp()

    def update_ema(self):
        """
        Update exponential moving average.
        Should only be called by the rank 0 process.
        """
        assert self.is_master, 'update_ema() should be called only by the rank 0 process.'
        for i, ema_rate in enumerate(self.ema_rate):
            for master_param, ema_param in zip(self.master_params, self.ema_params[i]):
                ema_param.detach().mul_(ema_rate).add_(master_param, alpha=1.0 - ema_rate)

    def check_ddp(self):
        """
        Check if DDP is working properly.
        Should be called by all process.
        """
        if self.is_master:
            print('\nPerforming DDP check...')

        if self.is_master:
            print('Checking if parameters are consistent across processes...')
        dist.barrier()
        try:
            for p in self.master_params:
                # split to avoid OOM
                for i in range(0, p.numel(), 10000000):
                    sub_size = min(10000000, p.numel() - i)
                    sub_p = p.detach().view(-1)[i:i+sub_size]
                    # gather from all processes
                    sub_p_gather = [torch.empty_like(sub_p) for _ in range(self.world_size)]
                    dist.all_gather(sub_p_gather, sub_p)
                    # check if equal
                    assert all([torch.equal(sub_p, sub_p_gather[i]) for i in range(self.world_size)]), 'parameters are not consistent across processes'
        except AssertionError as e:
            if self.is_master:
                print(f'\n\033[91mError: {e}\033[0m')
                print('DDP check failed.')
            raise e

        dist.barrier()
        if self.is_master:
            print('Done.')

    def run_step(self, data_list):
        """
        Run a training step.
        """
        step_log = {'loss': {}, 'status': {}}
        amp_context = partial(torch.autocast, device_type='cuda') if self.fp16_mode == 'amp' else nullcontext
        elastic_controller_context = self.elastic_controller.record if self.elastic_controller_config is not None else nullcontext

        # Train
        losses = []
        statuses = []
        elastic_controller_logs = []
        zero_grad(self.model_params)
        for i, mb_data in enumerate(data_list):
            ## sync at the end of each batch split
            sync_contexts = ([m.no_sync for m in self.training_models.values() if hasattr(m, 'no_sync')] or [nullcontext]) if i != len(data_list) - 1 and self.world_size > 1 else [nullcontext]
            with nested_contexts(*sync_contexts), elastic_controller_context():
                with amp_context():
                    loss, status = self.training_losses(**mb_data)
                    l = loss['loss'] / len(data_list)
                ## backward
                if self.fp16_mode == 'amp':
                    self.scaler.scale(l).backward()
                elif self.fp16_mode == 'inflat_all':
                    scaled_l = l * (2 ** self.log_scale)
                    scaled_l.backward()
                else:
                    l.backward()
            ## log
            losses.append(dict_foreach(loss, lambda x: x.item() if isinstance(x, torch.Tensor) else x))
            statuses.append(dict_foreach(status, lambda x: x.item() if isinstance(x, torch.Tensor) else x))
            if self.elastic_controller_config is not None:
                elastic_controller_logs.append(self.elastic_controller.log())
        ## gradient clip
        if self.grad_clip is not None:
            if self.fp16_mode == 'amp':
                self.scaler.unscale_(self.optimizer)
            elif self.fp16_mode == 'inflat_all':
                model_grads_to_master_grads(self.model_params, self.master_params)
                self.master_params[0].grad.mul_(1.0 / (2 ** self.log_scale))
            if isinstance(self.grad_clip, float):
                grad_norm = torch.nn.utils.clip_grad_norm_(self.master_params, self.grad_clip)
            else:
                grad_norm = self.grad_clip(self.master_params)
            if torch.isfinite(grad_norm):
                statuses[-1]['grad_norm'] = grad_norm.item()
        ## step
        if self.fp16_mode == 'amp':
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif self.fp16_mode == 'inflat_all':
            if not any(not p.grad.isfinite().all() for p in self.model_params):
                if self.grad_clip is None:
                    model_grads_to_master_grads(self.model_params, self.master_params)
                    self.master_params[0].grad.mul_(1.0 / (2 ** self.log_scale))
                self.optimizer.step()
                master_params_to_model_params(self.model_params, self.master_params)
                self.log_scale += self.fp16_scale_growth
            else:
                self.log_scale -= 1
        else:
            if not any(not p.grad.isfinite().all() for p in self.model_params):
                self.optimizer.step()
            else:
                print('\n\033[93mWarning: NaN detected in gradients. Skipping update.\033[0m') 
        ## adjust learning rate
        if self.lr_scheduler_config is not None:
            statuses[-1]['lr'] = self.lr_scheduler.get_last_lr()[0]
            self.lr_scheduler.step()

        # Logs
        step_log['loss'] = dict_reduce(losses, lambda x: np.mean(x))
        step_log['status'] = dict_reduce(statuses, lambda x: np.mean(x), special_func={'min': lambda x: np.min(x), 'max': lambda x: np.max(x)})
        if self.elastic_controller_config is not None:
            step_log['elastic'] = dict_reduce(elastic_controller_logs, lambda x: np.mean(x))
        if self.grad_clip is not None:
            step_log['grad_clip'] = self.grad_clip if isinstance(self.grad_clip, float) else self.grad_clip.log()

        # Update exponential moving average
        if self.is_master:
            self.update_ema()

        return step_log
