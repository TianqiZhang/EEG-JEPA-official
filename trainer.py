import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

try:
    import swanlab
except Exception:
    swanlab = None

from models.eeg_jepa import compute_structured_latent_loss, indices_to_binary_mask


class EEGJEPATrainer:
    def __init__(self, params, data_loader, model):
        self.params = params
        self.data_loader = data_loader
        self.distributed = bool(getattr(params, 'distributed', False))
        self.rank = int(getattr(params, 'rank', 0))
        self.local_rank = int(getattr(params, 'local_rank', params.cuda))
        self.world_size = int(getattr(params, 'world_size', 1))
        self.is_main = (not self.distributed) or self.rank == 0

        if torch.cuda.is_available():
            device_index = self.local_rank if self.distributed else params.cuda
            torch.cuda.set_device(device_index)
            self.device = torch.device(f'cuda:{device_index}')
        else:
            self.device = torch.device('cpu')

        self.model = model.to(self.device)
        if self.distributed:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank] if self.device.type == 'cuda' else None,
                output_device=self.local_rank if self.device.type == 'cuda' else None,
                find_unused_parameters=False,
            )
        elif getattr(params, 'parallel', False):
            device_ids = list(range(torch.cuda.device_count()))
            self.model = torch.nn.DataParallel(self.model, device_ids=device_ids)

        self.ch_num = params.ch_num
        self.seq_len = params.seq_len
        self.data_length = len(data_loader)
        schedule_epochs = (
            params.epochs
            if getattr(params, 'schedule_epochs', None) is None
            else int(params.schedule_epochs)
        )
        self.total_steps = max(1, schedule_epochs * self.data_length)
        self.global_step = 0
        self.start_epoch = 0
        self.best_loss = float('inf')
        self.target_depths = self._parse_target_depths(params)
        self.layer_metric_names = [
            *(f'L{depth}' for depth in self.target_depths),
            'final',
        ]

        trainable_params = (
            list(self._unwrap(self.model).context_encoder.parameters()) +
            list(self._unwrap(self.model).fusion_mlp.parameters()) +
            list(self._unwrap(self.model).predictor.parameters())
        )
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=params.lr,
            weight_decay=params.weight_decay,
        )
        self.optimizer_scheduler = self._build_lr_scheduler(params)

        self.writer = None
        self.swanlab_run = None
        if self.is_main:
            os.makedirs(self.params.model_dir, exist_ok=True)
            self.metrics_step_path = Path(self.params.model_dir) / 'metrics_step.csv'
            self.metrics_epoch_path = Path(self.params.model_dir) / 'metrics_epoch.csv'
            self._init_metrics_files()
            if SummaryWriter is not None:
                self.writer = SummaryWriter(log_dir=str(Path(self.params.model_dir) / 'tensorboard'))
            self._write_run_snapshot()
            self._init_swanlab()

        if getattr(params, 'resume', None):
            self._load_checkpoint(params.resume)

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, 'module') else model

    @staticmethod
    def _parse_target_depths(params):
        try:
            value = getattr(params, 'target_depths', '')
            if value:
                if isinstance(value, (list, tuple)):
                    return [int(x) for x in value]
                return [int(x) for x in str(value).split(',') if x.strip()]
            legacy = getattr(params, 'extract_layers', '')
            if isinstance(legacy, (list, tuple)):
                return [int(x) + 1 for x in legacy]
            return [int(x) + 1 for x in str(legacy).split(',') if x.strip()]
        except Exception:
            return []

    def _build_lr_scheduler(self, params):
        if params.lr_scheduler == 'WarmupCosine':
            warmup_steps = params.warmup_epochs * self.data_length

            def lr_lambda(step):
                if step < warmup_steps:
                    return step / max(1, warmup_steps)
                progress = (step - warmup_steps) / max(1, self.total_steps - warmup_steps)
                return max(
                    params.final_lr / params.lr,
                    0.5 * (1.0 + np.cos(np.pi * progress)),
                )

            return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        if params.lr_scheduler == 'CosineAnnealingLR':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.total_steps, eta_min=params.final_lr,
            )
        if params.lr_scheduler == 'StepLR':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=5 * self.data_length, gamma=0.5,
            )
        raise ValueError(f'Unknown lr_scheduler: {params.lr_scheduler}')

    def _momentum_at_step(self):
        p = min(1.0, self.global_step / max(1, self.total_steps))
        return self.params.ema_start + p * (self.params.ema_end - self.params.ema_start)

    def _lambda_at_step(self):
        warmup_steps = self.params.warmup_lambda_epochs * self.data_length
        if warmup_steps > 0 and self.global_step < warmup_steps:
            return self.params.lambda_ctx * (self.global_step / warmup_steps)
        return self.params.lambda_ctx

    def _vcreg_factor_at_step(self):
        warmup_steps = int(getattr(self.params, 'vcreg_warmup_epochs', 0)) * self.data_length
        if warmup_steps > 0 and self.global_step < warmup_steps:
            return self.global_step / warmup_steps
        return 1.0

    def _init_metrics_files(self):
        step_header = [
            'time', 'epoch', 'step', 'global_step', 'loss', 'l_pred', 'l_ctx',
            'ctx_valid_tokens', 'tgt_valid_tokens', 'lambda_ctx', 'lr',
            'ema_momentum', 'grad_norm', 'data_time_s', 'step_time_s',
            'samples_per_s', 'mask_ratio', 'l_var', 'l_cov', 'l_reg',
            'lambda_var', 'lambda_cov', 'pred_std_mean', 'pred_std_min',
        ]
        for name in self.layer_metric_names:
            step_header.append(f'l_pred_{name}')
        for name in self.layer_metric_names:
            step_header.append(f'l_ctx_{name}')
        for name in self.layer_metric_names:
            step_header.append(f'l_var_{name}')
        for name in self.layer_metric_names:
            step_header.append(f'l_cov_{name}')
        epoch_header = [
            'time', 'epoch', 'global_step', 'loss', 'l_pred', 'l_ctx',
            'ctx_valid_tokens', 'tgt_valid_tokens', 'lambda_ctx', 'lr',
            'ema_momentum', 'mask_ratio', 'l_var', 'l_cov', 'l_reg',
            'lambda_var', 'lambda_cov', 'pred_std_mean', 'pred_std_min',
        ]
        for name in self.layer_metric_names:
            epoch_header.append(f'l_pred_{name}')
        for name in self.layer_metric_names:
            epoch_header.append(f'l_ctx_{name}')
        for name in self.layer_metric_names:
            epoch_header.append(f'l_var_{name}')
        for name in self.layer_metric_names:
            epoch_header.append(f'l_cov_{name}')
        for path, header in (
            (self.metrics_step_path, step_header),
            (self.metrics_epoch_path, epoch_header),
        ):
            if not path.exists() or path.stat().st_size == 0:
                with path.open('w', newline='') as fp:
                    csv.writer(fp).writerow(header)

    def _write_metric_row(self, path, row):
        with path.open('a', newline='') as fp:
            csv.writer(fp).writerow(row)

    def _init_swanlab(self):
        if not bool(getattr(self.params, 'swanlab', False)):
            return
        if swanlab is None:
            print('SwanLab logging requested but swanlab is not installed; continuing with CSV logging only.')
            return
        try:
            api_key = os.environ.get('SWANLAB_API_KEY')
            if api_key:
                swanlab.login(api_key=api_key, relogin=True, save=False)
            experiment = getattr(self.params, 'swanlab_experiment', None)
            if not experiment:
                experiment = Path(self.params.model_dir).name
            init_kwargs = {
                'project': getattr(self.params, 'swanlab_project', 'eeg-jepa'),
                'experiment_name': experiment,
                'config': vars(self.params),
                'logdir': str(Path(self.params.model_dir) / 'swanlog'),
                'mode': getattr(self.params, 'swanlab_mode', 'online'),
            }
            workspace = getattr(self.params, 'swanlab_workspace', None)
            if workspace:
                init_kwargs['workspace'] = workspace
            self.swanlab_run = swanlab.init(**init_kwargs)
            print(
                f"SwanLab logging enabled: project={init_kwargs['project']} "
                f"experiment={experiment} mode={init_kwargs['mode']}"
            )
        except Exception as exc:
            self.swanlab_run = None
            print(f'SwanLab init failed; continuing with CSV logging only: {exc}')

    def _log_swanlab(self, metrics, step):
        if self.swanlab_run is None:
            return
        interval = max(1, int(getattr(self.params, 'swanlab_log_interval', 50)))
        if step % interval != 0:
            return
        try:
            swanlab.log(metrics, step=step)
        except TypeError:
            metrics_with_step = dict(metrics)
            metrics_with_step['global_step'] = step
            swanlab.log(metrics_with_step)
        except Exception as exc:
            print(f'SwanLab log failed at step {step}; disabling SwanLab logging: {exc}')
            self.swanlab_run = None

    def _add_layer_metrics(self, out, stats):
        pred_layers = stats.get('l_pred_layers', [])
        ctx_layers = stats.get('l_ctx_layers', [])
        var_layers = stats.get('l_var_layers', [])
        cov_layers = stats.get('l_cov_layers', [])
        for key in (
            'l_var', 'l_cov', 'l_reg', 'lambda_var', 'lambda_cov',
            'pred_std_mean', 'pred_std_min',
        ):
            out[key] = float(stats.get(key, 0.0))
        for i, value in enumerate(pred_layers):
            name = self.layer_metric_names[i] if i < len(self.layer_metric_names) else f'level_{i}'
            out[f'l_pred_{name}'] = float(value)
        for i, value in enumerate(ctx_layers):
            name = self.layer_metric_names[i] if i < len(self.layer_metric_names) else f'level_{i}'
            out[f'l_ctx_{name}'] = float(value)
        for i, value in enumerate(var_layers):
            name = self.layer_metric_names[i] if i < len(self.layer_metric_names) else f'level_{i}'
            out[f'l_var_{name}'] = float(value)
        for i, value in enumerate(cov_layers):
            name = self.layer_metric_names[i] if i < len(self.layer_metric_names) else f'level_{i}'
            out[f'l_cov_{name}'] = float(value)
        return out

    def _write_run_snapshot(self):
        model_dir = Path(self.params.model_dir)
        args_path = model_dir / 'run_args.json'
        args_path.write_text(json.dumps(vars(self.params), indent=2, sort_keys=True))

        commands = {
            'git_commit.txt': ['git', 'rev-parse', 'HEAD'],
            'git_status.txt': ['git', 'status', '--short'],
            'git_diff_stat.txt': ['git', 'diff', '--stat'],
            'code_snapshot.diff': ['git', 'diff'],
        }
        for filename, cmd in commands.items():
            try:
                result = subprocess.run(
                    cmd,
                    cwd=Path(__file__).resolve().parent,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                (model_dir / filename).write_text(result.stdout)
            except Exception as exc:
                (model_dir / filename).write_text(f'Could not collect snapshot: {exc}\n')

    def _batch_valid_masks(self, valid_grid, ctx_indices, tgt_indices):
        if valid_grid is None:
            ctx_valid = torch.ones_like(ctx_indices, dtype=torch.bool, device=self.device)
            tgt_valid = torch.ones_like(tgt_indices, dtype=torch.bool, device=self.device)
            return ctx_valid, tgt_valid

        flat_valid = valid_grid.to(self.device, non_blocking=True).view(valid_grid.shape[0], -1)
        ctx_valid = torch.gather(flat_valid, 1, ctx_indices)
        tgt_valid = torch.gather(flat_valid, 1, tgt_indices)
        return ctx_valid, tgt_valid

    def _move_channel_meta(self, channel_meta):
        if channel_meta is None:
            return None
        return {
            key: value.to(self.device, non_blocking=True)
            for key, value in channel_meta.items()
        }

    def _pad_channel_dim(self, tensor, target_channels):
        if tensor is None or tensor.shape[1] >= target_channels:
            return tensor
        pad_shape = list(tensor.shape)
        pad_shape[1] = target_channels - tensor.shape[1]
        pad = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
        return torch.cat([tensor, pad], dim=1)

    def _sync_anylayout_channel_dim(self, x, valid_grid, channel_meta):
        if not self.distributed or not dist.is_initialized():
            return x, valid_grid, channel_meta

        local_channels = torch.tensor([x.shape[1]], dtype=torch.int64, device=self.device)
        dist.all_reduce(local_channels, op=dist.ReduceOp.MAX)
        target_channels = int(local_channels.item())
        if target_channels <= x.shape[1]:
            return x, valid_grid, channel_meta

        x = self._pad_channel_dim(x, target_channels)
        valid_grid = self._pad_channel_dim(valid_grid, target_channels)
        if channel_meta is not None:
            channel_meta = {
                key: self._pad_channel_dim(value, target_channels)
                for key, value in channel_meta.items()
            }
        return x, valid_grid, channel_meta

    def train(self):
        for epoch in range(self.start_epoch, self.params.epochs):
            sampler = getattr(self.data_loader, 'sampler', None)
            if hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)

            sums = {
                'loss': 0.0,
                'l_pred': 0.0,
                'l_ctx': 0.0,
                'ctx_valid': 0.0,
                'tgt_valid': 0.0,
                'batches': 0.0,
            }
            last_lambda = 0.0
            last_momentum = 0.0

            progress = tqdm(
                self.data_loader,
                mininterval=10,
                desc=f'Epoch {epoch + 1}/{self.params.epochs}',
                disable=not self.is_main,
            )
            step_end_time = time.time()
            for step_idx, batch in enumerate(progress, start=1):
                data_time = time.time() - step_end_time
                step_start_time = time.time()
                channel_meta = None
                if len(batch) == 5:
                    x, masks_enc, masks_pred, valid_grid, channel_meta = batch
                elif len(batch) == 4:
                    x, masks_enc, masks_pred, valid_grid = batch
                else:
                    x, masks_enc, masks_pred = batch
                    valid_grid = None

                x = x.to(self.device, non_blocking=True) / 100.0
                valid_grid_device = (
                    valid_grid.to(self.device, non_blocking=True).bool()
                    if valid_grid is not None else None
                )
                channel_meta = self._move_channel_meta(channel_meta)
                x, valid_grid_device, channel_meta = self._sync_anylayout_channel_dim(
                    x, valid_grid_device, channel_meta
                )
                ctx_indices = masks_enc[0].to(self.device, non_blocking=True)
                tgt_indices = masks_pred[0].to(self.device, non_blocking=True)
                ctx_valid, tgt_valid = self._batch_valid_masks(
                    valid_grid_device, ctx_indices, tgt_indices
                )

                bz = x.shape[0]
                binary_mask = indices_to_binary_mask(
                    tgt_indices, bz, x.shape[1], self.seq_len
                )

                last_lambda = self._lambda_at_step()
                vcreg_factor = self._vcreg_factor_at_step()
                lambda_var_eff = float(getattr(self.params, 'lambda_var', 0.0)) * vcreg_factor
                lambda_cov_eff = float(getattr(self.params, 'lambda_cov', 0.0)) * vcreg_factor

                self.optimizer.zero_grad(set_to_none=True)
                if channel_meta is None:
                    ctx_preds, tgt_preds, h_ctx_list, h_tgt_list = self.model(
                        x, ctx_indices, tgt_indices, binary_mask
                    )
                else:
                    ctx_preds, tgt_preds, h_ctx_list, h_tgt_list = self.model(
                        x,
                        ctx_indices,
                        tgt_indices,
                        binary_mask,
                        valid_grid=valid_grid_device,
                        channel_meta=channel_meta,
                    )
                loss, l_pred_val, l_ctx_val, stats = compute_structured_latent_loss(
                    ctx_preds=ctx_preds,
                    tgt_preds=tgt_preds,
                    h_ctx_list=h_ctx_list,
                    h_tgt_list=h_tgt_list,
                    ctx_indices=ctx_indices,
                    tgt_indices=tgt_indices,
                    patch_num=self.seq_len,
                    lambda_ctx=last_lambda,
                    ctx_valid_mask=ctx_valid,
                    tgt_valid_mask=tgt_valid,
                    lambda_var=lambda_var_eff,
                    lambda_cov=lambda_cov_eff,
                    vcreg_gamma=getattr(self.params, 'vcreg_gamma', 1.0),
                    vcreg_sample_size=getattr(self.params, 'vcreg_sample_size', 8192),
                    vcreg_on_context=getattr(self.params, 'vcreg_on_context', True),
                    vcreg_on_target=getattr(self.params, 'vcreg_on_target', True),
                    return_stats=True,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at step {self.global_step}')
                layer_stats = self._add_layer_metrics({}, stats)

                loss.backward()
                grad_norm = 0.0
                if self.params.clip_value > 0:
                    grads = [
                        p for p in self.optimizer.param_groups[0]['params']
                        if p.grad is not None
                    ]
                    if grads:
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(grads, self.params.clip_value).detach().item()
                        )
                self.optimizer.step()
                self.optimizer_scheduler.step()

                last_momentum = self._momentum_at_step()
                self._unwrap(self.model).update_target_encoder(last_momentum)
                self.global_step += 1

                sums['loss'] += float(loss.detach().item())
                sums['l_pred'] += float(l_pred_val)
                sums['l_ctx'] += float(l_ctx_val)
                sums['ctx_valid'] += float(stats['ctx_valid_tokens'])
                sums['tgt_valid'] += float(stats['tgt_valid_tokens'])
                for key, value in layer_stats.items():
                    sums[key] = sums.get(key, 0.0) + float(value)
                sums['batches'] += 1.0

                step_time = time.time() - step_start_time
                lr = self.optimizer.state_dict()['param_groups'][0]['lr']
                log_interval = max(1, int(getattr(self.params, 'log_interval', 50)))
                if self.global_step % log_interval == 0:
                    raw_step_metrics = {
                        'loss': float(loss.detach().item()),
                        'l_pred': float(l_pred_val),
                        'l_ctx': float(l_ctx_val),
                        'ctx_valid': float(stats['ctx_valid_tokens']),
                        'tgt_valid': float(stats['tgt_valid_tokens']),
                        'grad_norm': float(grad_norm),
                        'data_time': float(data_time),
                        'step_time': float(step_time),
                    }
                    raw_step_metrics.update(layer_stats)
                    step_metrics = self._reduce_step_metrics(raw_step_metrics)
                    if self.is_main:
                        samples_per_s = (
                            self.params.batch_size * self.world_size
                            / max(step_metrics['step_time'], 1e-9)
                        )
                        mask_ratio = step_metrics['tgt_valid'] / max(
                            step_metrics['ctx_valid'] + step_metrics['tgt_valid'], 1e-9
                        )
                        row = [
                            time.strftime('%Y-%m-%d %H:%M:%S'),
                            epoch + 1, step_idx, self.global_step,
                            f"{step_metrics['loss']:.8f}",
                            f"{step_metrics['l_pred']:.8f}",
                            f"{step_metrics['l_ctx']:.8f}",
                            f"{step_metrics['ctx_valid']:.2f}",
                            f"{step_metrics['tgt_valid']:.2f}",
                            f"{last_lambda:.8f}", f"{lr:.8e}",
                            f"{last_momentum:.8f}",
                            f"{step_metrics['grad_norm']:.8f}",
                            f"{step_metrics['data_time']:.6f}",
                            f"{step_metrics['step_time']:.6f}",
                            f"{samples_per_s:.2f}",
                            f"{mask_ratio:.6f}",
                            f"{step_metrics.get('l_var', 0.0):.8f}",
                            f"{step_metrics.get('l_cov', 0.0):.8f}",
                            f"{step_metrics.get('l_reg', 0.0):.8f}",
                            f"{step_metrics.get('lambda_var', 0.0):.8e}",
                            f"{step_metrics.get('lambda_cov', 0.0):.8e}",
                            f"{step_metrics.get('pred_std_mean', 0.0):.8f}",
                            f"{step_metrics.get('pred_std_min', 0.0):.8f}",
                        ]
                        row.extend(
                            f"{step_metrics.get(f'l_pred_{name}', 0.0):.8f}"
                            for name in self.layer_metric_names
                        )
                        row.extend(
                            f"{step_metrics.get(f'l_ctx_{name}', 0.0):.8f}"
                            for name in self.layer_metric_names
                        )
                        row.extend(
                            f"{step_metrics.get(f'l_var_{name}', 0.0):.8f}"
                            for name in self.layer_metric_names
                        )
                        row.extend(
                            f"{step_metrics.get(f'l_cov_{name}', 0.0):.8f}"
                            for name in self.layer_metric_names
                        )
                        self._write_metric_row(self.metrics_step_path, row)
                        swan_metrics = {
                            'train/loss': step_metrics['loss'],
                            'train/l_pred': step_metrics['l_pred'],
                            'train/l_ctx': step_metrics['l_ctx'],
                            'optim/lr': lr,
                            'optim/lambda_ctx': last_lambda,
                            'optim/ema_momentum': last_momentum,
                            'optim/grad_norm': step_metrics['grad_norm'],
                            'data/data_time_s': step_metrics['data_time'],
                            'data/step_time_s': step_metrics['step_time'],
                            'data/samples_per_s': samples_per_s,
                            'mask/ctx_valid_tokens': step_metrics['ctx_valid'],
                            'mask/tgt_valid_tokens': step_metrics['tgt_valid'],
                            'mask/target_ratio': mask_ratio,
                            'vcreg/variance': step_metrics.get('l_var', 0.0),
                            'vcreg/covariance': step_metrics.get('l_cov', 0.0),
                            'vcreg/weighted_total': step_metrics.get('l_reg', 0.0),
                            'vcreg/lambda_var': step_metrics.get('lambda_var', 0.0),
                            'vcreg/lambda_cov': step_metrics.get('lambda_cov', 0.0),
                            'vcreg/pred_std_mean': step_metrics.get('pred_std_mean', 0.0),
                            'vcreg/pred_std_min': step_metrics.get('pred_std_min', 0.0),
                        }
                        for name in self.layer_metric_names:
                            swan_metrics[f'loss/l_pred_{name}'] = step_metrics.get(f'l_pred_{name}', 0.0)
                            swan_metrics[f'loss/l_ctx_{name}'] = step_metrics.get(f'l_ctx_{name}', 0.0)
                            swan_metrics[f'vcreg/variance_{name}'] = step_metrics.get(f'l_var_{name}', 0.0)
                            swan_metrics[f'vcreg/covariance_{name}'] = step_metrics.get(f'l_cov_{name}', 0.0)
                        self._log_swanlab(swan_metrics, self.global_step)
                        if self.writer is not None:
                            self.writer.add_scalar('train/loss', step_metrics['loss'], self.global_step)
                            self.writer.add_scalar('train/l_pred', step_metrics['l_pred'], self.global_step)
                            self.writer.add_scalar('train/l_ctx', step_metrics['l_ctx'], self.global_step)
                            self.writer.add_scalar('optim/lr', lr, self.global_step)
                            self.writer.add_scalar('optim/lambda_ctx', last_lambda, self.global_step)
                            self.writer.add_scalar('optim/ema_momentum', last_momentum, self.global_step)
                            self.writer.add_scalar('optim/grad_norm', step_metrics['grad_norm'], self.global_step)
                            self.writer.add_scalar('data/data_time_s', step_metrics['data_time'], self.global_step)
                            self.writer.add_scalar('data/step_time_s', step_metrics['step_time'], self.global_step)
                            self.writer.add_scalar('data/samples_per_s', samples_per_s, self.global_step)
                            self.writer.add_scalar('mask/ctx_valid_tokens', step_metrics['ctx_valid'], self.global_step)
                            self.writer.add_scalar('mask/tgt_valid_tokens', step_metrics['tgt_valid'], self.global_step)
                            self.writer.add_scalar('mask/target_ratio', mask_ratio, self.global_step)
                            self.writer.add_scalar('vcreg/variance', step_metrics.get('l_var', 0.0), self.global_step)
                            self.writer.add_scalar('vcreg/covariance', step_metrics.get('l_cov', 0.0), self.global_step)
                            self.writer.add_scalar('vcreg/weighted_total', step_metrics.get('l_reg', 0.0), self.global_step)
                            self.writer.add_scalar('vcreg/pred_std_mean', step_metrics.get('pred_std_mean', 0.0), self.global_step)
                            self.writer.add_scalar('vcreg/pred_std_min', step_metrics.get('pred_std_min', 0.0), self.global_step)
                            for name in self.layer_metric_names:
                                self.writer.add_scalar(
                                    f'loss/l_pred_{name}',
                                    step_metrics.get(f'l_pred_{name}', 0.0),
                                    self.global_step,
                                )
                                self.writer.add_scalar(
                                    f'loss/l_ctx_{name}',
                                    step_metrics.get(f'l_ctx_{name}', 0.0),
                                    self.global_step,
                                )
                                self.writer.add_scalar(
                                    f'vcreg/variance_{name}',
                                    step_metrics.get(f'l_var_{name}', 0.0),
                                    self.global_step,
                                )
                                self.writer.add_scalar(
                                    f'vcreg/covariance_{name}',
                                    step_metrics.get(f'l_cov_{name}', 0.0),
                                    self.global_step,
                                )
                            self.writer.flush()
                        progress.set_postfix({
                            'loss': f"{step_metrics['loss']:.4f}",
                            'pred': f"{step_metrics['l_pred']:.4f}",
                            'ctx': f"{step_metrics['l_ctx']:.4f}",
                            'it/s': f"{1.0 / max(step_metrics['step_time'], 1e-9):.2f}",
                        })
                step_end_time = time.time()

            metrics = self._reduce_epoch_sums(sums)
            mean_loss = metrics['loss'] / max(1.0, metrics['batches'])
            mean_l_pred = metrics['l_pred'] / max(1.0, metrics['batches'])
            mean_l_ctx = metrics['l_ctx'] / max(1.0, metrics['batches'])
            mean_ctx_valid = metrics['ctx_valid'] / max(1.0, metrics['batches'])
            mean_tgt_valid = metrics['tgt_valid'] / max(1.0, metrics['batches'])
            mean_mask_ratio = mean_tgt_valid / max(mean_ctx_valid + mean_tgt_valid, 1e-9)
            mean_layer_metrics = {
                key: metrics[key] / max(1.0, metrics['batches'])
                for key in metrics
                if (
                    key.startswith('l_pred_')
                    or key.startswith('l_ctx_')
                    or key.startswith('l_var_')
                    or key.startswith('l_cov_')
                    or key in {
                        'l_var', 'l_cov', 'l_reg', 'lambda_var', 'lambda_cov',
                        'pred_std_mean', 'pred_std_min',
                    }
                )
            }
            lr = self.optimizer.state_dict()['param_groups'][0]['lr']

            if self.is_main:
                print(
                    f'Epoch {epoch + 1:3d}: Loss={mean_loss:.6f} '
                    f'(L_pred={mean_l_pred:.4f}, L_ctx={mean_l_ctx:.4f}, '
                    f'ctx_valid={mean_ctx_valid:.1f}, tgt_valid={mean_tgt_valid:.1f}, '
                    f'mask_ratio={mean_mask_ratio:.3f}, lambda_ctx={last_lambda:.4f}) '
                    f'VCReg={mean_layer_metrics.get("l_reg", 0.0):.6f} '
                    f'LR={lr:.2e} mom={last_momentum:.5f}'
                )
                epoch_row = [
                    time.strftime('%Y-%m-%d %H:%M:%S'), epoch + 1, self.global_step,
                    f'{mean_loss:.8f}', f'{mean_l_pred:.8f}', f'{mean_l_ctx:.8f}',
                    f'{mean_ctx_valid:.2f}', f'{mean_tgt_valid:.2f}',
                    f'{last_lambda:.8f}', f'{lr:.8e}', f'{last_momentum:.8f}',
                    f'{mean_mask_ratio:.6f}',
                    f"{mean_layer_metrics.get('l_var', 0.0):.8f}",
                    f"{mean_layer_metrics.get('l_cov', 0.0):.8f}",
                    f"{mean_layer_metrics.get('l_reg', 0.0):.8f}",
                    f"{mean_layer_metrics.get('lambda_var', 0.0):.8e}",
                    f"{mean_layer_metrics.get('lambda_cov', 0.0):.8e}",
                    f"{mean_layer_metrics.get('pred_std_mean', 0.0):.8f}",
                    f"{mean_layer_metrics.get('pred_std_min', 0.0):.8f}",
                ]
                epoch_row.extend(
                    f"{mean_layer_metrics.get(f'l_pred_{name}', 0.0):.8f}"
                    for name in self.layer_metric_names
                )
                epoch_row.extend(
                    f"{mean_layer_metrics.get(f'l_ctx_{name}', 0.0):.8f}"
                    for name in self.layer_metric_names
                )
                epoch_row.extend(
                    f"{mean_layer_metrics.get(f'l_var_{name}', 0.0):.8f}"
                    for name in self.layer_metric_names
                )
                epoch_row.extend(
                    f"{mean_layer_metrics.get(f'l_cov_{name}', 0.0):.8f}"
                    for name in self.layer_metric_names
                )
                self._write_metric_row(self.metrics_epoch_path, epoch_row)
                epoch_swan_metrics = {
                    'epoch/loss': mean_loss,
                    'epoch/l_pred': mean_l_pred,
                    'epoch/l_ctx': mean_l_ctx,
                    'epoch/mask_ratio': mean_mask_ratio,
                    'epoch/lr': lr,
                    'epoch/l_var': mean_layer_metrics.get('l_var', 0.0),
                    'epoch/l_cov': mean_layer_metrics.get('l_cov', 0.0),
                    'epoch/l_reg': mean_layer_metrics.get('l_reg', 0.0),
                    'epoch/pred_std_mean': mean_layer_metrics.get('pred_std_mean', 0.0),
                    'epoch/pred_std_min': mean_layer_metrics.get('pred_std_min', 0.0),
                }
                for name in self.layer_metric_names:
                    epoch_swan_metrics[f'epoch/l_pred_{name}'] = mean_layer_metrics.get(f'l_pred_{name}', 0.0)
                    epoch_swan_metrics[f'epoch/l_ctx_{name}'] = mean_layer_metrics.get(f'l_ctx_{name}', 0.0)
                    epoch_swan_metrics[f'epoch/l_var_{name}'] = mean_layer_metrics.get(f'l_var_{name}', 0.0)
                    epoch_swan_metrics[f'epoch/l_cov_{name}'] = mean_layer_metrics.get(f'l_cov_{name}', 0.0)
                self._log_swanlab(epoch_swan_metrics, self.global_step)
                if self.writer is not None:
                    self.writer.add_scalar('epoch/loss', mean_loss, epoch + 1)
                    self.writer.add_scalar('epoch/l_pred', mean_l_pred, epoch + 1)
                    self.writer.add_scalar('epoch/l_ctx', mean_l_ctx, epoch + 1)
                    self.writer.add_scalar('epoch/mask_ratio', mean_mask_ratio, epoch + 1)
                    self.writer.add_scalar('epoch/l_var', mean_layer_metrics.get('l_var', 0.0), epoch + 1)
                    self.writer.add_scalar('epoch/l_cov', mean_layer_metrics.get('l_cov', 0.0), epoch + 1)
                    self.writer.add_scalar('epoch/l_reg', mean_layer_metrics.get('l_reg', 0.0), epoch + 1)
                    self.writer.add_scalar('epoch/pred_std_mean', mean_layer_metrics.get('pred_std_mean', 0.0), epoch + 1)
                    self.writer.add_scalar('epoch/pred_std_min', mean_layer_metrics.get('pred_std_min', 0.0), epoch + 1)
                    for name in self.layer_metric_names:
                        self.writer.add_scalar(
                            f'epoch/l_pred_{name}',
                            mean_layer_metrics.get(f'l_pred_{name}', 0.0),
                            epoch + 1,
                        )
                        self.writer.add_scalar(
                            f'epoch/l_ctx_{name}',
                            mean_layer_metrics.get(f'l_ctx_{name}', 0.0),
                            epoch + 1,
                        )
                        self.writer.add_scalar(
                            f'epoch/l_var_{name}',
                            mean_layer_metrics.get(f'l_var_{name}', 0.0),
                            epoch + 1,
                        )
                        self.writer.add_scalar(
                            f'epoch/l_cov_{name}',
                            mean_layer_metrics.get(f'l_cov_{name}', 0.0),
                            epoch + 1,
                        )
                    self.writer.flush()

            improved = mean_loss < self.best_loss
            if improved:
                self.best_loss = mean_loss
            if self.is_main:
                self._save_checkpoint(epoch + 1, mean_loss, latest=True)
                if improved:
                    self._save_checkpoint(epoch + 1, mean_loss, best=True)
                if self.params.save_every > 0 and (epoch + 1) % self.params.save_every == 0:
                    self._save_checkpoint(epoch + 1, mean_loss, epoch_copy=True)

        if self.is_main and self.swanlab_run is not None and swanlab is not None:
            try:
                swanlab.finish()
            except Exception:
                pass

    def _reduce_step_metrics(self, metrics):
        if not self.distributed:
            return metrics
        keys = sorted(metrics.keys())
        tensor = torch.tensor([metrics[k] for k in keys], dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / float(self.world_size)
        return {k: float(v) for k, v in zip(keys, tensor.tolist())}

    def _reduce_epoch_sums(self, sums):
        if not self.distributed:
            return sums
        keys = sorted(sums.keys())
        tensor = torch.tensor([sums[k] for k in keys], dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return {k: float(v) for k, v in zip(keys, tensor.tolist())}

    def _checkpoint_payload(self, epoch, loss):
        unwrapped = self._unwrap(self.model)
        return {
            'epoch': epoch,
            'global_step': self.global_step,
            'loss': loss,
            'best_loss': self.best_loss,
            'params': vars(self.params),
            'context_encoder': unwrapped.context_encoder.state_dict(),
            'target_encoder': unwrapped.target_encoder.state_dict(),
            'fusion_mlp': unwrapped.fusion_mlp.state_dict(),
            'predictor': unwrapped.predictor.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.optimizer_scheduler.state_dict(),
        }

    def _save_checkpoint(self, epoch, loss, latest=False, best=False, epoch_copy=False):
        model_dir = Path(self.params.model_dir)
        payload = self._checkpoint_payload(epoch, loss)

        if latest:
            torch.save(payload, model_dir / 'latest.pth')
            self._save_encoder_exports(model_dir)
        if best:
            torch.save(payload, model_dir / 'best.pth')
            torch.save(
                self._unwrap(self.model).context_encoder.state_dict(),
                model_dir / 'context_encoder_best.pth',
            )
        if epoch_copy:
            torch.save(payload, model_dir / f'epoch_{epoch:04d}.pth')

    def _save_encoder_exports(self, model_dir):
        encoder = self._unwrap(self.model).context_encoder
        state_dict = encoder.state_dict()
        target_depths = ','.join(str(depth) for depth in self.target_depths)
        extract_layers = ','.join(str(depth - 1) for depth in self.target_depths)
        torch.save(state_dict, model_dir / 'eeg_jepa_context_encoder.pth')
        torch.save(
            {
                'class_name': encoder.__class__.__name__,
                'state_dict': state_dict,
                'ch_num': self.params.ch_num,
                'seq_len': self.params.seq_len,
                'd_model': self.params.d_model,
                'in_dim': self.params.in_dim,
                'dim_feedforward': self.params.dim_feedforward,
                'n_layer': self.params.n_layer,
                'nhead': self.params.nhead,
                'target_depths': target_depths,
                'extract_layers': extract_layers,
            },
            model_dir / 'eeg_jepa_encoder.pth',
        )

        # Legacy export names are retained for existing evaluation scripts.
        torch.save(state_dict, model_dir / 'context_encoder_multilevel.pth')
        torch.save(
            {
                'class_name': encoder.__class__.__name__,
                'state_dict': state_dict,
                'ch_num': self.params.ch_num,
                'seq_len': self.params.seq_len,
                'd_model': self.params.d_model,
                'in_dim': self.params.in_dim,
                'dim_feedforward': self.params.dim_feedforward,
                'n_layer': self.params.n_layer,
                'nhead': self.params.nhead,
                'target_depths': target_depths,
                'extract_layers': extract_layers,
            },
            model_dir / 'downstream_context_encoder.pth',
        )

    def _load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        unwrapped = self._unwrap(self.model)
        unwrapped.context_encoder.load_state_dict(checkpoint['context_encoder'])
        unwrapped.target_encoder.load_state_dict(checkpoint['target_encoder'])
        unwrapped.fusion_mlp.load_state_dict(checkpoint['fusion_mlp'])
        unwrapped.predictor.load_state_dict(checkpoint['predictor'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint:
            self.optimizer_scheduler.load_state_dict(checkpoint['scheduler'])
        self.start_epoch = int(checkpoint.get('epoch', 0))
        self.global_step = int(checkpoint.get('global_step', self.start_epoch * self.data_length))
        self.best_loss = float(checkpoint.get('best_loss', checkpoint.get('loss', float('inf'))))
        if self.is_main:
            print(
                f'Resumed EEG-JEPA from {path}: epoch={self.start_epoch}, '
                f'global_step={self.global_step}, best_loss={self.best_loss:.6f}'
            )
