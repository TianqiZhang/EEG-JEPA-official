import argparse
import datetime
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from datasets.pretraining_dataset import PretrainingDataset
from datasets.record_shard_mixture_dataset import EEGRecordShardSourceMixtureDataset
from datasets.record_shard_dataset import EEGRecordShardDataset
from masks.nmet import NMETTargetSupportCollator
from models.eeg_jepa import EEGJEPA
from trainer import EEGJEPATrainer


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = True


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {'true', '1', 'yes', 'y'}:
        return True
    if value in {'false', '0', 'no', 'n'}:
        return False
    raise argparse.ArgumentTypeError(f'Invalid bool: {value}')


def parse_int_list(s: str) -> tuple:
    return tuple(int(x.strip()) for x in s.split(',') if x.strip())


def parse_float_range(s: str) -> tuple:
    parts = s.split(',')
    assert len(parts) == 2
    return float(parts[0].strip()), float(parts[1].strip())


def parse_float_list(s: str) -> tuple:
    return tuple(float(x.strip()) for x in s.split(',') if x.strip())


def init_distributed(params):
    env_has_rank = 'RANK' in os.environ and 'WORLD_SIZE' in os.environ
    params.distributed = bool(params.distributed or env_has_rank)
    if not params.distributed:
        params.rank = 0
        params.local_rank = params.cuda
        params.world_size = 1
        return

    params.rank = int(os.environ['RANK'])
    params.local_rank = int(os.environ.get('LOCAL_RANK', 0))
    params.world_size = int(os.environ['WORLD_SIZE'])
    if torch.cuda.is_available():
        torch.cuda.set_device(params.local_rank)
    timeout_seconds = int(os.environ.get('TORCH_DISTRIBUTED_TIMEOUT_SECONDS', '7200'))
    dist.init_process_group(
        backend='nccl' if torch.cuda.is_available() else 'gloo',
        timeout=datetime.timedelta(seconds=timeout_seconds),
    )


def cleanup_distributed(params):
    if getattr(params, 'distributed', False) and dist.is_initialized():
        dist.destroy_process_group()


def is_main(params):
    return (not getattr(params, 'distributed', False)) or params.rank == 0


class SequentialOffsetDistributedSampler(Sampler):
    """Distributed sequential sampler with an epoch-wise random global offset.

    This is useful for continuous record shards: batches stay near adjacent
    valid starts for HDD locality, while each epoch begins from a different
    point in the global valid-start stream.
    """

    def __init__(self, dataset, num_replicas, rank, seed=0, drop_last=True, batch_size=1):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.batch_size = max(1, int(batch_size))
        self.epoch = 0

        dataset_len = len(self.dataset)
        if self.drop_last:
            self.num_samples = dataset_len // self.num_replicas
        else:
            self.num_samples = int(np.ceil(dataset_len / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        span = int(getattr(self.dataset, 'total_starts', len(self.dataset)))
        span = max(1, span)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        start = int(torch.randint(0, span, (1,), generator=generator).item())
        def iter_rank_blocks():
            # Keep each rank's mini-batch contiguous while the combined DDP
            # global batch still scans the valid-start stream sequentially.
            for local_batch_start in range(0, self.num_samples, self.batch_size):
                base = (
                    start
                    + local_batch_start * self.num_replicas
                    + self.rank * self.batch_size
                )
                take = min(self.batch_size, self.num_samples - local_batch_start)
                for offset in range(take):
                    yield (base + offset) % span

        return iter_rank_blocks()

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


def build_argparser():
    parser = argparse.ArgumentParser(description='EEG-JEPA pretraining')

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--parallel', type=str2bool, default=False)
    parser.add_argument('--distributed', action='store_true')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument(
        '--schedule_epochs',
        type=int,
        default=None,
        help='Optional LR/EMA schedule horizon. Defaults to --epochs.',
    )
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=32)
    parser.add_argument('--prefetch_factor', type=int, default=4)
    parser.add_argument('--log_interval', type=int, default=50,
                        help='Rank-0 step metric logging interval.')
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--dataset_format', type=str, default='lmdb',
                        choices=['lmdb', 'record_shards', 'record_shards_mixture'])
    parser.add_argument('--samples_per_epoch', type=int, default=None,
                        help='For record_shards, cap dynamic crops per epoch.')
    parser.add_argument('--shard_sampling_mode', type=str, default='random',
                        choices=['random', 'indexed', 'record_local'])
    parser.add_argument('--sampler_shuffle', type=str2bool, default=None,
                        help='Shuffle DistributedSampler/DataLoader order. Defaults to false for record_local.')
    parser.add_argument('--crop_jitter_seconds', type=float, default=2.0)
    parser.add_argument('--crop_validate', type=str2bool, default=True)

    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--final_lr', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=5e-2)
    parser.add_argument('--clip_value', type=float, default=1.0)
    parser.add_argument('--lr_scheduler', type=str, default='WarmupCosine',
                        choices=['WarmupCosine', 'CosineAnnealingLR', 'StepLR'])
    parser.add_argument('--warmup_epochs', type=int, default=5)

    parser.add_argument('--ema_start', type=float, default=0.996)
    parser.add_argument('--ema_end', type=float, default=1.000)

    parser.add_argument('--in_dim', type=int, default=200)
    parser.add_argument('--d_model', type=int, default=200)
    parser.add_argument('--dim_feedforward', type=int, default=800)
    parser.add_argument('--seq_len', type=int, default=30)
    parser.add_argument('--ch_num', type=int, default=19)
    parser.add_argument('--n_layer', type=int, default=12)
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)

    parser.add_argument(
        '--target_depths',
        type=str,
        default='3,6,9',
        help='One-based intermediate depths for hierarchical supervision; final is always included.',
    )
    parser.add_argument(
        '--extract_layers',
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument('--pred_n_layer', type=int, default=4)
    parser.add_argument('--pred_dim', type=int, default=100)
    parser.add_argument(
        '--context_consistency_weight',
        dest='context_consistency_weight',
        type=float,
        default=0.5,
    )
    parser.add_argument(
        '--lambda_ctx',
        dest='context_consistency_weight',
        type=float,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--context_consistency_warmup_epochs',
        dest='context_consistency_warmup_epochs',
        type=int,
        default=10,
    )
    parser.add_argument(
        '--warmup_lambda_epochs',
        dest='context_consistency_warmup_epochs',
        type=int,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument('--lambda_var', type=float, default=1e-3,
                        help='VCReg variance regularization weight.')
    parser.add_argument('--lambda_cov', type=float, default=1e-4,
                        help='VCReg covariance regularization weight.')
    parser.add_argument('--vcreg_gamma', type=float, default=1.0,
                        help='Minimum per-dimension std target for variance regularization.')
    parser.add_argument('--vicreg_gamma', dest='vcreg_gamma', type=float,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--vcreg_sample_size', type=int, default=8192,
                        help='Max valid tokens per layer used for covariance regularization.')
    parser.add_argument('--vicreg_sample_size', dest='vcreg_sample_size', type=int,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--vcreg_warmup_epochs', type=int, default=10,
                        help='Warm up lambda_var/lambda_cov over this many epochs.')
    parser.add_argument('--vicreg_warmup_epochs', dest='vcreg_warmup_epochs', type=int,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--vcreg_on_context', type=str2bool, default=True)
    parser.add_argument('--vicreg_on_context', dest='vcreg_on_context', type=str2bool,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--vcreg_on_target', type=str2bool, default=True)
    parser.add_argument('--vicreg_on_target', dest='vcreg_on_target', type=str2bool,
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    parser.add_argument(
        '--target_support',
        dest='target_support',
        type=str,
        default='nmet',
        choices=['nmet', 'random_block', 'eeg_mixed'],
    )
    parser.add_argument(
        '--mask_mode',
        dest='target_support',
        type=str,
        default=argparse.SUPPRESS,
        choices=['eeg_jepa21', 'eeg_mixed', 'block'],
        help=argparse.SUPPRESS,
    )
    parser.add_argument('--target_mask_ratio', type=str, default='0.40,0.55',
                        help='Per-sample valid target-token ratio range for budgeted EEG masks.')
    parser.add_argument('--pred_mask_scale', type=str, default='0.06,0.18')
    parser.add_argument('--aspect_ratio', type=str, default='0.15,0.80')
    parser.add_argument('--temporal_mask_scale', type=str, default='0.25,0.60')
    parser.add_argument('--temporal_channel_scale', type=str, default='0.45,0.90')
    parser.add_argument('--channel_mask_scale', type=str, default='0.10,0.35')
    parser.add_argument('--channel_time_scale', type=str, default='0.60,1.00')
    parser.add_argument(
        '--nmet_base_primitive_probs',
        dest='nmet_base_primitive_probs',
        type=str,
        default='0.50,0.25,0.25',
        help='Temporal-stripe, local-block, and channel-stripe probability masses.',
    )
    parser.add_argument(
        '--mask_mode_probs',
        dest='nmet_base_primitive_probs',
        type=str,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument('--topo_pair_prob', type=float, default=0.10,
                        help='Extra probability mass for homologous-pair EEG stripe masks.')
    parser.add_argument('--topo_pair_time_scale', type=str, default='0.50,1.00')
    parser.add_argument('--full_channel_prob', type=float, default=0.15,
                        help='Extra probability mass for full-channel EEG masks.')
    parser.add_argument('--full_channel_scale', type=str, default='0.05,0.16',
                        help='Fraction of channels to fully mask, e.g. 0.05,0.16 -> about 1-3 of 19 channels.')
    parser.add_argument('--full_topo_pair_prob', type=float, default=0.05,
                        help='Extra probability mass for complete homologous-pair channel masks.')
    parser.add_argument('--full_topo_pair_scale', type=str, default='0.05,0.20',
                        help='Fraction of canonical homologous groups to fully mask.')
    parser.add_argument('--npred', type=int, default=10)

    parser.add_argument('--swanlab', type=str2bool, default=False,
                        help='Enable SwanLab logging on rank 0.')
    parser.add_argument('--swanlab_project', type=str, default='eeg-jepa')
    parser.add_argument('--swanlab_experiment', type=str, default=None)
    parser.add_argument('--swanlab_workspace', type=str, default=None)
    parser.add_argument('--swanlab_mode', type=str, default='online',
                        choices=['online', 'local', 'disabled'])
    parser.add_argument('--swanlab_log_interval', type=int, default=50,
                        help='Upload SwanLab metrics every N global steps from rank 0.')

    parser.add_argument(
        '--dataset_dir',
        type=str,
        default=None,
        help='Record-shard or LMDB dataset directory.',
    )
    parser.add_argument(
        '--dataset_config',
        type=str,
        default=None,
        help='Optional JSON source-mixture config for record_shards_mixture.',
    )
    parser.add_argument(
        '--model_dir',
        type=str,
        required=True,
        help='Directory used for checkpoints, encoder exports, and logs.',
    )
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--save_every', type=int, default=10)
    return parser


def main():
    parser = build_argparser()
    params = parser.parse_args()
    init_distributed(params)
    setup_seed(params.seed + int(getattr(params, 'rank', 0)))

    if params.extract_layers:
        extract_layers = parse_int_list(params.extract_layers)
        target_depths = tuple(layer_index + 1 for layer_index in extract_layers)
    else:
        target_depths = parse_int_list(params.target_depths)
        extract_layers = tuple(depth - 1 for depth in target_depths)
    params.target_depths = ','.join(str(depth) for depth in target_depths)
    params.extract_layers = ','.join(str(index) for index in extract_layers)
    params.lambda_ctx = params.context_consistency_weight
    params.warmup_lambda_epochs = params.context_consistency_warmup_epochs
    params.vicreg_gamma = params.vcreg_gamma
    params.vicreg_sample_size = params.vcreg_sample_size
    params.vicreg_warmup_epochs = params.vcreg_warmup_epochs
    params.vicreg_on_context = params.vcreg_on_context
    params.vicreg_on_target = params.vcreg_on_target
    target_support_aliases = {
        'nmet': 'nmet',
        'eeg_jepa21': 'nmet',
        'random_block': 'block',
        'block': 'block',
        'eeg_mixed': 'eeg_mixed',
    }
    params.target_support = target_support_aliases[params.target_support]
    params.mask_mode = params.target_support
    pred_mask_scale = parse_float_range(params.pred_mask_scale)
    target_mask_ratio = parse_float_range(params.target_mask_ratio)
    aspect_ratio = parse_float_range(params.aspect_ratio)
    temporal_mask_scale = parse_float_range(params.temporal_mask_scale)
    temporal_channel_scale = parse_float_range(params.temporal_channel_scale)
    channel_mask_scale = parse_float_range(params.channel_mask_scale)
    channel_time_scale = parse_float_range(params.channel_time_scale)
    topo_pair_time_scale = parse_float_range(params.topo_pair_time_scale)
    full_channel_scale = parse_float_range(params.full_channel_scale)
    full_topo_pair_scale = parse_float_range(params.full_topo_pair_scale)
    nmet_base_primitive_probs = parse_float_list(params.nmet_base_primitive_probs)

    for depth in target_depths:
        assert 1 <= depth < params.n_layer, \
            f'target_depths value {depth} is outside [1, {params.n_layer - 1}]'
    if params.d_model != 200:
        raise ValueError(
            'Current CBraMod PatchEmbedding reshapes convolutional features to d_model=200; '
            f'got d_model={params.d_model}.'
        )

    if is_main(params):
        print(params)
        print(
            'Hierarchical supervision: '
            f'target_depths={target_depths + ("final",)} '
            f'(internal indices={extract_layers})'
        )
        if torch.cuda.is_available():
            visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL')
            print(f'CUDA_VISIBLE_DEVICES={visible}; local_rank={params.local_rank}')

    if params.dataset_format == 'record_shards':
        if not params.dataset_dir:
            raise ValueError('--dataset_dir is required for record_shards')
        pretrained_dataset = EEGRecordShardDataset(
            dataset_dir=params.dataset_dir,
            window_seconds=params.seq_len,
            sfreq=params.in_dim,
            max_samples=params.max_samples,
            samples_per_epoch=params.samples_per_epoch,
            sampling_mode=params.shard_sampling_mode,
            jitter_seconds=params.crop_jitter_seconds,
            validate_crop=params.crop_validate,
        )
    elif params.dataset_format == 'record_shards_mixture':
        if not params.dataset_config:
            raise ValueError('--dataset_config is required for record_shards_mixture')
        pretrained_dataset = EEGRecordShardSourceMixtureDataset(
            config_path=params.dataset_config,
            window_seconds=params.seq_len,
            sfreq=params.in_dim,
            samples_per_epoch=params.samples_per_epoch,
            sampling_mode=params.shard_sampling_mode,
            jitter_seconds=params.crop_jitter_seconds,
            validate_crop=params.crop_validate,
        )
    else:
        if not params.dataset_dir:
            raise ValueError('--dataset_dir is required for lmdb')
        pretrained_dataset = PretrainingDataset(
            dataset_dir=params.dataset_dir,
            max_samples=params.max_samples,
        )
    if is_main(params):
        print(f'Dataset size: {len(pretrained_dataset)}')
        if hasattr(pretrained_dataset, 'source_summary'):
            print('Mixture sources:')
            for row in pretrained_dataset.source_summary():
                print(row)

    sampler_shuffle = params.sampler_shuffle
    if sampler_shuffle is None:
        sampler_shuffle = not (
            params.dataset_format in {'record_shards', 'record_shards_mixture'}
            and params.shard_sampling_mode == 'record_local'
        )
    if is_main(params):
        print(f'Data sampler shuffle: {sampler_shuffle}')

    sampler = None
    if params.distributed:
        use_sequential_offset = (
            params.dataset_format in {'record_shards', 'record_shards_mixture'}
            and params.shard_sampling_mode == 'indexed'
            and not sampler_shuffle
        )
        if use_sequential_offset:
            sampler = SequentialOffsetDistributedSampler(
                pretrained_dataset,
                num_replicas=params.world_size,
                rank=params.rank,
                seed=params.seed,
                drop_last=True,
                batch_size=params.batch_size,
            )
        else:
            sampler = DistributedSampler(
                pretrained_dataset,
                num_replicas=params.world_size,
                rank=params.rank,
                shuffle=sampler_shuffle,
                drop_last=True,
            )
        if is_main(params):
            print(f'Distributed sampler: {sampler.__class__.__name__}')

    mask_collator = NMETTargetSupportCollator(
        ch_num=params.ch_num,
        patch_num=params.seq_len,
        pred_mask_scale=pred_mask_scale,
        aspect_ratio=aspect_ratio,
        npred=params.npred,
        min_keep_enc=20,
        min_keep_pred=20,
        target_support=params.target_support,
        target_mask_ratio=target_mask_ratio,
        temporal_mask_scale=temporal_mask_scale,
        temporal_channel_scale=temporal_channel_scale,
        channel_mask_scale=channel_mask_scale,
        channel_time_scale=channel_time_scale,
        nmet_base_primitive_probs=nmet_base_primitive_probs,
        topo_pair_prob=params.topo_pair_prob,
        topo_pair_time_scale=topo_pair_time_scale,
        full_channel_prob=params.full_channel_prob,
        full_channel_scale=full_channel_scale,
        full_topo_pair_prob=params.full_topo_pair_prob,
        full_topo_pair_scale=full_topo_pair_scale,
    )
    loader_kwargs = {
        'dataset': pretrained_dataset,
        'batch_size': params.batch_size,
        'num_workers': params.num_workers,
        'shuffle': sampler is None and sampler_shuffle,
        'sampler': sampler,
        'collate_fn': mask_collator,
        'pin_memory': True,
        'drop_last': True,
        'persistent_workers': params.num_workers > 0,
    }
    if params.num_workers > 0:
        loader_kwargs['prefetch_factor'] = params.prefetch_factor
    data_loader = DataLoader(**loader_kwargs)

    model = EEGJEPA(
        in_dim=params.in_dim,
        out_dim=params.in_dim,
        d_model=params.d_model,
        dim_feedforward=params.dim_feedforward,
        seq_len=params.seq_len,
        n_layer=params.n_layer,
        nhead=params.nhead,
        target_depths=target_depths,
        pred_n_layer=params.pred_n_layer,
        pred_dim=params.pred_dim,
        ch_num=params.ch_num,
        dropout=params.dropout,
    )

    if is_main(params):
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'Total params: {total_params:,}')
        print(f'Trainable params: {trainable_params:,}')
        print(
            'Context-consistency weight warmup: '
            f'0 -> {params.context_consistency_weight} over '
            f'{params.context_consistency_warmup_epochs} epochs'
        )

    try:
        trainer = EEGJEPATrainer(params, data_loader, model)
        trainer.train()
    finally:
        pretrained_dataset.close()
        cleanup_distributed(params)


if __name__ == '__main__':
    main()
