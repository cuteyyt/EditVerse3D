import warnings

warnings.filterwarnings("ignore", message=".*torch.library.impl_abstract.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*torch.cpu.amp.*", category=FutureWarning)
warnings.filterwarnings("ignore", module="dinov2", category=UserWarning)

import os


def _select_attn_backend():
    """Select FlashAttention for SM 8+ or xformers before importing TRELLIS."""
    try:
        import torch
        major, _minor = torch.cuda.get_device_capability()
        return 'flash_attn' if major >= 8 else 'xformers'
    except Exception as _e:
        print(f"[init] Failed to auto-detect attn backend: {_e}")
        return 'xformers'


_backend = _select_attn_backend()
os.environ.setdefault('ATTN_BACKEND', _backend)
os.environ.setdefault('SPARSE_ATTN_BACKEND', os.environ['ATTN_BACKEND'])
print(f"[init] Attention backends: dense={os.environ['ATTN_BACKEND']}, "
      f"sparse={os.environ['SPARSE_ATTN_BACKEND']}")

import argparse
import glob
import json
import random
import sys

import numpy as np
import torch
import torch.multiprocessing as mp
from easydict import EasyDict as edict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trellis import models, datasets, trainers
from trellis.utils.dist_utils import setup_dist


def find_ckpt(cfg):
    # Load checkpoint
    cfg['load_ckpt'] = None
    if cfg.load_dir != '':
        if cfg.ckpt == 'latest':
            files = glob.glob(os.path.join(cfg.load_dir, 'ckpts', 'misc_*.pt'))
            if len(files) != 0:
                cfg.load_ckpt = max([
                    int(os.path.basename(f).split('step')[-1].split('.')[0])
                    for f in files
                ])
        elif cfg.ckpt == 'none':
            cfg.load_ckpt = None
        else:
            cfg.load_ckpt = int(cfg.ckpt)
    return cfg


def setup_rng(rank):
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def get_model_summary(model):
    model_summary = 'Parameters:\n'
    model_summary += '=' * 128 + '\n'
    model_summary += f'{"Name":<{72}}{"Shape":<{32}}{"Type":<{16}}{"Grad"}\n'
    num_params = 0
    num_trainable_params = 0
    for name, param in model.named_parameters():
        model_summary += f'{name:<{72}}{str(param.shape):<{32}}{str(param.dtype):<{16}}{param.requires_grad}\n'
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    model_summary += '\n'
    model_summary += f'Number of parameters: {num_params}\n'
    model_summary += f'Number of trainable parameters: {num_trainable_params}\n'
    return model_summary


def prepare_output_directory(cfg, argv):
    """Persist the effective invocation configuration."""
    output_dir = os.path.abspath(cfg.output_dir)
    command = ' '.join(['python'] + argv)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'command.txt'), 'w') as fp:
        print(command, file=fp)
    with open(os.path.join(output_dir, 'config.json'), 'w') as fp:
        json.dump(dict(cfg), fp, indent=4)


def main(local_rank, cfg):
    # Set up distributed training
    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus
    if world_size > 1:
        setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

    # Seed rngs
    setup_rng(rank)

    # Load data
    dataset = getattr(datasets, cfg.dataset.name)(cfg.data_dir, **cfg.dataset.args)

    # Build model
    model_dict = {
        name: getattr(models, model.name)(**model.args).cuda()
        for name, model in cfg.models.items()
    }

    if rank == 0:
        num_params = {}
        summary_lines = []

        for name, backbone in model_dict.items():
            structure = f"\n{'=' * 80}\n[{name}] Network Structure:\n{'=' * 80}\n{backbone}\n"
            summary_lines.append(structure)
            print(structure)

            detail = get_model_summary(backbone)
            summary_lines.append(f"\n[{name}] Layer Details:\n{detail}\n")

            total = sum(p.numel() for p in backbone.parameters())
            trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
            num_params[name] = {"total": total, "trainable": trainable}

        header = f"{'Model':<25} | {'Trainable':<15} | {'Total':<15}"
        table = "\n" + "=" * len(header) + "\n" + header + "\n" + "-" * len(header) + "\n"
        global_trainable, global_total = 0, 0
        for name, stats in num_params.items():
            table += f"{name:<25} | {stats['trainable']:<15,} | {stats['total']:<15,}\n"
            global_trainable += stats['trainable']
            global_total += stats['total']
        table += "-" * len(header) + "\n"
        table += f"{'ALL MODELS':<25} | {global_trainable:<15,} | {global_total:<15,}\n"
        table += "=" * len(header) + "\n"
        summary_lines.append(table)
        print(table)

        with open(os.path.join(cfg.output_dir, 'model_summary.txt'), 'w') as fp:
            fp.write('\n'.join(summary_lines))

    # Build trainer
    trainer = getattr(trainers, cfg.trainer.name)(
        model_dict,
        dataset,
        **cfg.trainer.args,
        output_dir=cfg.output_dir,
        load_dir=cfg.load_dir,
        step=cfg.load_ckpt)

    # Train
    trainer.run()


if __name__ == '__main__':
    # Arguments and config
    parser = argparse.ArgumentParser()
    ## config
    parser.add_argument('--config', type=str, required=True, help='Experiment config file')
    ## io and resume
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--load_dir', type=str, default='', help='Load directory, default to output_dir')
    parser.add_argument('--ckpt', type=str, default='latest',
                        help='Checkpoint step to resume training, default to latest')
    parser.add_argument('--finetune_ckpt', action='append', default=[], metavar='NAME=PATH',
                        help='Model-only warm start (repeatable); resets optimizer/step, e.g. '
                             'denoiser=/path/to/denoiser_ema0.9999_step0150000.pt')
    parser.add_argument('--save_init_ckpt', action='store_true',
                        help='For a model-only warm start, publish a complete step-0 checkpoint')
    parser.add_argument('--max_steps', type=int, default=None,
                        help='Override trainer.args.max_steps without duplicating the model config')
    parser.add_argument('--data_dir', type=str, default='./data/', help='Data directory')
    parser.add_argument('--auto_retry', type=int, default=0, help='Number of retries on error')
    ## multi-node and multi-gpu
    parser.add_argument('--num_nodes', type=int, default=1, help='Number of nodes')
    parser.add_argument('--node_rank', type=int, default=0, help='Node rank')
    parser.add_argument('--num_gpus', type=int, default=-1, help='Number of GPUs per node, default to all')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Master address for distributed training')
    parser.add_argument('--master_port', type=str, default='12345', help='Port for distributed training')

    opt = parser.parse_args()
    opt.load_dir = opt.load_dir if opt.load_dir != '' else opt.output_dir
    opt.num_gpus = torch.cuda.device_count() if opt.num_gpus == -1 else opt.num_gpus
    ## Load config
    config = json.load(open(opt.config, 'r'))
    ## Combine arguments and config
    cfg = edict()
    cfg.update(opt.__dict__)
    cfg.update(config)
    if opt.finetune_ckpt:
        parsed = {}
        for item in opt.finetune_ckpt:
            if '=' not in item:
                parser.error(f'--finetune_ckpt expects NAME=PATH, got {item!r}')
            name, path = item.split('=', 1)
            if not name or not path or name in parsed:
                parser.error(f'invalid or duplicate --finetune_ckpt entry: {item!r}')
            parsed[name] = path
        cfg.trainer.args.finetune_ckpt = parsed
    if opt.save_init_ckpt:
        has_config_warmstart = bool(
            cfg.trainer.args.get('finetune_ckpt')
            or cfg.trainer.args.get('finetune_safetensors_ckpt')
        )
        if not opt.finetune_ckpt and not has_config_warmstart:
            parser.error('--save_init_ckpt requires a model-only finetune checkpoint')
        cfg.trainer.args.save_init_ckpt = True
    if opt.max_steps is not None:
        if opt.max_steps <= 0:
            parser.error('--max_steps must be positive')
        cfg.trainer.args.max_steps = opt.max_steps
    print('\n\nConfig:')
    print('=' * 80)
    print(json.dumps(cfg.__dict__, indent=4))

    # Prepare output directory
    if cfg.node_rank == 0:
        prepare_output_directory(cfg, sys.argv)

    # Run
    if cfg.auto_retry == 0:
        cfg = find_ckpt(cfg)
        if cfg.num_gpus > 1:
            mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
        else:
            main(0, cfg)
    else:
        for rty in range(cfg.auto_retry):
            try:
                cfg = find_ckpt(cfg)
                if cfg.num_gpus > 1:
                    mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
                else:
                    main(0, cfg)
                break
            except Exception as e:
                print(f'Error: {e}')
                print(f'Retrying ({rty + 1}/{cfg.auto_retry})...')
