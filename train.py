import os
import warnings
os.environ['OMP_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore', message='.*pynvml.*')

import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from os.path import join as opj
from gorilla.config import Config
from utils import (
    DummyLogger,
    IOStream,
    Trainer,
    build_dataset,
    build_loader,
    build_model,
    build_optimizer,
    set_random_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--config", required=True, help="train config file path")
    args = parser.parse_args()
    return args


def _run_training(cfg, model, dataset_dict, loader_dict, optim_dict,
                  logger, local_rank, world_size, is_main):
    """通用训练入口（单卡 / 多卡共用）。"""
    training = dict(
        model=model,
        dataset_dict=dataset_dict,
        loader_dict=loader_dict,
        optim_dict=optim_dict,
        logger=logger,
        local_rank=local_rank,
        world_size=world_size,
        is_main=is_main,
    )
    task_trainer = Trainer(cfg, training)
    task_trainer.run()


def main_worker(local_rank, config_path, world_size):
    """DDP 入口：每个 worker 内独立重新加载 config，避免 pickling."""
    # ---- 重新加载 config（避免序列化 cfg 对象） ----
    cfg = Config.fromfile(config_path)

    # ---- DDP 初始化 ----
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=local_rank
    )
    torch.cuda.set_device(local_rank)

    # ---- 日志（仅 rank 0 输出） ----
    is_main = (local_rank == 0)
    logger = IOStream(opj(cfg.log_dir, 'run.log')) if is_main else DummyLogger()

    if cfg.get('seed') is not None:
        set_random_seed(
            int(cfg.seed) + local_rank,
            deterministic=cfg.training_cfg.get('deterministic', True),
        )
    if is_main:
        logger.cprint(f'Use {world_size} GPUs (DDP)')
        if cfg.get('seed') is not None:
            logger.cprint('Set seed to %d' % cfg.seed)

    # ---- 模型 ----
    model = build_model(cfg).cuda(local_rank)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank,
    )
    if is_main:
        logger.cprint('Wrapped model with DistributedDataParallel')

    # ---- 数据集 ----
    dataset_dict = build_dataset(cfg)
    loader_dict = build_loader(cfg, dataset_dict, world_size, local_rank)

    # ---- 优化器 ----
    optim_dict = build_optimizer(cfg, model)

    # ---- 训练 ----
    _run_training(cfg, model, dataset_dict, loader_dict, optim_dict,
                  logger, local_rank, world_size, is_main)

    # ---- 清理 ----
    dist.destroy_process_group()


def _single_gpu_train(config_path):
    """单卡训练（无需 DDP / mp.spawn）。"""
    cfg = Config.fromfile(config_path)

    # 固定使用 GPU 0
    local_rank = 0
    world_size = 1
    is_main = True
    torch.cuda.set_device(local_rank)

    logger = IOStream(opj(cfg.log_dir, 'run.log'))
    logger.cprint('Use 1 GPU (single-card, no DDP)')

    if cfg.get('seed') is not None:
        set_random_seed(
            cfg.seed,
            deterministic=cfg.training_cfg.get('deterministic', True),
        )
        logger.cprint('Set seed to %d' % cfg.seed)

    # ---- 模型（不包装 DDP） ----
    model = build_model(cfg).cuda(local_rank)

    # ---- 数据集 ----
    dataset_dict = build_dataset(cfg)
    loader_dict = build_loader(cfg, dataset_dict, world_size=1, rank=0)

    # ---- 优化器 ----
    optim_dict = build_optimizer(cfg, model)

    # ---- 训练 ----
    _run_training(cfg, model, dataset_dict, loader_dict, optim_dict,
                  logger, local_rank, world_size, is_main)


if __name__ == "__main__":
    args = parse_args()
    config_path = args.config

    # 先读一次 config 获取 world_size（不在 worker 内用）
    cfg = Config.fromfile(config_path)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.training_cfg.gpu
    world_size = len(cfg.training_cfg.gpu.split(','))

    if world_size == 1:
        print("Single-GPU mode detected, starting training...")
        _single_gpu_train(config_path)
    else:
        # 通过环境变量告知 spawn 使用 'spawn' 方法（避免 fork 死锁）
        mp.set_start_method('spawn', force=True)
        print(f"Spawning {world_size} DDP processes...")
        mp.spawn(main_worker, args=(config_path, world_size), nprocs=world_size, join=True)
