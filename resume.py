#!/usr/bin/env python
"""
从已有模型权重继续训练（单卡、非 DDP）。

注意：历史 .t7 文件只包含 model.state_dict()，不包含优化器、学习率调度器
或随机数生成器状态。因此该脚本是“权重初始化后的继续训练”，不是可逐位复现的
精确断点恢复。

用法:
    python resume.py \
        --config   ./config/detectiondiffusion.py \
        --checkpoint ./log/detectiondiffusion/current_model.t7 \
        --resume_epoch 170

参数说明:
    --config        超参数配置文件（与 train.py 相同格式）
    --checkpoint    断点权重文件路径 (.t7)
    --resume_epoch  从第几个 epoch 继续（例如训练在 epoch 170 中断，则填 170）
    --total_epoch   可选，覆盖配置文件中的 epoch 总数（用于延长训练）
    --lr            可选，覆盖优化器学习率（如果续训时想降低 lr）
"""

import os
import warnings
os.environ['OMP_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore', message='.*pynvml.*')

import argparse
import torch
from os.path import join as opj
from gorilla.config import Config
from utils import IOStream, set_random_seed
from utils.builder import build_model, build_dataset, build_loader, build_optimizer
from utils.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Resume training from a checkpoint")
    parser.add_argument("--config",       required=True,  help="Path to config file (.py)")
    parser.add_argument("--checkpoint",   required=True,  help="Path to checkpoint weights (.t7)")
    parser.add_argument("--resume_epoch", required=True,  type=int, help="Epoch to resume from (e.g. 170)")
    parser.add_argument("--total_epoch",  type=int, default=None,   help="Override total epochs (optional)")
    parser.add_argument("--lr",           type=float, default=None, help="Override learning rate (optional)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # ---- 加载配置 ----
    cfg = Config.fromfile(args.config)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.training_cfg.gpu.split(',')[0]

    # 可选：覆盖总训练 epoch 数
    if args.total_epoch is not None:
        cfg.training_cfg.epoch = args.total_epoch

    # ---- 设备 ----
    local_rank = 0
    world_size = 1
    torch.cuda.set_device(local_rank)

    # ---- 日志（续写模式，追加到已有 log） ----
    logger = IOStream(opj(cfg.log_dir, 'run.log'))

    resume_ep = args.resume_epoch
    total_ep = cfg.training_cfg.epoch

    logger.cprint("=" * 60)
    logger.cprint(f"Resume training from epoch {resume_ep} → {total_ep}")
    logger.cprint(f"Checkpoint: {args.checkpoint}")
    logger.cprint(f"Config:     {args.config}")
    logger.cprint("=" * 60)

    if cfg.get('seed') is not None:
        set_random_seed(
            cfg.seed,
            deterministic=cfg.training_cfg.get('deterministic', True),
        )
        logger.cprint(f'Set seed to {cfg.seed}')

    # ---- 创建模型 & 加载权重 ----
    model = build_model(cfg).cuda(local_rank)
    logger.cprint(f'Loading checkpoint: {args.checkpoint}')
    checkpoint = torch.load(
        args.checkpoint, map_location='cuda:0', weights_only=True
    )
    if isinstance(checkpoint, dict) and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        model.load_state_dict(checkpoint)
    else:
        try:
            model.load_state_dict(checkpoint)
        except Exception:
            if hasattr(checkpoint, 'state_dict'):
                model.load_state_dict(checkpoint.state_dict())
            else:
                raise RuntimeError("Unrecognized checkpoint format. Expected state_dict (.t7).")

    logger.cprint('Checkpoint loaded successfully.')

    # ---- 数据集 ----
    dataset_dict = build_dataset(cfg)
    loader_dict = build_loader(cfg, dataset_dict, world_size=1, rank=0)

    # ---- 优化器 ----
    optim_dict = build_optimizer(cfg, model)
    if args.lr is not None:
        for pg in optim_dict['optimizer'].param_groups:
            pg['lr'] = args.lr
        logger.cprint(f'Overriding learning rate → {args.lr}')

    # ---- 构建 Trainer ----
    running = dict(
        model=model,
        dataset_dict=dataset_dict,
        loader_dict=loader_dict,
        optim_dict=optim_dict,
        logger=logger,
        local_rank=local_rank,
        world_size=world_size,
        is_main=True,
    )
    trainer = Trainer(cfg, running)

    # ---- 关键：将 epoch 设置为续训起点 ----
    trainer.epoch = resume_ep
    logger.cprint(f'Trainer epoch set to {trainer.epoch}, running until {total_ep}')

    # ---- 启动续训 ----
    try:
        trainer.run()
    except KeyboardInterrupt:
        logger.cprint("\nTraining interrupted by user. Checkpoint saved at last epoch end.")
    except Exception as e:
        logger.cprint(f"\nTraining crashed at epoch {trainer.epoch}: {e}")
        raise
    finally:
        logger.close()
