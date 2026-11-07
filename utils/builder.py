import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, LambdaLR, MultiStepLR
from torch.utils.data import DataLoader, DistributedSampler
from dataset import ThreeDAPDataset
from models import DetectionDiffusion, weights_init
from torch.optim import SGD, Adam, AdamW
from .utils import seed_worker

# Pools of models, optimizers, weights initialization methods, schedulers
model_pool = {
    'detectiondiffusion': DetectionDiffusion,
}

optimizer_pool = {
    'sgd': SGD,
    'adam': Adam,
    'adamw': AdamW
}

init_pool = {
    'default_init': weights_init
}

scheduler_pool = {
    'step': StepLR,
    'cos': CosineAnnealingLR,
    'cosine': CosineAnnealingLR,
    'lr_lambda': LambdaLR,
    'multi_step': MultiStepLR
}


def build_model(cfg):
    if hasattr(cfg, 'model'):
        model_info = cfg.model
        weights_init = model_info.get('weights_init', None)
        background_text = model_info.get('background_text', 'none')
        device = model_info.get('device', torch.device('cuda'))
        model_name = model_info.type
        model_cls = model_pool[model_name]
        if model_name in ['detectiondiffusion']:
            betas = model_info.get('betas', [1e-4, 0.02])
            n_T = model_info.get('n_T', 1000)
            drop_prob = model_info.get('drop_prob', 0.1)
            d_model = model_info.get('d_model', 128)
            num_layers = model_info.get('num_layers', 2)
            nhead = model_info.get('nhead', 4)
            schedule = model_info.get('schedule', 'cosine')
            clip_model_path = model_info.get('clip_model_path', None)

            # 从 training_cfg 读取 warmup / geo 等参数
            tcfg = cfg.training_cfg
            afford_dropout_warmup = tcfg.get('afford_dropout_warmup', 50)
            afford_dropout_start = tcfg.get('afford_dropout_start', 1.0)
            geo_k = tcfg.get('geo_k', 5)

            model = model_cls(
                betas, n_T, device, background_text, drop_prob,
                afford_dropout_warmup=afford_dropout_warmup,
                afford_dropout_start=afford_dropout_start,
                geo_k=geo_k,
                schedule=schedule,
                d_model=d_model,
                num_layers=num_layers,
                nhead=nhead,
                clip_model_path=clip_model_path,
            )
        else:
            raise ValueError("The model name does not exist!")
        if weights_init is not None:
            init_fn = init_pool[weights_init]
            # Do not overwrite the frozen pretrained CLIP encoder.
            for child_name, child_module in model.named_children():
                if child_name != 'text_encoder':
                    child_module.apply(init_fn)
        return model
    else:
        raise ValueError("Configuration does not have model config!")


def build_dataset(cfg):
    if hasattr(cfg, 'data'):
        data_info = cfg.data
        data_path = data_info.data_path
        split_seed = data_info.get('split_seed', 42)
        train_set = ThreeDAPDataset(data_path, mode='train', split_seed=split_seed)
        val_set = ThreeDAPDataset(data_path, mode='val', split_seed=split_seed)
        test_set = ThreeDAPDataset(data_path, mode='test', split_seed=split_seed)
        dataset_dict = dict(
            train_set=train_set,
            val_set=val_set,
            test_set=test_set,
        )
        return dataset_dict
    else:
        raise ValueError("Configuration does not have data config!")


def build_loader(cfg, dataset_dict, world_size=1, rank=0):
    """构建 DDP 兼容的 DataLoader（支持 pin_memory/prefetch）"""
    train_set = dataset_dict["train_set"]

    base_seed = int(cfg.get('seed', 1))
    num_workers = int(cfg.training_cfg.get('num_workers', 8))
    train_generator = torch.Generator()
    train_generator.manual_seed(base_seed + rank)
    val_generator = torch.Generator()
    val_generator.manual_seed(base_seed + 10_000 + rank)

    sampler = DistributedSampler(
        train_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
        seed=base_seed,
    ) if world_size > 1 else None

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.training_cfg.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=train_generator,
        persistent_workers=num_workers > 0,
    )

    val_set = dataset_dict["val_set"]
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=min(2, num_workers),
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=val_generator,
    )

    loader_dict = dict(
        train_loader=train_loader,
        val_loader=val_loader,
    )
    return loader_dict


def build_optimizer(cfg, model):
    optimizer_info = cfg.optimizer.copy()
    optimizer_type = optimizer_info.pop('type').lower()

    try:
        optimizer_cls = optimizer_pool[optimizer_type]
    except KeyError:
        available = ', '.join(optimizer_pool.keys())
        raise ValueError(f"Unsupported optimizer type: {optimizer_type}. Available: {available}")

    valid_params = ['lr', 'betas', 'eps', 'weight_decay', 'momentum', 'amsgrad']
    filtered_params = {k: v for k, v in optimizer_info.items() if k in valid_params}

    if optimizer_type == 'sgd' and 'momentum' not in filtered_params:
        filtered_params['momentum'] = 0.9

    try:
        trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = optimizer_cls(trainable_params, **filtered_params)
    except Exception as e:
        raise RuntimeError(f"Failed to initialize {optimizer_type} optimizer: {str(e)}")

    scheduler_info = cfg.scheduler
    if scheduler_info:
        scheduler_name = scheduler_info.type.lower().replace('cosine', 'cos')
        try:
            scheduler_cls = scheduler_pool[scheduler_name]
        except KeyError:
            available = ', '.join(scheduler_pool.keys())
            raise ValueError(f"Unsupported scheduler: {scheduler_name}. Available: {available}")

        scheduler_params = scheduler_info.copy()
        scheduler_params.pop('type')
        scheduler = scheduler_cls(optimizer, **scheduler_params)
    else:
        scheduler = None

    return {
        'scheduler': scheduler,
        'optimizer': optimizer
    }
