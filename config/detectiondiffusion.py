import os
import torch
from pathlib import Path
from utils import PN2_BNMomentum

REPO_ROOT = Path(__file__).resolve().parents[1]

exp_name = 'detectiondiffusion'
seed = 1
log_dir = os.getenv("PTN_LOG_DIR", str(REPO_ROOT / "log" / exp_name))
os.makedirs(log_dir, exist_ok=True)

scheduler = dict(
    type='cosine',
    T_max=200,
    eta_min=1e-5
)

optimizer = dict(
    type='adam',
    lr=0.00015,
    betas=(0.9, 0.999),
    eps=1e-08,
    weight_decay=1e-5,
)

model = dict(
    type='detectiondiffusion',
    device=torch.device('cuda'),
    background_text='none',
    betas=[1e-4, 0.02],
    n_T=90,
    drop_prob=0.01,
    weights_init='default_init',
    schedule='cosine',
    d_model=128,
    num_layers=2,
    nhead=4,
    clip_model_path=os.getenv(
        "PTN_CLIP_WEIGHTS",
        str(REPO_ROOT / "pre-trained_model" / "open_clip_pytorch_model.bin"),
    ),
)


training_cfg = dict(
    model=model,
    batch_size=32,   # Per-GPU batch size. Effective DDP batch = batch_size * GPU count.
    epoch=200,
    gpu='0',
    workflow=dict(train=1),
    bn_momentum=PN2_BNMomentum(origin_m=0.1, m_decay=0.4, step=30),
    grad_clip=dict(max_norm=1.0),
    val_freq=1,
    n_sample_val=200,
    guide_w1=0.8,
    guide_w2=0.8,
    pose_loss_weight=1,
    val_start_epoch=170,
    num_workers=8,
    deterministic=True,
    afford_dropout_warmup=30,
    afford_dropout_start=0.5,
    geo_k=5,
)


data = dict(
    data_path=os.getenv("PTN_DATA_PATH", str(REPO_ROOT / "full_shape_release.pkl")),
    split_seed=42,
)
