import torch
import torch.distributed as dist
from tqdm import tqdm
from os.path import join as opj
import numpy as np
from scipy.spatial.transform import Rotation as R

DEVICE = torch.device('cuda')

# Official affordance label list (copied from evaluate_results.py)
AFFORDANCE_LIST = [
    'grasp to pour', 'grasp to stab', 'stab', 'pourable', 'lift',
    'wrap_grasp', 'listen', 'contain', 'displaY', 'grasp to cut',
    'cut', 'wear', 'openable', 'grasp'
]


class DummyLogger(object):
    """非主进程的静默 logger。"""
    def cprint(self, *args, **kwargs): pass
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class Trainer(object):
    def __init__(self, cfg, running):
        super().__init__()
        self.cfg = cfg
        self.logger = running['logger']
        self.model = running["model"]                              # DDP-wrapped
        self.dataset_dict = running["dataset_dict"]
        self.loader_dict = running["loader_dict"]
        self.train_loader = self.loader_dict.get("train_loader", None)
        self.val_loader = self.loader_dict.get("val_loader", None)
        self.local_rank = running.get("local_rank", 0)
        self.world_size = running.get("world_size", 1)
        self.is_main = running.get("is_main", True)

        # 访问底层模型（DDP 下用 .module）
        self.raw_model = self.model.module if hasattr(self.model, 'module') else self.model

        # 优化器 & 调度器（由 train.py 调用 build_optimizer 构建后传入）
        self.optimizer_dict = running["optim_dict"]
        self.optimizer = self.optimizer_dict.get("optimizer", None)
        self.scheduler = self.optimizer_dict.get("scheduler", None)

        self.epoch = 0
        self.best_score = -float('inf')
        self.bn_momentum = self.cfg.training_cfg.get('bn_momentum', None)

        # 仅最后 N 个 epoch 做验证（减少开销）
        EPOCH = self.cfg.training_cfg.epoch
        self.val_start_epoch = self.cfg.training_cfg.get('val_start_epoch', EPOCH - 30)

        # 预缓存背景文本特征（常数，避免每 batch 编码）
        bg_text = self.raw_model.background_text
        with torch.no_grad():
            self.cached_bg_feat = self.raw_model.text_encoder([bg_text])

        # 验证采样数（默认 200，避免扩散推理太慢）
        self.n_sample_val = self.cfg.training_cfg.get('n_sample_val', 200)
        self.guide_w1 = self.cfg.training_cfg.get('guide_w1', 0.2)
        self.guide_w2 = self.cfg.training_cfg.get('guide_w2', 0.2)
        self.pose_loss_weight = self.cfg.training_cfg.get('pose_loss_weight', 3.0)

        # Checkpoint selection uses validation data only. The test split is
        # held out for the final evaluation performed by detect.py.
        self.val_dataset = self.dataset_dict.get('val_set', None)
        self.grad_clip = self.cfg.training_cfg.get('grad_clip', None)

    # ============================================================
    # 训练一个 epoch
    # ============================================================

    def train(self):
        self.model.train()
        if hasattr(self.raw_model, 'set_epoch'):
            self.raw_model.set_epoch(self.epoch)

        # DDP: 设置 epoch 确保每轮 shuffle 不同
        if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(self.epoch)

        if self.is_main:
            self.logger.cprint(f"Epoch({self.epoch}) begin training........")

        pbar = self.train_loader if not self.is_main else tqdm(self.train_loader)

        total_aff_loss = 0.0
        total_pose_loss = 0.0
        num_batches = 0

        for _, _, xyz, text, affordance_label, rotation, translation in pbar:
            self.optimizer.zero_grad()

            xyz = xyz.float().to(self.local_rank)
            rotation = rotation.float().to(self.local_rank)
            translation = translation.float().to(self.local_rank)
            affordance_label = affordance_label.reshape(-1).long().to(self.local_rank)
            g = torch.cat((rotation, translation), dim=1)

            # ---- 文本编码（CLIP frozen，no_grad）----
            with torch.no_grad():
                text_feat_fore = self.raw_model.text_encoder(list(text))
                # 复用预缓存的背景特征
                text_feat_back = self.cached_bg_feat.repeat(xyz.shape[0], 1)

            affordance_loss, pose_loss = self.model(
                xyz, affordance_label, g, text_feat_fore, text_feat_back
            )
            loss = affordance_loss + self.pose_loss_weight * pose_loss
            loss.backward()

            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=float(self.grad_clip.get('max_norm', 1.0)),
                    norm_type=float(self.grad_clip.get('norm_type', 2.0)),
                )

            aff_l = affordance_loss.item()
            pose_l = pose_loss.item()
            total_aff_loss += aff_l
            total_pose_loss += pose_l
            num_batches += 1

            if self.is_main:
                pbar.set_description(f'Afford loss: {aff_l:.5f}, Pose loss: {pose_l:.5f}')

            self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()
        if self.bn_momentum is not None:
            self.raw_model.apply(lambda m: self.bn_momentum(m, self.epoch))

        if self.is_main:
            avg_aff = total_aff_loss / num_batches
            avg_pose = total_pose_loss / num_batches
            outstr = f"\nEpoch {self.epoch}, Avg Afford loss: {avg_aff:.5f}, Avg Pose loss: {avg_pose:.5f}"
            self.logger.cprint(outstr)
            if self.cfg.training_cfg.get('save_checkpoints', True):
                print('Saving latest checkpoint')
                torch.save(self.raw_model.state_dict(), opj(self.cfg.log_dir, 'current_model.t7'))

    # ============================================================
    # 验证 + 评估（仅在主进程运行）
    # ============================================================

    def _validate(self):
        """单轮验证：按 shape 去重后逐 shape+affordance 跑 detect_and_sample，收集结果后算 mIoU/mCR。
        val_loader 中的记录是 shape×affordance×pose 三重展开的，同一个 shape 的同一个 affordance 可能出现多次
        （对应多个 pose）。这里直接从 val_dataset.all_data 内存分组收集所有 GT，然后每个唯一 (shape, affordance)
        只跑一次扩散采样，大幅减少重复推理。
        """
        if not self.is_main or self.val_dataset is None:
            return None

        self.raw_model.eval()

        # ----------------------------------------------------------
        # 直接从 val_dataset.all_data 内存分组（避免遍历 DataLoader 的 2900 条解包开销）
        # ----------------------------------------------------------
        shape_data = {}  # shape_id → {coord, affordance→{labels[], poses[]}}
        import torch as _torch
        for item in self.val_dataset.all_data:
            sid = item['shape_id']
            coord_np = item['coordinate']  # (N, 3) float32
            aff = item['affordance']
            gt_l_np = item['affordance label']  # (N,) float
            gt_r_rotvec = item['rotation']      # (3,)
            gt_t = item['translation']          # (3,)

            if sid not in shape_data:
                shape_data[sid] = {
                    'coord': _torch.from_numpy(coord_np).unsqueeze(0).float().to(self.local_rank),
                    'affs': {}
                }

            if aff not in shape_data[sid]['affs']:
                shape_data[sid]['affs'][aff] = {'labels': [], 'poses': []}

            shape_data[sid]['affs'][aff]['labels'].append(gt_l_np)

            gt_mat = np.eye(4)
            gt_mat[:3, :3] = R.from_rotvec(gt_r_rotvec).as_matrix()
            gt_mat[:3, 3] = gt_t
            shape_data[sid]['affs'][aff]['poses'].append(gt_mat)

        # ----------------------------------------------------------
        # 第二遍：每个唯一 shape 的每个唯一 affordance 跑一次推理
        # ----------------------------------------------------------
        result = []
        n_unique = sum(len(d['affs']) for d in shape_data.values())
        self.logger.cprint(
            f"Validation: {len(shape_data)} unique shapes, {n_unique} unique shape×affordance pairs "
            f"(from {len(self.val_dataset.all_data)} raw records)"
        )

        with torch.no_grad():
            for sid, sdata in tqdm(shape_data.items(), desc='Validating (unique shapes)'):
                xyz = sdata['coord']  # (1, N, 3)

                for aff, aff_data in sdata['affs'].items():
                    # detect_and_sample 一次
                    aff_pred, poses = self.raw_model.detect_and_sample(
                        xyz, [aff], self.n_sample_val,
                        self.guide_w1, self.guide_w2
                    )
                    # aff_pred: (1,) → int; poses: (n_sample, 6)

                    # 构建 evaluate_results 格式的条目（每个 affordance 出现在多个 pose 时只存一份 GT label + 所有 pose）
                    result.append({
                        'affordance': [aff],
                        'full_shape': {
                            'label': {aff: aff_data['labels'][0]}  # 同一个 shape+affordance 的 label 都相同
                        },
                        'pose': {
                            aff: aff_data['poses']  # 该 affordance 的所有 GT pose 矩阵
                        },
                        'result': {
                            aff: (aff_pred.squeeze(), poses)
                        }
                    })

        # ----------------------------------------------------------
        # 评估
        # ----------------------------------------------------------
        from evaluate_results import affordance_eval as _aff_eval, pose_eval as _pose_eval

        mIoU, Acc, mAcc = _aff_eval(AFFORDANCE_LIST, result)
        mESM, mCR = _pose_eval(result)

        self.raw_model.train()
        return mIoU, Acc, mAcc, mESM, mCR

    # ============================================================
    # 全局训练循环
    # ============================================================

    def run(self):
        EPOCH = self.cfg.training_cfg.epoch
        while self.epoch < EPOCH:
            self.train()

            # 仅最后 30 epoch 做验证（减少开销）
            if self.epoch >= self.val_start_epoch:
                metrics = self._validate()
                if metrics is not None:
                    mIoU, Acc, mAcc, mESM, mCR = metrics
                    score = 0.5 * mIoU + mCR - mESM

                    self.logger.cprint(
                        f"Epoch {self.epoch} Validation — "
                        f"mIoU: {mIoU:.4f}, Acc: {Acc:.4f}, mAcc: {mAcc:.4f}, "
                        f"mESM: {mESM:.4f}, mCR: {mCR:.4f}, Score(0.5mIoU+mCR-mESM): {score:.4f}"
                    )

                    if score > self.best_score:
                        self.best_score = score
                        self.logger.cprint(
                            f">>> New best model! Score improved to {score:.4f}"
                        )
                        if self.cfg.training_cfg.get('save_checkpoints', True):
                            torch.save(
                                self.raw_model.state_dict(),
                                opj(self.cfg.log_dir, 'best_model.t7')
                            )

            self.epoch += 1
