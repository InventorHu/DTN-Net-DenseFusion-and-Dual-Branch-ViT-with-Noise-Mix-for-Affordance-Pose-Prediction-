import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .components import TextEncoder, PointNetPlusPlus, PoseNet, GeometricRefinement
import math


# ============================================================
# SO(3) 群操作：Log/Exp 映射 + IGSO(3) 采样
# ============================================================

def axis_angle_to_rotation_matrix(phi):
    """
    SO(3) 指数映射：从轴角向量到旋转矩阵（Rodrigues公式）。

    等价于 Exp: so(3) → SO(3)
    R = I + (sin θ/θ)·skew(ω) + ((1-cos θ)/θ²)·skew(ω)²
    其中 θ = ‖φ‖, ω = φ/θ（旋转轴）

    Args:
        phi: (B, 3) 轴角向量
    Returns:
        R:   (B, 3, 3) 旋转矩阵
    """
    B = phi.shape[0]
    theta = torch.norm(phi, dim=-1, keepdim=True).clamp(min=1e-8)    # (B, 1)
    axis = phi / theta                                                # (B, 3) 单位轴

    # skew-symmetric matrix K from axis
    K = torch.zeros(B, 3, 3, device=phi.device)
    K[:, 0, 1] = -axis[:, 2]
    K[:, 0, 2] =  axis[:, 1]
    K[:, 1, 0] =  axis[:, 2]
    K[:, 1, 2] = -axis[:, 0]
    K[:, 2, 0] = -axis[:, 1]
    K[:, 2, 1] =  axis[:, 0]

    K2 = torch.bmm(K, K)                                              # (B, 3, 3)
    I  = torch.eye(3, device=phi.device).unsqueeze(0).expand(B, -1, -1)

    sin_t = torch.sin(theta).unsqueeze(-1)                            # (B, 1, 1)
    cos_t = torch.cos(theta).unsqueeze(-1)

    R = I + sin_t * K + (1 - cos_t) * K2                             # Rodrigues
    return R


def rotation_matrix_to_axis_angle(R):
    """
    SO(3) 对数映射：从旋转矩阵到轴角向量。

    等价于 Log: SO(3) → so(3) ≅ R³
    ω = θ/(2 sin θ) · (R - Rᵀ)∨   其中 θ = arccos((tr(R)-1)/2)

    Args:
        R: (B, 3, 3) 旋转矩阵
    Returns:
        phi: (B, 3) 轴角向量
    """
    B = R.shape[0]
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]                       # (B,) trace
    tr_clamped = torch.clamp(tr, -1 + 1e-6, 3 - 1e-6)               # 防数值溢出
    theta = torch.acos((tr_clamped - 1) / 2)                         # (B,) 旋转角

    # 小角度处理: sin(θ)/θ → 1
    sin_theta = torch.sin(theta).clamp(min=1e-8)
    coeff = theta / (2 * sin_theta)                                  # θ/(2 sin θ)

    # (R - Rᵀ)∨ = [R₃₂-R₂₃, R₁₃-R₃₁, R₂₁-R₁₂]
    phi = torch.zeros(B, 3, device=R.device)
    phi[:, 0] = coeff * (R[:, 2, 1] - R[:, 1, 2])                    # ω_x
    phi[:, 1] = coeff * (R[:, 0, 2] - R[:, 2, 0])                    # ω_y
    phi[:, 2] = coeff * (R[:, 1, 0] - R[:, 0, 1])                    # ω_z
    return phi


def sample_igso3_tangent(scale):
    """
    从 IGSO(3)(I, ε) 采样，使用切线空间高斯近似。

    对于小尺度 ε: IGSO(3)(I, ε) ≈ Exp( N(0, 2ε·I) )
    参考: GDN 论文公式(6), Leach et al. 2022 "Denoising Diffusion on SO(3)"

    Args:
        scale: (B,) tensor 或 Python float，IGSO(3) 尺度参数 ε
    Returns:
        R: (B, 3, 3) 旋转矩阵
    """
    if isinstance(scale, torch.Tensor):
        B = scale.shape[0]
        device = scale.device
        std = torch.sqrt(2 * scale + 1e-8)                           # (B,) 或标量
    else:
        # 单标量模式（推理时可能用到）
        B = None  # 需要调用者补充
        device = None
        std = math.sqrt(2 * scale + 1e-8)

    log_r = torch.randn(B, 3, device=device) * std.unsqueeze(-1) if isinstance(std, torch.Tensor) and std.dim() > 0 \
        else torch.randn(B, 3, device=device) * std
    return axis_angle_to_rotation_matrix(log_r)


# ============================================================
# CRPS 损失函数 —— 一元高斯闭式解（Gneiting & Raftery 2007）
# ============================================================

def crps_gaussian(mu, log_var, y):
    """
    CRPS（Continuous Ranked Probability Score）对一元高斯分布的闭式解。

    公式：CRPS = σ · [z·(2Φ(z)-1) + 2φ(z) - 1/√π]
    其中 z = (y - μ) / σ,  Φ = 标准正态 CDF,  φ = 标准正态 PDF

    与 MSE 的关键区别：CRPS 是 strictly proper scoring rule ——
    预测真实分布时 CRPS 最小，迫使网络同时学习 μ 和 σ²。

    Args:
        mu:      (B, D)  预测均值
        log_var: (B, D)  预测 log(σ²)
        y:       (B, D)  目标值
    Returns:
        crps: 标量，逐元素 CRPS 的均值
    """
    sigma = torch.exp(0.5 * log_var).clamp(min=1e-6, max=1e2)  # (B, D)
    z = (y - mu) / sigma                                        # (B, D)

    # 标准正态 CDF: Φ(z) = 0.5 * (1 + erf(z / √2))
    phi = 0.5 * (1 + torch.erf(z / math.sqrt(2)))

    # 标准正态 PDF: φ(z) = exp(-z²/2) / √(2π)
    pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)

    crps = sigma * (z * (2 * phi - 1) + 2 * pdf - 1 / math.sqrt(math.pi))
    return crps.mean()


# ============================================================
# DDPM 线性噪声调度
# ============================================================

def linear_diffusion_schedule(betas, T):
    """β_t 线性调度 → α_t, ᾱ_t, 反向步各项系数。

    Args:
        betas: [β_start, β_end]  如 [1e-4, 0.02]
        T:     扩散总步数
    Returns:
        dict: alpha_t, oneover_sqrta, sqrt_beta_t, alphabar_t,
              sqrtab, sqrtmab, mab_over_sqrtmab  —— 均为 (T+1,) 或 (T,) 张量
    """
    beta_t = (betas[1] - betas[0]) * torch.arange(0, T + 1, dtype=torch.float32) / T + betas[0]
    sqrt_beta_t = torch.sqrt(beta_t)
    alpha_t = 1 - beta_t
    alphabar_t = torch.cumsum(torch.log(alpha_t), dim=0).exp()
    sqrtab = torch.sqrt(alphabar_t)
    return {
        "alpha_t": alpha_t,                                  # (T+1,)
        "oneover_sqrta": 1 / torch.sqrt(alpha_t),            # (T+1,)
        "sqrt_beta_t": sqrt_beta_t,                          # (T+1,)
        "alphabar_t": alphabar_t,                            # (T+1,)
        "sqrtab": sqrtab,                                    # (T+1,)
        "sqrtmab": torch.sqrt(1 - alphabar_t),               # (T+1,)
        "mab_over_sqrtmab": (1 - alpha_t) / torch.sqrt(1 - alphabar_t + 1e-8),  # (T+1,)
    }


def cosine_diffusion_schedule(T, s=0.008):
    """余弦噪声调度（GDN / improved DDPM 使用）。

    ᾱ_t = cos²( (t/T + s)/(1+s) · π/2 )
    相比线性调度，中等噪声区步数更多，对 SO(3) 精细去噪更友好。

    Args:
        T: 扩散总步数
        s: 稳定偏移量（默认 0.008，防止首步方差过大）
    Returns:
        dict: 与 linear_diffusion_schedule 相同结构的系数张量
    """
    steps = torch.arange(0, T + 1, dtype=torch.float32) / T
    alphabar_t = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2   # (T+1,)

    # β_t = 1 - ᾱ_t / ᾱ_{t-1}
    beta_t = torch.zeros(T + 1)
    beta_t[1:] = 1 - alphabar_t[1:] / (alphabar_t[:-1] + 1e-8)
    beta_t = torch.clamp(beta_t, max=0.999)

    alpha_t = 1 - beta_t                                              # (T+1,)
    sqrt_beta_t = torch.sqrt(beta_t)
    sqrtab = torch.sqrt(alphabar_t)

    return {
        "alpha_t": alpha_t,
        "oneover_sqrta": 1 / torch.sqrt(alpha_t),
        "sqrt_beta_t": sqrt_beta_t,
        "alphabar_t": alphabar_t,
        "sqrtab": sqrtab,
        "sqrtmab": torch.sqrt(1 - alphabar_t),
        "mab_over_sqrtmab": (1 - alpha_t) / torch.sqrt(1 - alphabar_t + 1e-8),
    }


# ============================================================
# DenseFusion 轻量模块（仅用于 Affordance 预测）
# ============================================================

class DenseFusionOnly(nn.Module):
    """点云+文本特征轻量融合，无 Transformer。"""
    def __init__(self, point_dim=512, text_dim=512, hidden_dim=256, drop_prob=0.1):
        super().__init__()
        self.fuse_mlp = nn.Sequential(
            nn.Linear(point_dim + text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(hidden_dim, point_dim)
        )

    def forward(self, point_features, text_features):
        B, N, _ = point_features.shape
        text_repeat = text_features.unsqueeze(1).repeat(1, N, 1)
        return self.fuse_mlp(torch.cat([point_features, text_repeat], dim=-1))


# ============================================================
# 检测-扩散模型（IGSO(3) 旋转 + DDPM 平移 + CRPS + GeometricRefinement）
# ============================================================

class DetectionDiffusion(nn.Module):
    """
    PointNet++ 提取特征 → GeometricRefinement 几何修正 →
    DenseFusion 做 Affordance + PoseNet 做位姿扩散。

    扩散策略（GDN 风格：SO(3) 上 IGSO(3) + R³ 上标准 DDPM）：
      旋转（SO(3) 流形）：
        正向：R_i = R̄ · Exp(√ᾱ_i · Log(R₀))  其中 R̄ ~ IGSO(3)(I, √(1-ᾱ_i))
        目标：ε_rot = Log(R̄) / √(1-ᾱ_i)  （切线空间归一化噪声）
        反向：R_{i-1} ~ IGSO(3)(Exp(μ_aa), β̃_i)
      平移（R³ 欧氏，不变）：
        正向：t_i = √ᾱ_i · t₀ + √(1-ᾱ_i) · ε^T
        目标：ε^T = ε^T（噪声预测）
        反向：标准 DDPM
      损失：CRPS（一元高斯闭式解）
    """

    def __init__(self, betas, n_T, device, background_text, drop_prob=0.01,
                 afford_dropout_warmup=30, afford_dropout_start=0.5,
                 geo_k=5, schedule='cosine', d_model=128, num_layers=2,
                 nhead=4, clip_model_path=None):
        """
        Args:
            betas:                    [β_start, β_end]  线性调度用；cosine 调度时忽略
            n_T:                      扩散总步数
            device:                   设备
            background_text:          背景文本（CFG 无条件分支用）
            drop_prob:                CFG 条件丢弃概率
            afford_dropout_warmup:    阶梯衰减总 epoch 数（默认 50）
            afford_dropout_start:     前半段丢弃概率（默认 1.0 = 完全屏蔽）
            geo_k:                    GeometricRefinement Top-K 数量（默认 5）
            schedule:                 'cosine'（默认，GDN风格）或 'linear'
        """
        super().__init__()
        self.posenet = PoseNet(d_model=d_model, num_layers=num_layers, nhead=nhead)
        self.pointnetplusplus = PointNetPlusPlus()
        self.geometric_refinement = GeometricRefinement(K=geo_k)
        self.affordance_fusion = DenseFusionOnly(drop_prob=drop_prob)
        self.text_encoder = TextEncoder(device=device, checkpoint_path=clip_model_path)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # ---- 噪声调度 ----
        if schedule == 'cosine':
            schedule_dict = cosine_diffusion_schedule(n_T)
        else:
            schedule_dict = linear_diffusion_schedule(betas, n_T)
        for k, v in schedule_dict.items():
            self.register_buffer(k, v)

        # ---- IGSO(3) 后验尺度 β̃_t = (1-ᾱ_{t-1})/(1-ᾱ_t) · β_t ----
        # β̃_1 = 0（最后一步无噪声），β̃_T 最大
        beta_raw = 1 - self.alpha_t                                      # (T+1,)
        beta_tilde = torch.zeros(n_T + 1, device=device)
        beta_tilde[1:] = ((1 - self.alphabar_t[:-1])
                          / (1 - self.alphabar_t[1:] + 1e-8)
                          * beta_raw[1:])
        self.register_buffer('beta_tilde', beta_tilde)                  # (T+1,)

        self.n_T = n_T
        self.device = device
        self.background_text = background_text
        self.drop_prob = drop_prob

        # ---- Affordance 特征 warmup 调度 ----
        self.afford_dropout_warmup = afford_dropout_warmup
        self.afford_dropout_start = afford_dropout_start
        self.current_epoch = 0

    # ========================================
    # Affordance 特征 warmup 调度
    # ========================================

    def set_epoch(self, epoch):
        """训练循环每 epoch 调用，注入当前 epoch 用于 warmup dropout 调度。"""
        self.current_epoch = epoch

    def _get_afford_dropout_rate(self):
        """
        阶梯衰减（三档）：
          前半段: start（默认 1.0 = 完全屏蔽 affordance）
          后半段: start / 2（0.5 = 部分引入场景上下文）
          warmup 后: 0.0（正常训练）
        """
        if self.afford_dropout_warmup <= 0 or not self.training:
            return 0.0
        if self.current_epoch >= self.afford_dropout_warmup:
            return 0.0
        half = self.afford_dropout_warmup / 2
        if self.current_epoch < half:
            return self.afford_dropout_start          # 前半：完全屏蔽
        else:
            return self.afford_dropout_start * 0.5    # 后半：半屏蔽

    # ========================================
    # 训练前向（IGSO(3) 旋转 + DDPM 平移）
    # ========================================

    def forward(self, xyz, affordance_label, g,
                text_feat_fore, text_feat_back):
        """
        Args:
            xyz:              (B, N, 3) 点云
            affordance_label: (B,) 标签
            g:                (B, 6)  gt 位姿 (axis-angle rotation 3 + translation 3)
            text_feat_fore:   (B, 512) 预编码前景文本
            text_feat_back:   (B, 512) 预编码背景文本
        Returns:
            afford_loss: 标量
            pose_loss:   标量（旋转 CRPS + 平移 CRPS）
        """
        B = xyz.shape[0]

        # ---- 1. 点云特征提取 ----
        point_features, global_cloud_feat = self.pointnetplusplus(xyz)
        point_feat_afford = point_features.permute(0, 2, 1)  # (B, N, 512)

        # ---- 1.5. GeometricRefinement：逐点几何特征修正 ----
        point_feat_afford_refined = self.geometric_refinement(point_feat_afford)  # (B, N, 512)

        # ---- 2. Affordance 预测 + 损失（使用修正后的特征）----
        fused = self.affordance_fusion(point_feat_afford_refined, text_feat_fore)
        fused = fused.permute(0, 2, 1)
        text_all = torch.cat([text_feat_back.unsqueeze(1), text_feat_fore.unsqueeze(1)], dim=1)
        text_all_norm = F.normalize(text_all, dim=2)
        fused_norm = F.normalize(fused, dim=1)
        sim = torch.einsum('bij,bjk->bik', text_all_norm, fused_norm)
        afford_pred = F.log_softmax(self.logit_scale * sim, dim=1)
        afford_loss = F.nll_loss(afford_pred, affordance_label)

        # ---- 3. 置信度加权逐点特征（供 PoseNet 作为场景上下文）----
        with torch.no_grad():
            aff_probs = torch.exp(afford_pred)                       # (B, 2, N)
            aff_fore_prob = aff_probs[:, 1, :]                      # (B, N)
            weighted_feat = point_feat_afford_refined * aff_fore_prob.unsqueeze(-1)
            conf_point_feat = weighted_feat.sum(dim=1) / (
                aff_fore_prob.sum(dim=1, keepdim=True).clamp(min=1e-6)
            )  # (B, 512)

        # ---- Affordance warmup dropout ----
        drop_rate = self._get_afford_dropout_rate()
        if drop_rate > 0:
            mask = torch.bernoulli(
                torch.full((conf_point_feat.shape[0],), 1.0 - drop_rate,
                           device=conf_point_feat.device)
            ).unsqueeze(-1)  # (B, 1)
            conf_point_feat = conf_point_feat * mask

        # ---- 4. 随机采样扩散步 t ----
        t_step = torch.randint(1, self.n_T + 1, (B,), device=self.device)  # (B,)  [1, T]

        # ---- 5. 旋转 IGSO(3) + 平移 DDPM 加噪 ----
        # 平移噪声（标准 DDPM，不变）
        eps_trans = torch.randn(B, 3, device=self.device)                  # (B, 3)
        trans_noisy = (
            self.sqrtab[t_step, None] * g[:, 3:]                           # √ᾱ_t · t₀
            + self.sqrtmab[t_step, None] * eps_trans                       # + √(1-ᾱ_t) · ε^T
        )

        # 旋转噪声：IGSO(3) 一步采样（GDN 方式）
        # R_i = R̄ · Exp(√ᾱ_i · Log(R₀))  其中 R̄ ~ IGSO(3)(I, √(1-ᾱ_i))
        phi0 = g[:, :3]                                                     # (B, 3) gt轴角
        R0 = axis_angle_to_rotation_matrix(phi0)                            # (B, 3, 3)
        R0_scaled = axis_angle_to_rotation_matrix(                          # λ(√ᾱ, R₀) = Exp(√ᾱ·Log(R₀))
            self.sqrtab[t_step, None] * phi0                                # (B, 3)
        )
        R_noise_direct = sample_igso3_tangent(self.sqrtmab[t_step])         # R̄ ~ IGSO(3)(I, √(1-ᾱ))
        R_noisy = torch.bmm(R_noise_direct, R0_scaled)                      # R_i = R̄ · λ(√ᾱ, R₀)
        phi_noisy = rotation_matrix_to_axis_angle(R_noisy)                 # Log(R_i) → (B, 3)

        # 训练目标噪声：ε_rot = Log(R̄) / √(1-ᾱ_i)
        eps_rot = rotation_matrix_to_axis_angle(R_noise_direct) \
                  / self.sqrtmab[t_step, None]                              # (B, 3)

        # ---- 6. 拼接输入和目标 ----
        g_input  = torch.cat([phi_noisy, trans_noisy], dim=1)              # (B, 6) 带噪位姿
        g_target = torch.cat([eps_rot, eps_trans], dim=1)                  # (B, 6) 噪声目标

        # ---- 7. CFG 条件丢弃 ----
        context_mask = torch.bernoulli(
            torch.zeros(B, 1, device=self.device) + 1 - self.drop_prob
        )  # (B, 1)

        # ---- 8. PoseNet 概率预测 + CRPS 损失 ----
        if conf_point_feat.dim() == 1:
            conf_point_feat = conf_point_feat.unsqueeze(0)
        cloud_aug = torch.cat([global_cloud_feat, conf_point_feat], dim=1)  # (B, 1536)

        mu, log_var = self.posenet(
            g_input, cloud_aug, text_feat_fore,
            context_mask, t_step.float() / self.n_T
        )                                                            # (B,6), (B,6)

        # 旋转 CRPS（预测噪声 ε^R，小向量无周期性问题）
        rot_loss = crps_gaussian(mu[:, :3], log_var[:, :3], g_target[:, :3])
        # 平移 CRPS（预测噪声 ε^T）
        trans_loss = crps_gaussian(mu[:, 3:], log_var[:, 3:], g_target[:, 3:])
        pose_loss = rot_loss + trans_loss

        return afford_loss, pose_loss

    # ========================================
    # 推理：Affordance 检测 + IGSO(3) 旋转 + DDPM 平移扩散采样
    # ========================================

    @torch.no_grad()
    def detect_and_sample(self, xyz, text, n_sample, guide_w1, guide_w2):
        """
        SO(3) 上 IGSO(3) 后验 + R³ 上 DDPM 后验反向采样。

        Args:
            xyz:       (1, N, 3) 输入点云
            text:      提示文本
            n_sample:  采样数量
            guide_w1:  CFG 权重（平移）
            guide_w2:  CFG 权重（旋转）
        Returns:
            afford_result: (1,)  affordance 标签
            poses:         (n_sample, 6)  前三轴角 + 后三平移
        """
        # === 阶段 1: 特征提取 + GeometricRefinement + Affordance 预测 ===
        point_features, c = self.pointnetplusplus(xyz)
        point_feat_a = point_features.permute(0, 2, 1)

        # GeometricRefinement：逐点几何特征修正
        point_feat_a_refined = self.geometric_refinement(point_feat_a)  # (1, N, 512)

        text_feat_fore = self.text_encoder(text)
        text_feat_back = self.text_encoder([self.background_text] * 1)

        fused = self.affordance_fusion(point_feat_a_refined, text_feat_fore).permute(0, 2, 1)
        text_all = torch.cat([text_feat_back.unsqueeze(1), text_feat_fore.unsqueeze(1)], dim=1)
        text_all_norm = F.normalize(text_all, dim=2)
        fused_norm = F.normalize(fused, dim=1)
        sim = torch.einsum('bij,bjk->bik', text_all_norm, fused_norm)
        afford_logits = F.log_softmax(self.logit_scale * sim, dim=1)
        afford_result = np.argmax(afford_logits.cpu().numpy(), axis=1)

        # 置信度加权逐点特征
        aff_probs = torch.exp(afford_logits)
        aff_fore_prob = aff_probs[:, 1, :]
        weighted_feat = point_feat_a_refined * aff_fore_prob.unsqueeze(-1)
        conf_point_feat = weighted_feat.sum(dim=1) / (
            aff_fore_prob.sum(dim=1, keepdim=True).clamp(min=1e-6)
        )  # (1, 512)

        # === 阶段 2: 初始化 ===
        # 旋转：均匀 SO(3) 采样（N(0,I) 轴角 → Exp → 近似均匀），平移：N(0,I)
        g_i = torch.randn(n_sample, 6, device=self.device)                 # (n, 6)
        # 将旋转部分映射到 SO(3)（保持流形一致性）
        R_init = axis_angle_to_rotation_matrix(g_i[:, :3])                  # (n, 3, 3)
        g_i[:, :3] = rotation_matrix_to_axis_angle(R_init)                 # 确保初始在 SO(3) 上

        # === 阶段 3: CFG 公共量 ===
        if c.dim() == 1:
            c = c.unsqueeze(0)                                             # (1024,) → (1, 1024)
        if conf_point_feat.dim() == 1:
            conf_point_feat = conf_point_feat.unsqueeze(0)                 # (512,) → (1, 512)
        cloud_aug = torch.cat([c, conf_point_feat], dim=1)                 # (1, 1536)

        c_2n  = cloud_aug.repeat(n_sample, 1).repeat(2, 1)                # (2n, 1536)
        t_2n  = text_feat_fore.repeat(n_sample, 1).repeat(2, 1)           # (2n, 512)
        context_mask = torch.ones(n_sample, 1, device=self.device).repeat(2, 1)
        context_mask[n_sample:] = 0.0

        # === 阶段 4: IGSO(3) 旋转 + DDPM 平移反向 T → 1 ===
        for i in range(self.n_T, 0, -1):
            t_norm = torch.full((n_sample * 2,), i / self.n_T, device=self.device)
            g_double = g_i.repeat(2, 1)                                     # (2n, 6)

            # 概率预测 + 分布采样
            mu, log_var = self.posenet(g_double, c_2n, t_2n, context_mask, t_norm)
            sigma = torch.exp(0.5 * log_var).clamp(min=1e-6)               # (2n, 6)
            eps_sampled = mu + torch.randn_like(mu) * sigma                # (2n, 6)

            eps_cond   = eps_sampled[:n_sample]                            # (n, 6)
            eps_uncond = eps_sampled[n_sample:]                            # (n, 6)


            
            # CFG
            eps_guided = (guide_w2 * eps_cond + (1 - guide_w2) * eps_uncond)  # 旋转用 guide_w2
            eps_guided[:, 3:] = (
                guide_w1 * eps_cond[:, 3:]
                + (1 - guide_w1) * eps_uncond[:, 3:]
            )                                                              # 平移用 guide_w1

            coeff = self.mab_over_sqrtmab[i]                                # (1-α_i) / √(1-ᾱ_i)

            # ---- 旋转：IGSO(3) 后验采样 ----
            # 切线空间均值 μ_aa = 1/√α_i · (Log(R_i) - coeff · ε̂_rot)
            phi_i = g_i[:, :3]                                              # (n, 3) 当前旋转轴角
            mu_aa = self.oneover_sqrta[i] * (phi_i - coeff * eps_guided[:, :3])

            # 后验尺度 Σ_i = β̃_i
            Sigma_rot = self.beta_tilde[i]                                  # 标量（i=1时 β̃=0，无噪声）

            # R_{i-1} ~ IGSO(3)(Exp(μ_aa), Σ_i)
            # 采样：R_noise · Exp(μ_aa)  其中 R_noise ~ IGSO(3)(I, Σ_i)
            R_noise = sample_igso3_tangent(
                torch.full((n_sample,), Sigma_rot, device=self.device)
            )                                                               # (n, 3, 3)
            R_mean  = axis_angle_to_rotation_matrix(mu_aa)                  # (n, 3, 3)
            R_new   = torch.bmm(R_noise, R_mean)                            # R_{i-1} (n, 3, 3)
            phi_new = rotation_matrix_to_axis_angle(R_new)                  # (n, 3)

            # ---- 平移：标准 DDPM（不变） ----
            # z_t = torch.randn(n_sample, 3, device=self.device) if i > 1 \
            #     else torch.zeros(n_sample, 3, device=self.device)
            trans_new = (
                self.oneover_sqrta[i] * (g_i[:, 3:] - coeff * eps_guided[:, 3:])
                #+ self.sqrt_beta_t[i] * z_t
            )

            g_i = torch.cat([phi_new, trans_new], dim=1)                    # (n, 6)

        return afford_result, g_i.cpu().numpy()
