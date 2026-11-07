import torch
import torch.nn as nn
import open_clip
import math
import torch.nn.functional as F
from .pointnet_util import PointNetSetAbstractionMsg, PointNetSetAbstraction, PointNetFeaturePropagation
from einops.layers.torch import Rearrange

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Sinusoidal positional encoding for diffusion time steps.
    Generates frequency-based embeddings to inject temporal information.
    """
    def __init__(self, dim, scale=1.0):
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, time):
        """
        Args:
            time: Diffusion timesteps, shape [B]
        Returns:
            Time embeddings, shape [B, dim]
        """
        time = time * self.scale
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1 + 1e-5)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time.unsqueeze(-1) * embeddings.unsqueeze(0)
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings.squeeze(1)  # [B, dim]

    def __len__(self):
        return self.dim
    

class TimeNet(nn.Module):
    """
    MLP-based time embedding network for diffusion models.
    Maps raw timestep values to high-dimensional feature space.
    """
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
    def forward(self, t):
        return self.net(t)
   

class TextEncoder(nn.Module):
    """
    CLIP-based text encoder for text prompt feature extraction.
    Freezes pre-trained weights to avoid overfitting.
    """
    def __init__(self, device, checkpoint_path=None):
        super(TextEncoder, self).__init__()
        self.device = device
        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=False, device=self.device
        )
        
        # Load local pre-trained CLIP weights
        if checkpoint_path is None:
            raise ValueError(
                "CLIP checkpoint is required. Set model.clip_model_path or "
                "the PTN_CLIP_WEIGHTS environment variable."
            )
        state_dict = torch.load(
            checkpoint_path, map_location=self.device, weights_only=True
        )
        self.clip_model.load_state_dict(state_dict)

        # Freeze all CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

    def train(self, mode=True):
        # The encoder is frozen and must remain in evaluation mode even when
        # the parent PTN-Net module enters training mode.
        super().train(False)
        self.clip_model.eval()
        return self

    def forward(self, texts):
        """
        Args:
            texts: Single string or list of text prompts
        Returns:
            CLIP text features, shape [B, 512]
        """
        with torch.no_grad():
            tokenizer = open_clip.get_tokenizer("ViT-B-32")
            tokens = tokenizer(texts).to(self.device)
            text_features = self.clip_model.encode_text(tokens).to(self.device)
        return text_features.detach()


class PointNetPlusPlus(nn.Module):
    """
    PointNet++ encoder for point cloud feature extraction.
    Combines set abstraction and feature propagation for hierarchical feature learning.
    """
    def __init__(self):
        super(PointNetPlusPlus, self).__init__()
        self.sa1 = PointNetSetAbstractionMsg(512, [0.1, 0.2, 0.4], [
                                             32, 64, 128], 3, [[32, 32, 64], [64, 64, 128], [64, 96, 128]])
        self.sa2 = PointNetSetAbstractionMsg(
            128, [0.4, 0.8], [64, 128], 128+128+64, [[128, 128, 256], [128, 196, 256]])
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=None, nsample=None, in_channel=512 + 3, mlp=[256, 512, 1024], group_all=True)
        
        self.fp3 = PointNetFeaturePropagation(in_channel=1536, mlp=[256, 256])
        self.fp2 = PointNetFeaturePropagation(in_channel=576, mlp=[256, 128])
        self.fp1 = PointNetFeaturePropagation(in_channel=134, mlp=[128, 128])

        self.conv1 = nn.Conv1d(128, 512, 1)
        self.bn1 = nn.BatchNorm1d(512)

    def forward(self, xyz):
        """
        Args:
            xyz: Input point cloud, shape [B, N, 3]
        Returns:
            point_features: Per-point features, shape [B, 512, N]
            global_feature: Global cloud feature, shape [B, 1024]
        """
        xyz = xyz.contiguous().transpose(1, 2)
        l0_xyz = xyz
        l0_points = xyz
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        global_feature = l3_points.squeeze()

        # Feature Propagation layers
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, torch.cat(
            [l0_xyz, l0_points], 1), l1_points)
        point_features = self.bn1(self.conv1(l0_points))
        return point_features, global_feature
    

class TransformerBlock(nn.Module):
    """
    Transformer block with self-attention + MLP architecture.
    Used for independent feature encoding in the pose estimation pipeline.
    """
    def __init__(self, d_model=128, nhead=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        
        # MLP feed-forward branch
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model, d_model)
        )
        
    def forward(self, x, qk):
        """
        Args:
            x: Input sequence features, shape [B, Seq_len, D]
        Returns:
            Encoded features, shape [B, Seq_len, D]
        """
        # Self-attention
        residual = x
        x = self.norm1(x)
        x_self, _ = self.self_attn(x, x, x)
        x = residual + x_self
        
        residual = x
        x_cross = self.norm1(x)
        x_cross, _ = self.cross_attn(x_cross, qk, qk)
        x = residual + x_cross

        # MLP
        residual = x
        x = self.norm2(x)
        x = residual + self.mlp(x)
        return x



# ============================================================
# GeometricRefinement：逐点几何特征修正（Top-K 余弦相似度平均）
# ============================================================

class GeometricRefinement(nn.Module):
    """
    基于逐点余弦相似度的 Top-K 特征聚合模块。

    对每个点的特征向量，计算其与所有其他点的余弦相似度，取相似度最高的 K 个点
    （含自身），用它们的特征向量平均值替代原始特征。

    Args:
        K: Top-K 数量（默认 5，包含自身）
    """
    def __init__(self, K=5):
        super().__init__()
        self.K = K

    def forward(self, point_features):
        """
        Args:
            point_features: (B, N, D) 逐点特征
        Returns:
            refined: (B, N, D) 修正后的逐点特征
        """
        B, N, D = point_features.shape

        # 1. L2 归一化 → 余弦相似度矩阵
        feat_norm = F.normalize(point_features, dim=-1)              # (B, N, D)
        sim_matrix = torch.bmm(feat_norm, feat_norm.transpose(1, 2)) # (B, N, N)

        # 2. Top-K 索引（含自身，对角线上相似度=1，必在前K）
        _, topk_idx = torch.topk(sim_matrix, k=min(self.K, N), dim=-1)  # (B, N, K)

        # 3. 用高级索引直接收集 Top-K 特征，避免物化 (B, N, N, D) 中间张量
        K = topk_idx.shape[-1]  # = min(self.K, N)，与 topk 一致
        batch_idx = torch.arange(B, device=point_features.device).view(B, 1, 1).expand(-1, N, K)  # (B, N, K)
        topk_feat = point_features[batch_idx, topk_idx]  # (B, N, K, D)

        # 4. 平均聚合
        refined = topk_feat.mean(dim=2)  # (B, N, D)
        return refined


class PoseNet(nn.Module):
    """
    Probabilistic diffusion pose estimation — univariate Gaussian parameterization.
    Replaces deterministic noise prediction with distribution parameterization:
    each dimension independently predicts μ and log(σ²).
    Training: CRPS (Continuous Ranked Probability Score) replaces MSE.
    Inference: ε ~ N(μ, diag(σ²)), stochastic sampling from predicted distribution.

    Token sequences:
        x1: [cloud+conf, g, time]   (3 tokens, cross-attn from x2)
        x2: [text, g, time]          (3 tokens, cross-attn from x1)
    """
    def __init__(self, d_model=128, num_layers=2, nhead=4):
        super().__init__()
        # Feature embedding layers
        self.cloud_embed = nn.Sequential(nn.Linear(1024 + 512, d_model), nn.LayerNorm(d_model))
        self.text_embed = nn.Sequential(nn.Linear(512, d_model), nn.LayerNorm(d_model))
        self.g_embed = nn.Sequential(nn.Linear(6, d_model), nn.LayerNorm(d_model))
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(d_model // 2),
            nn.Linear(d_model // 2, d_model)
        )

        # Transformer encoders
        self.transformer1 = nn.ModuleList(
            [TransformerBlock(d_model, nhead) for _ in range(num_layers)]
        )
        self.transformer2 = nn.ModuleList(
            [TransformerBlock(d_model, nhead) for _ in range(num_layers)]
        )

        # === Dual-branch probabilistic heads: each outputs μ(6D) + log_var(6D) ===
        self.mu_head1 = nn.Linear(3 * d_model, 6)       # cloud branch μ
        self.mu_head2 = nn.Linear(3 * d_model, 6)       # text  branch μ
        self.logvar_head1 = nn.Linear(3 * d_model, 6)   # cloud branch log(σ²)
        self.logvar_head2 = nn.Linear(3 * d_model, 6)   # text  branch log(σ²)

        # log_var head bias init to -2.0 → σ ≈ exp(-1.0) ≈ 0.37 (reasonable initial noise scale)
        nn.init.constant_(self.logvar_head1.bias, -2.0)
        nn.init.constant_(self.logvar_head2.bias, -2.0)

        # === Joint gating: bilateral concat → single layer → sigmoid → w & (1-w) ===
        self.joint_gate = nn.Linear(6 * d_model, 6)     # sees both branches, outputs per-dim weight

    def forward(self, g, c, t, context_mask, _t):
        """
        Args:
            g:            Noisy 6D pose, [B, 6]  (axis-angle 3 + translation 3)
            c:            Point cloud global feature, [B, 1536] (1024 + 512 conf)
            t:            Text feature, [B, 512]
            context_mask: 0/1 mask, [B, 1]
            _t:           Normalized time step, [B]
        Returns:
            mu:      Predicted noise mean,      [B, 6]
            log_var: Predicted noise log-variance, [B, 6]  (σ² = exp(log_var))
        """
        g = g.float()

        # ===== 1. Embeddings =====
        c_emb    = self.cloud_embed(c * context_mask).unsqueeze(1)   # [B, 1, d]
        t_emb    = self.text_embed(t * context_mask).unsqueeze(1)    # [B, 1, d]
        g_emb    = self.g_embed(g).unsqueeze(1)                      # [B, 1, d]
        time_emb = self.time_embed(_t).unsqueeze(1)                  # [B, 1, d]

        # ===== 2. Build token sequences =====
        x1  = torch.cat([c_emb, g_emb, time_emb], dim=1)            # [B, 3, d]
        x2  = torch.cat([t_emb, g_emb, time_emb], dim=1)            # [B, 3, d]
        qk1 = torch.cat([t_emb, g_emb, time_emb], dim=1)            # x1's cross-attn source
        qk2 = torch.cat([c_emb, g_emb, time_emb], dim=1)            # x2's cross-attn source

        # ===== 3. Transformer encoding =====
        for block1, block2 in zip(self.transformer1, self.transformer2):
            x1 = block1(x1, qk1)
            x2 = block2(x2, qk2)

        # ===== 4. Dual-branch probabilistic prediction + sigmoid gate fusion =====
        x1_flat = x1.flatten(1)                                      # [B, 3*d]
        x2_flat = x2.flatten(1)                                      # [B, 3*d]

        # Each branch predicts μ and log_var
        mu1 = self.mu_head1(x1_flat)                                 # [B, 6]
        mu2 = self.mu_head2(x2_flat)                                 # [B, 6]
        lv1 = self.logvar_head1(x1_flat)                             # [B, 6]
        lv2 = self.logvar_head2(x2_flat)                             # [B, 6]

        # Joint gating: bilateral concat → single layer → sigmoid → w & (1-w)
        joint = torch.cat([x1_flat, x2_flat], dim=-1)                # [B, 6*d]
        w = torch.sigmoid(self.joint_gate(joint))                    # [B, 6] cloud branch weight
        # w ∈ (0,1): cloud权重越高，融合结果越偏向cloud分支的预测

        # Per-dim weighted fusion: mu = w·μ1 + (1-w)·μ2, log_var同理
        mu      = w * mu1 + (1 - w) * mu2                            # [B, 6]
        log_var = w * lv1 + (1 - w) * lv2                            # [B, 6]

        return mu, log_var
