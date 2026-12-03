"""
================================================================================
EfficientNetV2-LIP+CAB+LogitGate  [VERSION B+C+GR]
================================================================================

基于: Version_B+C_Seperate (V_B Lead-Identity + V_C Cross-Lead Attention)

核心改进——Logit-level Gating:
  在决策层对每个类别独立做注意力/直连路由:

    logits_gap = classifier_gap(x_gap)       ← 直连路径 (保护振幅)
    logits_attn = classifier_attn(x_attended) ← 注意力路径 (空间模式)
    gate = σ(Linear(concat(x_gap, x_attended)))  → (B, 77) 每类独立门控
    output = gate · logits_attn + (1-gate) · logits_gap

  与之前的 Feature-level Gating 的根本区别:

    旧方案 (移除):
      gate = σ(Linear(x_gap))         → (B, 640) 特征级
      output = gate·x_attended + (1-gate)·x_gap → classifier → loss
      问题: 640维不知道自己在控制什么，梯度从77类间接回传

    新方案:
      gate = σ(Linear(concat(x_gap, x_attended))) → (B, 77) 类别级
      output = gate·logits_attn + (1-gate)·logits_gap
      每个 gate 值直接对应一个临床诊断:
        gate["ST elevation (anterior)"] ≈ 0.2 → 绕过注意力，保护振幅
        gate["Left axis deviation"]     ≈ 0.9 → 通过注意力，利用跨导联
        gate["Q wave (anterior)"]       ≈ 0.6 → 混合模式

参数量增加:
  classifier_gap: ~640*77 + 77 ≈ 49K  (Linear, 从零初始化)
  gate_net:       ~1280*77 + 77 ≈ 98K (Linear, 从零初始化)
      总计新增: ~147K (约 0.15M，相比旧方案的0.41M更轻量)
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
# 工具函数 (同基线)
# ============================================================
def _find_optimal_num_groups(num_channels):
    target_num_groups = num_channels // 2
    best_diff = num_channels
    best_divisor = 1
    for divisor in range(1, num_channels + 1):
        if num_channels % divisor == 0:
            diff = abs(divisor - target_num_groups)
            if diff < best_diff:
                best_diff = diff
                best_divisor = divisor
            elif diff == best_diff and divisor > best_divisor:
                best_divisor = divisor
    return best_divisor


# ============================================================
# 配置 (同基线)
# ============================================================
def get_backbone_config(variant):
    configs = {
        's_v2': {'width_coefficient': 1.0, 'depth_coefficient': 2.0},
        'm_v2': {'width_coefficient': 1.1, 'depth_coefficient': 2.1},
        'l_v2': {'width_coefficient': 1.2, 'depth_coefficient': 2.2},
    }
    return configs[variant]


def get_activation(name='relu'):
    activations = {
        'relu': nn.ReLU(),
        'swish': nn.SiLU(),
        'mish': nn.Mish(),
        'selu': nn.SELU(),
        'gelu': nn.GELU(),
        'leaky_relu': nn.LeakyReLU(0.01),
    }
    return activations[name]


class CustomNorm(nn.Module):
    def __init__(self, num_features, norm_type="batch"):
        super().__init__()
        if norm_type == "batch":
            self.norm = nn.BatchNorm1d(num_features)
        elif norm_type == "group":
            optimal_groups = _find_optimal_num_groups(num_features)
            self.norm = nn.GroupNorm(num_groups=optimal_groups, num_channels=num_features)
        elif norm_type == "layer":
            self.norm = nn.LayerNorm(normalized_shape=[num_features])
        elif norm_type == "instance":
            self.norm = nn.InstanceNorm1d(num_features)
        else:
            raise ValueError(f"Unsupported norm_type {norm_type}")
    def forward(self, x):
        return self.norm(x)


class SEBlock(nn.Module):
    def __init__(self, in_channels, reduced_dim, activation_func):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, reduced_dim, 1),
            activation_func,
            nn.Conv1d(reduced_dim, in_channels, 1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.se(x)


class StochasticDepth(nn.Module):
    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if self.training and self.drop_prob > 0.:
            keep_prob = 1 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
            random_tensor.floor_()
            return x / keep_prob * random_tensor
        return x


class FusedMBConv1d(nn.Module):
    """(同基线)"""
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 activation='relu', use_se=False, se_ratio=4,
                 dropout_rate=0.0, stochastic_depth_prob=0.0, norm_type="batch"):
        super().__init__()
        self.use_residual = in_channels == out_channels and stride == 1
        activation_func = get_activation(activation)
        self.fused_conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size,
                      stride=stride, padding=kernel_size // 2, bias=False),
            CustomNorm(out_channels, norm_type),
            activation_func,
        )
        self.se = (
            SEBlock(out_channels, max(1, int(out_channels // se_ratio)), activation_func)
            if use_se else nn.Identity()
        )
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.stochastic_depth = (
            StochasticDepth(stochastic_depth_prob) if self.use_residual else nn.Identity()
        )

    def forward(self, x):
        # (B, in, T) → (B, out, T/stride)
        identity = x if self.use_residual else None
        x = self.fused_conv(x)          # 融合卷积 (Conv+Norm+激活)
        x = self.se(x)                  # 通道注意力 (SE 压缩激励)
        x = self.dropout(x)
        if self.use_residual:
            x = self.stochastic_depth(x) + identity  # 残差 + 随机深度
        return x


class MBConv1d(nn.Module):
    """(同基线)"""
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 expansion=1, activation='relu', use_se=False, se_ratio=4,
                 dropout_rate=0.0, stochastic_depth_prob=0.0, norm_type="batch"):
        super().__init__()
        self.use_residual = in_channels == out_channels and stride == 1
        activation_func = get_activation(activation)
        mid_channels = in_channels * expansion

        self.expand_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, 1, bias=False),
            CustomNorm(mid_channels, norm_type),
            activation_func,
        ) if expansion > 1 else nn.Identity()

        self.depthwise_conv = nn.Sequential(
            nn.Conv1d(mid_channels, mid_channels, kernel_size,
                      stride=stride, padding=kernel_size // 2,
                      groups=mid_channels, bias=False),
            CustomNorm(mid_channels, norm_type),
            activation_func,
        )

        self.se = (
            SEBlock(mid_channels, max(1, int(mid_channels // se_ratio)), activation_func)
            if use_se else nn.Identity()
        )

        self.project_conv = nn.Sequential(
            nn.Conv1d(mid_channels, out_channels, 1, bias=False),
            CustomNorm(out_channels, norm_type),
        )

        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.stochastic_depth = (
            StochasticDepth(stochastic_depth_prob) if self.use_residual else nn.Identity()
        )

    def forward(self, x):
        # (B, in, T) → 扩展 → 深度卷积 → 压缩 → 投影 → (B, out, T/stride)
        identity = x if self.use_residual else None
        x = self.expand_conv(x)         # 1x1 扩展通道 (in → mid)
        x = self.depthwise_conv(x)      # 深度可分离卷积 (逐通道)
        x = self.se(x)                  # 通道注意力
        x = self.project_conv(x)        # 1x1 投影 (mid → out)
        x = self.dropout(x)
        if self.use_residual:
            x = self.stochastic_depth(x) + identity  # 残差 + 随机深度
        return x


# ============================================================
# PhysioAttentionBias (V_C 模块)
# ============================================================

class PhysioAttentionBias:
    """
    生成 12×12 的导联关系偏置矩阵。
    导联索引: 0:I, 1:II, 2:III, 3:aVR, 4:aVL, 5:aVF, 6:V1, 7:V2, 8:V3, 9:V4, 10:V5, 11:V6
    """
    LEAD_GROUPS = {
        'lateral':   [0, 4, 10, 11],   # I, aVL, V5, V6
        'inferior':  [1, 2, 5],        # II, III, aVF
        'septal':    [6, 7],           # V1, V2
        'anterior':  [8, 9],           # V3, V4
        'rightward': [3, 6],           # aVR, V1
    }
    MIRROR_PAIRS = [
        (0, 3), (1, 4), (2, 5), (6, 11), (7, 10),
    ]
    ADJACENT_PAIRS = [
        (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (1, 2), (0, 4),
    ]

    @classmethod
    def create_bias_matrix(cls, same_group_weight=3.0, mirror_weight=2.0,
                           adjacent_weight=1.0, num_leads=12):
        bias = torch.zeros(num_leads, num_leads)
        for group_name, leads in cls.LEAD_GROUPS.items():
            for i in leads:
                for j in leads:
                    if i != j:
                        bias[i, j] += same_group_weight
        for i, j in cls.MIRROR_PAIRS:
            bias[i, j] += mirror_weight
            bias[j, i] += mirror_weight
        for i, j in cls.ADJACENT_PAIRS:
            bias[i, j] += adjacent_weight
            bias[j, i] += adjacent_weight
        return bias


class CrossLeadAttentionBridge(nn.Module):
    """
    [VERSION_C-2] 真·跨导联注意力桥接层

    与旧版的根本区别:
      旧版输入 (B, 640) 是 GAP 之后的全局向量，12 个 token 由
      Linear(640 → 768) 学出来，token 与导联之间没有固定对应关系
      （存在置换对称），本质上是"在一个全局特征内部做 12 路分解"。
      新版输入 (B, 12, C_lead, T) 直接来自导联保留前端（lead_stage 的输出，
      12 组 × C_lead 通道），第 i 个 token 就是第 i 条导联的特征，
      生理偏置矩阵第一次与真实导联顺序严格对齐。

    数据流:
      (B, 12, C_lead, T)
        → 逐导联 token 编码器（权重跨导联共享，不混合导联）(B*12, d_model, T')
        → 时间维平均 → (B, 12, d_model)
        → LayerNorm → 多头自注意力(+生理偏置) → 残差
        → (B, 12*d_model) → Linear → (B, C_out)
        → 加上逐导联均值投影的全局残差
    """
    def __init__(self, C_out=640, lead_channels=16, d_model=64, num_heads=4,
                 num_leads=12, bias_config=None, freeze_bias=False,
                 norm_type='batch', activation='leaky_relu'):
        super().__init__()

        self.C_out = C_out
        self.lead_channels = lead_channels
        self.d_model = d_model
        self.num_leads = num_leads
        self.num_heads = num_heads

        # 逐导联 token 编码器: 输入是单条导联的 C_lead 通道时间序列,
        # 权重在 12 条导联之间共享, 全程不做跨导联混合.
        self.token_encoder = nn.Sequential(
            nn.Conv1d(lead_channels, d_model, kernel_size=5, stride=2,
                      padding=2, bias=False),
            CustomNorm(d_model, norm_type),
            get_activation(activation),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=1,
                      padding=2, bias=False),
            CustomNorm(d_model, norm_type),
            get_activation(activation),
        )

        self.lead_norm = nn.LayerNorm(d_model)

        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.cross_lead_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )

        if bias_config is not None:
            bias_matrix = PhysioAttentionBias.create_bias_matrix(
                same_group_weight=bias_config.get('same_group', 3.0),
                mirror_weight=bias_config.get('mirror', 2.0),
                adjacent_weight=bias_config.get('adjacent', 1.0),
                num_leads=num_leads,
            )
        else:
            bias_matrix = torch.zeros(num_leads, num_leads)

        if freeze_bias:
            self.register_buffer('attention_bias', bias_matrix)
        else:
            self.attention_bias = nn.Parameter(bias_matrix)

        self.lead_unprojection = nn.Linear(num_leads * d_model, C_out)
        # 全局残差: 12 条导联特征在 (导联, 时间) 上平均后投影到 C_out
        self.pool_proj = nn.Linear(lead_channels, C_out)

        # [VERSION_C-3] 深层全局残差: 把主干深层特征 (GAP 后, C_out 维) 注入
        # 注意力分支。零初始化, 训练起点与"纯跨导联"完全一致, 用多少深层
        # 信息由训练决定。V_C 预训练与 B+C 微调使用同一套语义, 权重可迁移。
        self.deep_proj = nn.Linear(C_out, C_out)
        nn.init.zeros_(self.deep_proj.weight)
        nn.init.zeros_(self.deep_proj.bias)

        self.dropout = nn.Dropout(0.1)

    def encode_tokens(self, x):
        """(B, 12, C_lead, T) → (B, 12, d_model)，逐导联编码后做时间平均。"""
        B, L, C, T = x.shape
        h = x.reshape(B * L, C, T)
        h = self.token_encoder(h)          # (B*12, d_model, T//2)
        h = h.mean(dim=-1)                 # (B*12, d_model)
        h = h.view(B, L, self.d_model)
        return self.lead_norm(h)

    def forward(self, x, x_gap=None):
        """
        Input:  x     (B, 12, C_lead, T) — 导联保留前端输出的逐导联特征
                x_gap (B, C_out)         — 主干深层特征, 可选, 走零初始化残差
        Output: (B, C_out)
        """
        B = x.shape[0]
        x_leads = self.encode_tokens(x)                    # (B, 12, d_model)

        attn_mask = self.attention_bias                    # (12, 12) 解剖先验
        x_attn, _ = self.cross_lead_attn(
            x_leads, x_leads, x_leads,
            attn_mask=attn_mask,
            average_attn_weights=True,
        )
        x_attn = x_attn + x_leads                          # 导联维残差

        x_flat = x_attn.reshape(B, self.num_leads * self.d_model)
        x_flat = self.dropout(x_flat)
        out = self.lead_unprojection(x_flat)

        # 全局残差: 逐导联特征先做 (导联, 时间) 平均再投影
        out = out + self.pool_proj(x.mean(dim=(1, 3)))

        # [VERSION_C-3] 深层全局残差 (零初始化, 初始时不改变输出)
        if x_gap is not None:
            out = out + self.deep_proj(x_gap)
        return out


# ============================================================
# [VERSION B+C+GR] 主模型
# ============================================================
class EfficientNet1DV2_LeadIdentityWithAttention(nn.Module):
    """
    [VERSION_B+C+GR] V_B (Lead-Identity) + V_C (True Cross-Lead Attention) + LogitGate

    前端: V_B 的 lead_stem → lead_stage → lead_fusion (导联保留式特征提取)
    主干: stages 3-7 (8 FusedMBConv + 24 MBConv, 共 32 blocks)
    后端: V_C 的真·跨导联注意力桥接 (token_i ≡ 导联 i，带生理学偏置)
    门控: Logit-level Gating — 77个类别各自独立的门控路由

    整体数据流:
      Input:    (B, 12, 2500)
      ↓ lead_stem (groups=12)                  (B, 96, 2500)
      ↓ lead_stage (groups=12)                 (B, 192, 1250) = 12 导联 × 16 ch
      ├──→ view (B, 12, 16, 1250) ──→ CAB ──→ x_attended (B, 640)  [只读分支]
      ↓ lead_fusion (groups=1)                 (B, 24, 1250)
      ↓ stages 3-7 (32 blocks)                 (B, 640, 40)
      ↓ final_conv → final_norm → GAP ────────→ x_gap (B, 640) ─┐
      ↓                                                          │
      classifier_gap(x_gap)       → logits_gap  (B, 77)          │
      classifier_attn(x_attended) → logits_attn (B, 77)          │
      gate_net([x_gap, x_attended]) → gate      (B, 77)          │
      ↓                                                          │
      output = gate·logits_attn + (1-gate)·logits_gap            │
                                                                 │
    CAB 内部: x_attended = 跨导联注意力(逐导联 token)               │
                        + pool_proj(12 导联 × 时间的均值)           │
                        + deep_proj(x_gap)  ← 零初始化深层残差 ─────┘
      deep_proj 初始为 0，训练起点等价于"纯跨导联"分支；深层信息用多少
      由训练决定。V_C 预训练与 B+C 微调用同一结构，权重可迁移。

    注意：CAB 的输入是 lead_stage 输出的真实逐导联特征，不是 GAP 后的
    全局向量；该分支只读，不改变 V_B 主路径，因此 V_B 权重可直接加载。
    """
    def __init__(self, variant='s_v2', input_channels=12, num_classes=77,
                 activation='leaky_relu', se_ratio=[4, 4, 4, 4, 4, 4, 4],
                 base_depths=[1, 1, 2, 2, 3, 4, 5],
                 base_channels=[12, 12, 24, 32, 64, 80, 128, 640],
                 expansion_factors=[1, 1, 1, 1, 2, 2, 2],
                 stochastic_depth_prob=0.304, dropout_rate=0.1193,
                 use_se=True, kernel_sizes=[3, 3, 5, 3, 5, 3, 3, 3],
                 strides=[1, 1, 2, 2, 2, 2, 2, 2], norm_type="batch",
                 lead_preserve_channels=8,               # [VERSION_B]
                 attn_d_model=64, attn_num_heads=4,      # [VERSION_C]
                 attn_bias_config=None,                  # [VERSION_C]
                 attn_freeze_bias=False):                 # [VERSION_C]
        super().__init__()

        config = get_backbone_config(variant)
        width_coefficient = config['width_coefficient']
        depth_coefficient = config['depth_coefficient']

        channels = [max(1, int(c * width_coefficient)) for c in base_channels]
        depths = [max(1, math.ceil(d * depth_coefficient)) for d in base_depths]

        # ==================== [VERSION_B] 前端 ====================
        self.lead_preserve = nn.ModuleDict()

        c1 = 12 * lead_preserve_channels
        self.lead_preserve['stem'] = nn.Sequential(
            nn.Conv1d(input_channels, c1, kernel_size=3, stride=1,
                      padding=1, groups=12, bias=False),
            CustomNorm(c1, norm_type),
            get_activation(activation),
        )

        c2 = 12 * lead_preserve_channels * 2
        self.lead_preserve['stage'] = nn.Sequential(
            nn.Conv1d(c1, c2, kernel_size=5, stride=2,
                      padding=2, groups=12, bias=False),
            CustomNorm(c2, norm_type),
            get_activation(activation),
        )

        fusion_out = channels[2]
        self.lead_preserve['fusion'] = nn.Sequential(
            nn.Conv1d(c2, fusion_out, kernel_size=1, stride=1,
                      groups=1, bias=False),
            CustomNorm(fusion_out, norm_type),
            get_activation(activation),
        )

        # ==================== 主干 (stages 3-7) ====================
        self.features = self._make_layers_from_stage(
            channels[2:], depths[2:], kernel_sizes[2:], strides[2:],
            expansion_factors[2:], se_ratio[2:], activation,
            stochastic_depth_prob, dropout_rate, use_se,
            norm_type, variant,
            start_in_channels=fusion_out,
        )

        # ==================== Final conv + norm ====================
        self.final_conv = nn.Conv1d(channels[-2], channels[-1], kernel_size=1)
        self.final_norm = CustomNorm(channels[-1], norm_type)

        # ==================== [VERSION_C-2] 真·跨导联注意力桥接 ====================
        # token 来自 lead_stage 输出的逐导联特征 (12 组 × lead_channels 通道)
        self.num_leads = 12
        self.lead_channels = c2 // self.num_leads       # 192 // 12 = 16
        self.cross_lead_attention = CrossLeadAttentionBridge(
            C_out=channels[-1],
            lead_channels=self.lead_channels,
            d_model=attn_d_model,
            num_heads=attn_num_heads,
            num_leads=self.num_leads,
            bias_config=attn_bias_config,
            freeze_bias=attn_freeze_bias,
            norm_type=norm_type,
            activation=activation,
        )

        # ==================== [VERSION_B+C+GR] 双分类头 ====================
        # 直连分类头 (从 x_gap 直接分类 — 保护振幅特征)
        self.classifier_gap = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(channels[-1], num_classes),
        )

        # 注意力分类头 (从 x_attended 分类 — 利用跨导联空间模式)
        # 注: 训练时从 V_C 预训练权重加载 (V_C中命名为 classifier_direct)
        self.classifier_attn = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(channels[-1], num_classes),
        )

        # ==================== [VERSION_B+C+GR] 类别级门控 ====================
        # 输入: concat(x_gap, x_attended) = 1280 维
        # 输出: (B, 77) — 每个类别独立门控
        #   gate ≈ 0 → 走直连 (logits_gap, 保护振幅)
        #   gate ≈ 1 → 走注意力 (logits_attn, 利用空间信息)
        self.gate_net = nn.Linear(channels[-1] * 2, num_classes)

        # 门控初始化: 默认偏向注意力(0.7)，让模型起点偏向已预训练的注意力路径
        nn.init.constant_(self.gate_net.bias, 0.85)  # sigmoid(0.85) ≈ 0.70

    def _make_layers_from_stage(self, channels, depths, kernel_sizes, strides,
                                 expansion_factors, se_ratio, activation,
                                 stochastic_depth_prob, dropout_rate, use_se,
                                 norm_type, variant, start_in_channels):
        layers = []
        in_channels = start_in_channels

        for i, (out_channels, num_blocks) in enumerate(zip(channels, depths)):
            stride = strides[i]
            for j in range(num_blocks):
                s = stride if j == 0 else 1
                stage_idx = i + 2

                if 'v2' in variant and stage_idx < 4:
                    block = FusedMBConv1d(
                        in_channels, out_channels, kernel_sizes[i], s,
                        activation, use_se, se_ratio[i],
                        dropout_rate, stochastic_depth_prob, norm_type,
                    )
                else:
                    block = MBConv1d(
                        in_channels, out_channels, kernel_sizes[i], s,
                        expansion_factors[i], activation, use_se, se_ratio[i],
                        dropout_rate, stochastic_depth_prob, norm_type,
                    )

                layers.append(block)
                in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x):
        """
        Input:  (B, 12, 2500)  — B 个样本 × 12 导联 × 2500 时间点
        Output: (B, 77)        — B 个样本 × 77 类多标签概率 (sigmoid 后)
        """
        # ═══════════════════════════════════════════════════════
        # [VERSION_B] Lead-preserving Frontend  (创新点①: 导联身份保留)
        # ═══════════════════════════════════════════════════════
        # 临床读图第一步: 先逐个看每个导联的形态
        # 用 groups=12 让每个导联独享一组卷积核, 导联身份在通道维度显式编码
        x = self.lead_preserve['stem'](x)    # (B, 12, 2500) → (B, 96, 2500)
        #   ↑ Conv1d(12→96, groups=12): 12导联×8通道, 每导联独立卷积
        x = self.lead_preserve['stage'](x)   # (B, 96, 2500) → (B, 192, 1250)
        #   ↑ Conv1d(96→192, groups=12): 保持导联独立, 时间维 2500→1250
        # 全网络中唯一仍保留导联分组的张量: 12 组 × 16 通道.
        # 只读地取出作为 attention 的真实导联 token; 不改变主路径.
        B = x.shape[0]
        x_leads = x.view(B, self.num_leads, self.lead_channels, x.shape[-1])
        x = self.lead_preserve['fusion'](x)  # (B, 192, 1250) → (B, 24, 1250)
        #   ↑ Conv1d(192→24, groups=1): 首次跨导联融合 (临床"综合判断"的第一步)

        # ═══════════════════════════════════════════════════════
        # 主干 (stages 3-7, 32 个块)
        # ═══════════════════════════════════════════════════════
        # features 结构 (8 个 FusedMBConv + 24 个 MBConv = 32 块):
        #   Stage 3 (4×FusedMBConv): (B,24,1250) → (B,24,625)   [首个下采样]
        #   Stage 4 (4×FusedMBConv): (B,24,625)  → (B,32,313)   [下采样]
        #   Stage 5 (6×MBConv):      (B,32,313)  → (B,64,157)   [下采样]
        #   Stage 6 (8×MBConv):      (B,64,157)  → (B,80,79)    [下采样]
        #   Stage 7 (10×MBConv):     (B,80,79)   → (B,128,40)   [下采样]
        x = self.features(x)                 # (B, 24, 1250) → (B, 128, 40)

        # final conv + norm (1x1 升维到 640, 时间维不变)
        x = self.final_conv(x)               # (B, 128, 40) → (B, 640, 40)
        x = self.final_norm(x)               # (B, 640, 40) (归一化)

        # GAP → (B, 640)  [注: GAP 后的特征适合分类, 但丢失时间信息]
        x_gap = x.mean(-1)                   # (B, 640, 40) → (B, 640)

        # ═══════════════════════════════════════════════════════
        # [VERSION_C] Cross-Lead Attention Bridge (创新点②: 跨导联注意力)
        # ═══════════════════════════════════════════════════════
        # 临床读图第二步/第三步: 同一解剖组导联一起看 + 跨导联对比确认
        # 真正的跨导联: 输入是 12 条真实导联的逐导联特征, 不是 GAP 后的全局向量
        # 带 PhysioAttentionBias 生理学先验 (Lateral/Inferior/Septal/Anterior/Rightward)
        x_attended = self.cross_lead_attention(x_leads, x_gap)  # (B,12,16,1250) → (B, 640)

        # ═══════════════════════════════════════════════════════
        # [VERSION_B+C+GR] Logit-level Gating (创新点③: 类别级门控)
        # ═══════════════════════════════════════════════════════
        # 双分类头: 直连路径保护振幅 (形态/节律), 注意力路径利用空间模式 (空间定位)
        logits_gap = self.classifier_gap(x_gap)          # (B, 640) → (B, 77) 直连
        logits_attn = self.classifier_attn(x_attended)   # (B, 640) → (B, 77) 注意力

        # 类别级门控: 每个类别独立学习"走直连还是走注意力"
        gate_input = torch.cat([x_gap, x_attended], dim=1)  # (B, 640)+(B, 640) → (B, 1280)
        gate = torch.sigmoid(self.gate_net(gate_input))     # (B, 1280) → (B, 77)
        #   gate≈0 → 走直连 (保护振幅, 如 LVH/低电压)
        #   gate≈1 → 走注意力 (利用空间, 如 ST段/电轴)
        #   gate≈0.5 → 混合 (如 Q波/T波)

        # 门控融合: 每个类别按自己的 gate 加权两条路径
        output = gate * logits_attn + (1 - gate) * logits_gap  # (B, 77) → (B, 77)

        return output

    def _extract_lead_tokens(self, x):
        """(B,12,2500) → (B,12,lead_channels,T)：只读地取 lead_stage 的逐导联特征。"""
        x = self.lead_preserve['stem'](x)
        x = self.lead_preserve['stage'](x)
        return x.view(x.shape[0], self.num_leads, self.lead_channels, x.shape[-1])

    def get_attention_weights(self, x):
        """获取真实导联间的注意力权重。返回: (B, 12, 12)"""
        was_training = self.training
        self.eval()                       # BatchNorm / dropout 必须切到推理模式
        try:
            with torch.no_grad():
                x_leads = self.cross_lead_attention.encode_tokens(self._extract_lead_tokens(x))
                _, attn_weights = self.cross_lead_attention.cross_lead_attn(
                    x_leads, x_leads, x_leads,
                    attn_mask=self.cross_lead_attention.attention_bias,
                    average_attn_weights=True,
                )
        finally:
            self.train(was_training)
        return attn_weights

    def get_gate_weights(self, x):
        """
        [VERSION_B+C+GR] 获取类别级门控权重用于可解释性分析。
        返回: (B, 77) — 每个类别的 gate 值 (0=直连, 1=注意力)
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                x = self.lead_preserve['stem'](x)
                x = self.lead_preserve['stage'](x)
                x_leads = x.view(x.shape[0], self.num_leads,
                                 self.lead_channels, x.shape[-1])
                x = self.lead_preserve['fusion'](x)
                x = self.features(x)
                x = self.final_conv(x)
                x = self.final_norm(x)
                x_gap = x.mean(-1)

                x_attended = self.cross_lead_attention(x_leads, x_gap)
                gate_input = torch.cat([x_gap, x_attended], dim=1)
                gate = torch.sigmoid(self.gate_net(gate_input))
        finally:
            self.train(was_training)
        return gate

    def get_gate_summary(self, x, class_names=None):
        """
        [VERSION_B+C+GR] 计算门控统计量。
        返回: dict with mean gate per class + overall stats
        """
        gate = self.get_gate_weights(x)  # (B, 77)
        mean_gate = gate.mean(dim=0)     # (77,)

        summary = {
            'gate_mean': gate.mean().item(),
            'gate_std': gate.std().item(),
            'gate_pct_lt_0_3': (gate < 0.3).float().mean().item() * 100,
            'gate_pct_gt_0_7': (gate > 0.7).float().mean().item() * 100,
        }

        if class_names is not None:
            per_class = {class_names[i]: round(mean_gate[i].item(), 4)
                         for i in range(len(class_names))}
            summary['per_class'] = per_class

        return summary
