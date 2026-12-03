# LeadGNet：从基线到门控跨导联注意力网络的完整演进

## 设计总纲：生理学驱动的模型设计

ECG 诊断的临床实践遵循一套固定的读图流程：

> **先看单个导联 → 再看导联组合 → 最后综合判断**

具体来说：
1. **单导联初步判断**：医生先逐个看 12 个导联的形态（P 波、QRS、ST 段、T 波），确认每个导联是否有异常。
2. **解剖导联组分析**：同一解剖区域的导联组合在一起看——前壁看 V3-V4、间隔看 V1-V2、下壁看 II-III-aVF、侧壁看 I-aVL-V5-V6。异常在**某个导联组出现**才有定位意义。
3. **跨导联对比确认**：对比不同导联组的异常模式来确认诊断——ST 抬高在 V1-V2 出现提示间隔梗死，在 II-III-aVF 出现提示下壁梗死。

更重要的是，**医生的标注（77 类多标签）本身就是按照临床读图逻辑打的**——每条诊断对应一个或多个解剖导联组。这意味着模型设计如果能够对齐这份"生理学读图逻辑"，就更容易学到医生标注中的规律。

LeadGNet 的每一层设计都对应这个读图流程中的一步：

| 读图流程 | 对应模型设计 | 版本 |
|:--|:--|:--:|
| 逐个看每个导联的形态 | **V_B**：每个导联独立卷积（groups=12） | V_B |
| 同一解剖组的导联一起分析 | **PhysioAttentionBias**：5 组解剖导联先验 | V_C |
| 跨导联对比确认 | **Cross-Lead Attention**：12 导联间自注意力 | V_C |
| 不同诊断走不同的读图路径 | **Logit-level Gate**：每个类别独立选择直连/注意力 | GR |

以下从基线模型出发，逐步介绍为什么需要 V_B → V_C → B+C → B+C+GR 四步走。

---

# 第一部分：基线模型（DeepECG / Version_1）

## 1.1 基线做了什么

基线是一个标准的 EfficientNetV2 一维版本（EfficientNet1DV2），输入 12 导联 ECG，输出 77 类多标签诊断。

```
输入: (B, 12, 2500) — 12 导联 × 2500 时间点
  ↓
initial_conv: Conv1d(12→12, k=3, groups=1)   ← 第 1 层就混合所有导联
  ↓
stage 1-2: FusedMBConv × 6                    ← 继续混合
  ↓
stage 3-6: MBConv × 28                         ← 深层特征提取
  ↓
final_conv → GAP → classifier                  ← 分类
```

## 1.2 基线的两个问题

**问题①：导联身份过早丢失**

第一次卷积（initial_conv）使用 groups=1，即**所有 12 导联的信号被同一组卷积核同时处理**。从网络第 1 层开始，模型就无法区分"这个特征来自 I 导联"还是"来自 aVF 导联"。

类比：相当于让一个医生**同时看 12 导联来诊断 P 波形态**，而不是先逐个导联看清再综合判断。

**问题②：特征混合缺乏可解释性和可控性**

640 维特征向量经过 34 层卷积反复混合后，没有任何机制显式建模"导联 A 和导联 B 之间的关系强度"。

---

# 第二部分：V_B — 导联身份保留前端

## 2.1 解决了什么

**解决基线的问题①：导联身份过早丢失。**

把前两层改成 group 卷积，让每个导联独立处理，第三层才首次融合。

## 2.2 架构改动

```
基线前端:                           V_B 前端:
                                  lead_stem: Conv1d(12→96, groups=12)
initial_conv: Conv1d(12→12)        每组卷积核只处理一个导联
                                  12 导联 × 8 通道/导联
                                  ✓ 导联身份在通道维度显式编码
                                  
                                  lead_stage: Conv1d(96→192, groups=12)
stage 1-2: FusedMBConv              继续保持导联独立
          全部 groups=1             12×8 → 12×16
          ❌ 导联信息即刻混合        ✓ 导联仍独立

                                  lead_fusion: Conv1d(192→24, groups=1)
stage 3-6: 同基线                  首次跨导联融合
                                  此时每个导联已独立提取了精细形态特征
                                  ✓ 先逐导联看清 → 再综合判断
```

## 2.3 为什么有效

用 `groups=12` 代替 `groups=1`，使得前两层是**每个导联独享一组卷积核**。I 导联的信号只影响 I 导联的 8 个通道，绝不会混入其他导联的信息。导联身份通过通道索引被显式编码保存。

实验验证：V_B 相比基线在大幅提升训练收敛速度的同时，在形态学诊断（Q 波、束支阻滞等）上保持或略优于基线。

---

# 第三部分：V_C — 跨导联注意力桥接

## 3.1 解决了什么

**解决基线的问题②：缺乏显式的导联关系建模。**

在 `lead_stage` 之后插入一个显式的跨导联自注意力层。注意：它**不是**在 GAP 之后接一个全局向量，而是直接读取仍保留导联分组的中间特征 `(B, 12, 16, T)`——第 i 个 token 就对应第 i 条导联。

## 3.2 架构改动

```
基线分类路径:                     V_C 分类路径:
                                 lead_stem → lead_stage        (B, 192, 1250) = 12 导联 × 16 通道
                                          ├── 只读复制 → view(B, 12, 16, 1250) ──┐
                                          ↓ lead_fusion                          │
                                    stages 3-7 → final_conv → GAP                │
                                                    ↓ x_gap                       │
                                      Cross-Lead Attention Bridge ←──────────────┘
                                        ① 逐导联 token 编码 (B*12,16,T) → (B,12,64)
                                        ② 时间维平均 → 12 × 64 的导联 token
                                        ③ 多头自注意力 (带 12×12 生理学偏置) + 导联维残差
                                        ④ 拼回 768 维 → Linear → 640
                                        ⑤ + pool_proj(逐导联均值) 全局残差
                                        ⑥ + deep_proj(x_gap) 深层残差（零初始化）
                                          ↓
                                      classifier_direct
```

**与早期版本的区别**：早期版本把 GAP 后的 `(B, 640)` 全局向量用 `Linear(640→768)` 拆成 12 个 token，token 与导联之间没有固定对应关系（存在置换对称）。当前版本改用 `lead_stage` 输出的真实逐导联特征，token_i ≡ 导联 i，生理偏置矩阵第一次与真实导联顺序严格对齐。

## 3.2.1 导联 token 编码器（`token_encoder`）

```python
Conv1d(16 → 64, k=5, stride=2) → BatchNorm → LeakyReLU
Conv1d(64 → 64, k=5, stride=1) → BatchNorm → LeakyReLU
→ 时间维平均 → (B, 12, 64) → LayerNorm
```

输入 reshape 成 `(B*12, 16, T)`，**12 条导联共享同一组卷积核**，这一步不做任何跨导联混合——跨导联交互全部留给后面的自注意力。时间维在 `lead_stage` 已从 2500 降到 1250，再经 stride=2 的卷积和平均，最终每条导联压成 64 维摘要。

注意：注意力建模的是**导联级关系**（每条导联一个时间摘要向量），不是"逐采样点对齐"的 12 路同步建模。

## 3.3 PhysioAttentionBias（核心创新）

注意力机制中额外加入一个 **12×12 的生理学偏置矩阵**，告诉模型哪些导联对在解剖上相关。矩阵由 `PhysioAttentionBias.create_bias_matrix()` 生成，**作为 `nn.Parameter` 注册（默认可学习）**，训练起点是下面的解剖先验；加 `--attn_freeze_bias` 可固定成常量。

| 导联组 | 包含导联 | 偏置权重 | 临床意义 |
|:--|:--|:--:|:--|
| **Lateral** | I, aVL, V5, V6 | 3.0 | 侧壁心肌缺血/梗死 |
| **Inferior** | II, III, aVF | 3.0 | 下壁心肌缺血/梗死 |
| **Septal** | V1, V2 | 3.0 | 间隔心肌缺血/束支阻滞 |
| **Anterior** | V3, V4 | 3.0 | 前壁心肌缺血/梗死 |
| **Rightward** | aVR, V1 | 3.0 | 右室/电轴异常 |
| 对应关系档 | I↔aVR, II↔aVL, III↔aVF, V1↔V6, V2↔V5 | 2.0 | aVR=−(I+II)/2 与 I 极性相反；II 与 aVL 额面电轴正交；III 与 aVF 同属下壁（aVF=(II+III)/2）；V1/V6、V2/V5 为胸廓两端与 R 波递增曲线的对称位置 |
| 相邻导联 | V1-V2, V2-V3, V3-V4, V4-V5, V5-V6, II-III, I-aVL | 1.0 | 连续解剖关系 |

**规则是叠加的**，同一对导联可能同时属于多个类别，因此矩阵取值不是只有 0/1/2/3，而是 **0～5**。注意第二档的导联对是 `I↔aVR`、`II↔aVL`、`III↔aVF`、`V1↔V6`、`V2↔V5`。例如：

- `bias[III, aVF] = 3（同属 inferior）+ 2（同属下壁的相邻投影）= 5`
- `bias[I, aVL] = 3（lateral）+ 1（相邻）= 4`
- `bias[V1, V2] = 3（septal）+ 1（相邻）= 4`
- `bias[II, aVF] = 3（同属 inferior）` —— II 在第二档的对应导联是 **aVL**，不是 aVF，所以这里没有 +2
- `bias[V1, V6] = 2（对应关系档）`
- 对角线与无关导联对 = 0

全矩阵中只有 `III↔aVF` 一对能叠到 **5**（同组 +3 且占第二档 +2）；4 来自"同组 + 相邻"（I-aVL、II-III、V1-V2、V3-V4、V5-V6）；3 来自纯同组（含 rightward 组的 aVR-V1）；2 来自纯第二档（I-aVR、II-aVL、V1-V6、V2-V5）；1 来自纯相邻（V2-V3、V4-V5）。

第二档不是"镜像"：额面六轴中没有任何两条真实导联相差 180°，I 与 aVR 相差 150°（aVR 展开为 −(I+II)/2），II 与 aVL 相差 90°（正交互补），III 与 aVF 只差 30°（aVF 是 II 与 III 的矢量平均）。真正的镜像位置只出现在胸导联，即 V1/V6 与 V2/V5。

矩阵默认对称，以 `attn_mask` 传入 `nn.MultiheadAttention`。PyTorch 对浮点 mask 的处理是**加到 attention logits 上再 softmax**，所以这是一个"鼓励相关导联互相注意"的软先验，不是硬性遮蔽；4 个注意力头共享同一个矩阵（层级的解剖先验，不是逐头独立）。

这样做的意义：注意力不会从零开始学习哪些导联有关系，而是在初始化时就注入了"V1 和 V2 是邻居"这样的解剖知识。注意此时它是**可学习偏置**，因此严谨的说法是 "initialized with an anatomical prior"；如果论文要声明 "enforces an anatomical prior"，需要加 `--attn_freeze_bias` 并配合消融实验。

## 3.4 为什么注意力在这里比卷积更适合

基线的 34 层卷积虽然也能在深层实现跨导联信息融合，但：
- 卷积的融合方式是**隐式的、不可解释的**
- 无法输出"导联 A 对导联 B 的关注强度"这样的 12×12 矩阵
- 无法注入生理学先验

注意力机制天然输出注意力权重矩阵，可以被直接可视化验证：`model.get_attention_weights(x)` 返回 `(B, 12, 12)` 的真实注意力，可以按数据集平均后检查是否集中在解剖相关的导联对上。注意区分两类矩阵——`attention_bias` 是可学习**偏置**（加到 logits 上的先验），`get_attention_weights` 返回的才是**实际注意力权重**。

---

# 第四部分：V_B → V_C → B+C 的权重谱系（重要更正）

## 4.1 早期设想与当前实现的差别

早期设想是"V_B 改前端、V_C 改 GAP 之后的分类头，两者互不干扰，可以独立训练再拼起来"。**当前代码不是这样运行的**：

- V_C 的 `train.py` 里 `freeze_vb` 默认是 **False**，即 V_C 训练时**整张网络都在更新**（`lr=1e-3`，早停发生在第 57 轮）。
- 因此 `Pretrain-Version_C/e2e_best_model.pt` 是**一份完整、自洽的模型权重**，`lead_preserve`、`features`、`final_conv`、`final_norm` 都已被 V_C 联合微调过，不是"只多了 attention 的补丁"。

## 4.2 实测证据：只搬注意力的分支会失效

在 B+C 初始化阶段（不训练），分别用不同范围的 V_C 权重喂给注意力分支，在 muse301 前 20k 上测该分支单独输出的 AUROC：

| 从 V_C 加载的内容 | 注意力分支 AUROC |
|:--|:--:|
| 只加载 CAB（跨注意力 + classifier） | 0.5760 |
| CAB + `lead_preserve` | 0.7980 |
| **整套主干 + CAB（当前实现）** | **0.9279** |
| V_C 模型本身（对照） | 0.9279 |

只搬 CAB 时，`token_encoder` 吃的是 V_B 前端特征，而它的 BatchNorm 统计量是在 V_C 前端特征上学的，分布错配直接把分支打到随机水平。**"V_B 前端 + V_C 注意力"这个组合在权重层面拆不开。**

## 4.3 当前 B+C 的加载方式

```
Step 1: 加载 V_B（Pretrain-Version_B）
Step 2: 用 V_C 的整套权重覆盖：
        lead_preserve.* / features.* / final_conv.* / final_norm.*
        cross_lead_attention.*
        classifier_direct → classifier_attn
Step 3: classifier_gap、gate_net 保持新随机初始化
Step 4: 冻结 lead_preserve.stem / lead_preserve.stage
```

代码里有两道守卫，任何一道不满足都会直接 `RuntimeError`：

- V_C 缺少 `token_encoder / lead_unprojection / deep_proj` → 是旧版（假跨注意力）权重；
- V_C 缺少 `lead_preserve.stem / lead_preserve.stage / features.` → 只搬了注意力、没搬主干。

## 4.4 完整的权重谱系

```
V_B  = 导联身份保留前端 + backbone                    （预训练）
         ↓ 整网微调（lr=1e-3，freeze_vb=False）
V_C  = V_B 的后代 + 真跨注意力 + classifier_direct
         ↓ 整份加载
B+C  = V_C 的全部权重 + 新初始化的 classifier_gap + gate_net
```

所以 B+C **不是**"V_B 前端 + V_C 注意力"的简单拼接，而是 **"V_C 基础模型 + 门控双分支"**。V_B 的作用是作为 V_C 的初始化起点：它的导联身份保留结构（`groups=12`）被完整继承，但具体权重已被 V_C 更新。

## 4.5 为什么仍然分步训练

分步的理由依然成立，只是归属需要修正：V_B 先把"逐导联独立特征提取"训稳；V_C 在这个起点上端到端学习跨导联关系（此时前端也一起动）；B+C 再从 V_C 收敛好的位置上加门控头微调。如果从随机初始化直接端到端训整套结构，两端梯度方向不一致、loss 震荡，很难收敛到同样好的解。

---

# 第五部分：为什么需要门控机制（B → B+C → B+C+GR）

## 5.1 B+C 的问题

将 V_B 和 V_C 简单拼接后，每个诊断类别**只能走同一条路径**：

```
B+C 融合（无门控）:
  输入 → lead_stem → lead_stage ─┬─ 逐导联特征 (B,12,16,T) → CAB ─┐
                                  ↓ lead_fusion                    │
                    stages 3-7 → final_conv → GAP → x_gap ────────┴→ classifier → 77 类
                                                               ↑
                                            所有 77 类共享同一条注意力路径
```

但临床诊断中，不同疾病对"是否需要跨导联注意力"的需求完全不同：

| 诊断类型 | 举例 | 需要注意力吗？ |
|:--|:--|:--:|
| **空间定位型** | ST elevation (septal), Left axis deviation | ✅ 需要，需要对比多个导联 |
| **形态/振幅型** | LVH (SV1+RV5>35mm), Low voltage | ❌ 不需要，导联内波形形态与振幅即可判别 |
| **传导型** | RBBB, LBBB | ❌ 不需要，看局部 QRS 形态 |
| **节律型** | Afib, Sinusal | ❌ 不需要，看 P 波即可 |

V_B 分支在 lead_fusion 的 1×1 卷积之后由卷积主干继续在时间维提特征，波形时序细节保留得较完整（适合形态/振幅/节律）；V_C 注意力分支把每条导联压缩成一个 token，显式建模导联间关系（适合空间定位型）。**但 B+C 简单拼接强迫所有 77 类都走同一条 V_C 注意力路径。**

> 注意两条分支的 640 维输出**都是覆盖 12 导联的全局向量**，区别不在"单导联 vs 跨导联"，而在两件事。
> **一是池化的时机**：直连分支先由 32 个卷积块（5 次下采样，末层感受野覆盖整段 2500 点）完成时序建模，最后才做 GAP，所以 640 维是"时序特征的汇总"；注意力分支的每条导联只过两层卷积（换算到输入约 31 个采样点）就沿时间取均值压成 token，属于"先汇总再建模导联间关系"。
> **二是导联交互的形式**：直连分支的导联融合由一次 1×1 卷积隐式完成，不建模导联对关系；注意力分支则用 12×12 自注意力显式比较导联之间的差异。

## 5.2 Gating 的解决方案

在 B+C 的基础上加一个**类别级门控器**，对每个诊断类别独立学习"走直连还是走注意力"：

```
输入 → lead_stem → lead_stage ─┬─ 逐导联特征 → CAB ──→ x_attended (B,640)
                                ↓ lead_fusion
                   stages 3-7 → final_conv → GAP ────→ x_gap      (B,640)
                                          │
                    ┌─────────────────────┴─────────────────────┐
                    ▼                                           ▼
          classifier_gap(x_gap)                     classifier_attn(x_attended)
              → logits_gap (B,77)                        → logits_attn (B,77)
                    │                                           │
                    └──────────┬────────────────────────────────┘
                               ▼
              gate = σ( gate_net([x_gap, x_attended]) )   → (B, 77)
              output = gate · logits_attn + (1 - gate) · logits_gap
```

注意门控发生在 **logit 层**，不是特征层：两个分类头各自独立输出 77 维 logits，再由逐类 gate 加权融合。`gate_net` 的 bias 初始化为 0.85（σ≈0.70），让训练起点偏向已经预训练好的注意力路径。

每个类别的 gate 值 ∈ [0, 1]：
- **gate ≈ 0**：走直连路径（保留时序细节，适合 LVH、Low voltage 等振幅/形态型）
- **gate ≈ 1**：走注意力路径（显式导联间关系，适合 ST elevation、Axis deviation 等空间型）
- **gate ≈ 0.5**：混合（适合 Q wave、T wave 等混合型）

## 5.3 实验验证

训练完成后分析 gate 分布，三个数据集一致显示：

| 数据 | Lead 组均值 | Non-Lead 组均值 | 差距 | p值 |
|:--|:--:|:--:|:--:|:--:|
| muse301 | **0.52** | 0.40 | +0.12 | <0.01 |
| qinghaiai | **0.50** | 0.38 | +0.12 | <0.01 |
| mimic | **0.60** | 0.47 | +0.13 | <0.001 |

**空间定位型诊断（ST 段/T 波/Q 波）gate 值显著高于节律型诊断**，证明门控机制确实按预期工作。

## 5.4 门控在特征空间上的效果

Fisher 判别比（类间距离 / 类内距离）对比：

| 类别 | LeadGNet | DeepECG | Δ |
|:--|:--:|:--:|:--:|
| **Rhythm** | **0.78** | 0.61 | +0.17 |
| **Morphology** | 0.52 | **0.58** | -0.06 |
| **Spatial** | **0.84** | 0.53 | **+0.31** |

LeadGNet 在节律和空间类上的特征可分性显著优于 DeepECG。形态类因主要依赖导联内的局部波形形态，导联间关系的贡献有限，LeadGNet 适度弱于 DeepECG（Δ=-0.06），这是一个合理的取舍——以形态类 0.06 的损失换来了节律类 +0.17 和空间类 +0.31 的收益，净收益 +0.42。

> **5.3 / 5.4 的数值来自早期版本 checkpoint。** 当前真跨注意力版本请用 `Visual_plot_explain/visualize_interpretability.py` 重新生成 `fig01_gate_values.json`、`fig04_fisher_ratios.json` 后再引用，数值和分组统计都会有变化。

---

# 第六部分：整体架构参数

以 `model.py` 实际构造为准（`variant='s_v2'`，输入 `(B,12,2500)`，输出 77 类）：

| 组件 | 结构 | 参数量 |
|:--|:--|:--:|
| `lead_preserve`（V_B 前端） | stem Conv1d(12→96, k=3, groups=12) + stage Conv1d(96→192, k=5, groups=12) + fusion Conv1d(192→24, k=1) | 13,200 |
| `features`（stages 3–7） | 8×FusedMBConv + 24×MBConv = 32 blocks，channels 24→32→64→80→128 | 1,427,368 |
| `final_conv` + `final_norm` | Conv1d(128→640, k=1) + BatchNorm(640) | 83,200 |
| `cross_lead_attention`（CAB） | token_encoder 25,856 + MHA 16,640 + attention_bias 144 + lead_norm 128 + lead_unprojection 492,160 + pool_proj 10,880 + deep_proj 410,240 | 956,048 |
| `classifier_gap` | Dropout + Linear(640→77) | 49,357 |
| `classifier_attn` | Dropout + Linear(640→77) | 49,357 |
| `gate_net` | Linear(1280→77) | 98,637 |
| **总计** | | **2,677,167** |

分层小计（便于对照前面几个版本）：

| 组合 | 包含 | 参数量 |
|:--|:--|:--:|
| **V_B 部分** | `lead_preserve` + `features` + `final_conv` + `final_norm` | 1,523,768 |
| **V_C** | V_B 部分 + CAB + `classifier_direct` | 2,529,173 |
| **B+C** | V_C 部分 + `classifier_gap` + `gate_net` | 2,677,167 |

冻结 `lead_preserve.stem` + `lead_preserve.stage` 共 8,544 个参数，实际可训练 2,668,623。

CAB 里各项明细：

| 子模块 | 形状 | 参数量 |
|:--|:--|:--:|
| `token_encoder` | Conv1d(16→64,k5,stride2) + BN + Conv1d(64→64,k5) + BN | 25,856 |
| `lead_norm` | LayerNorm(64) | 128 |
| `cross_lead_attn` | d_model=64, 4 heads | 16,640 |
| `attention_bias` | 12×12（可学习） | 144 |
| `lead_unprojection` | Linear(768→640) | 492,160 |
| `pool_proj` | Linear(16→640) | 10,880 |
| `deep_proj` | Linear(640→640)，零初始化 | 410,240 |

---

# 第七部分：全文总结

| 版本 | 关键改动 | 解决的问题 |
|:--|:--|:--|
| **V_1 (基线)** | EfficientNetV2 标准版 | — |
| **V_B** | groups=12 导联独立前端 | 导联身份过早丢失 |
| **V_C** | 真·跨导联注意力（逐导联 token + 生理先验） | 缺乏显式导联关系建模 |
| **B+C+GR (LeadGNet)** | V_C 基础模型 + 直连头 + 逐类 logit 门控 | 不同疾病走不同路径 |

> **关于性能数字**：上表中原来列的 0.887/0.886/0.889 是**早期（旧版假跨注意力）实验**的结果。当前真跨注意力版本的数字以每次运行目录下的 `internal_test_metrics.json`、`inference_results/*_metrics.json` 为准，不要混用。同时注意：早期所有 `e2e_best_model.pt` 因为 `state_dict()` 引用问题，实际保存的是**最后一个 epoch**而非最佳 epoch；该问题已在 B+C 的 `train.py` 中修复（`copy.deepcopy`），历史目录里的旧权重仍需按此理解。

最终模型命名为 **LeadGNet**（Lead-Preserving Gated Network with Cross-Lead Attention）。

---

# 第八部分：使用方式

### 训练

```bash
cd Version_B+C_Seperate_gate_residual

# 只做内部测试：训练池 = 9 个数据集（排除原先当外部测试集的三个）
CUDA_VISIBLE_DEVICES=1 python train.py \
  --internal_test_only \
  --exclude_datasets mimic muse301 qinghaiai \
  --internal_test_split 0.1 --val_split 0.1 --seed 42 \
  --epochs 150 --batch_size 128 --lr 1e-4 --attn_lr 5e-5 \
  --patience 20 --monitor auroc --min_epochs 15 \
  --output_dir output_B+C_GR
```

### 主要参数

| 参数 | 默认值 | 说明 |
|:----|:-----:|:-----|
| `--lr` | 1e-4 | 全局学习率 |
| `--attn_lr` | 5e-5 | 跨注意力层学习率（`cross_lead_attention.*`） |
| `--epochs` | 50 | 最大轮数 |
| `--batch_size` | 128 | — |
| `--patience` | 10 | 早停耐心 |
| `--monitor` | loss | 选最佳 checkpoint / 早停所用的指标，可选 `loss`、`auroc` |
| `--min_epochs` | 0 | 早停前至少训练的轮数 |
| `--test_datasets` | None | 显式指定外部测试数据集，启用数据集级划分 |
| `--internal_test_only` | False | 不划外部测试集，只从训练池切内部测试集 |
| `--exclude_datasets` | None | 完全不参与训练、也不评测的数据集 |
| `--attn_no_bias` | False | 关闭生理学先验（偏置矩阵置零） |
| `--attn_freeze_bias` | False | 固定偏置矩阵，不参与训练 |
| `--amp` | False | 混合精度 |

### 评测与可解释性

```bash
# 外部测试集
python inference.py --model output_B+C_GR/e2e_best_model.pt \
  --datasets muse301 qinghaiai --output_dir inference_results

# 分支诊断：gated / 纯注意力 / 纯直连 三路 AUROC + gate 分布
python diag_bc_branches.py --dataset muse301 --limit 20000

# 初始化状态检查：V_C 权重加载范围对注意力分支的影响
python diag_bc_init.py --dataset muse301 --limit 20000 --vc_scope full

# 可解释性图（含 CAB 可学习偏置矩阵热图 fig02）
cd Visual_plot_explain
python visualize_interpretability.py --dataset muse301 --plots prior gate tsne \
  --ecg_preprocess_dir ../ECG_preprocess --struct_labels_dir ../struct_doc_labels
```

### 两个容易踩的坑

1. **`e2e_best_model.pt` 是否是真正的最佳轮**：当前 `train.py` 用 `copy.deepcopy(model.state_dict())` 保存最佳权重；早期版本没有 deepcopy，实际保存的是最后一个 epoch。
2. **V_C 必须整份加载**：只加载 `cross_lead_attention` 会让注意力分支失效（实测 AUROC 0.93→0.58）。代码里有守卫，缺主干权重会直接报错。

---

# 下游任务扩展计划

## 概述与优先级

在保留 LeadGNet 77 类分类核心能力的前提下，用**冻结 encoder + 任务专属头**的方式扩展下游任务。核心原则：**分类路径完全不动，新增的都是并行旁路**。

| 优先级 | 任务 | 类型 | 状态 | 说明 |
|:--:|:--|:--|:--:|:--|
| 🥇 | **语言任务** | 报告/问答/解释 | 📋 规划中 | 用 GAP 特征接 LLM，能"说话" |
| 🥈 | **回归任务** | 年龄/LVEF | 📋 规划中 | 用 640 维特征加回归头 |
| 🥉 | **生成任务** | 掩码重建/ECG→PPG | ⏸️ 暂缓 | 受限于 GAP 架构 + paired 数据 |

### 为什么这个顺序

```
语言任务 → 回归任务 → 生成任务
  ↑ 数据自造      ↑ 现有数据      ↑ 需新数据+改架构
  ↑ GPU够         ↑ 便宜          ↑ 成本最高
```

### 三能力的统一叙事

```
LeadGNet: 一个带生理学先验的 ECG 编码器
  ├─ 分类 (已有): 77 类多标签
  ├─ 语言 (新增): 冻结特征 → 投影 → LLM → 报告/问答/解释
  └─ 回归 (新增): 冻结特征 → MLP → 年龄/LVEF
  结论: 一个编码器, 多任务全覆盖
```

---

## 任务 ①：语言任务（GAP 特征 + LLM）【最高优先】

### 动机

DeepECG-Tok 证明 ECG→LLM 能实现报告/问答/解释。LeadGNet 的 **GAP 特征恰好是 LLM 的理想输入**——它是整段 ECG 的全局概要，已编码分类知识与导联关系。用轻量投影层 + 小 LLM + LoRA 即可实现，不重训 encoder。

### 架构

```
LeadGNet encoder (冻结, 保留多标签分类)
  ↓ x_attended (640维) — CAB 输出（注意不是 GAP 特征，GAP 输出是 x_gap）
投影层 (Q-Former 轻量版: 可学习 query + 交叉注意力)
  ↓ 32 个 query token
小 LLM (Qwen2.5-1.5B, LoRA 微调)
  ↓
自然语言报告 / 问答 / 结构化输出
```

### 为什么 GAP 特征适合语言任务

| 语言任务需要 | GAP 特征提供 |
|:--|:--|
| 全局概要（整段 ECG 怎么样） | ✅ 640 维全局表示 |
| 类别信息（有没有 Afib） | ✅ 分类知识已编码 |
| 导联关系（哪些导联异常） | ✅ 跨导联注意力已编码 |
| 判别性（正常/异常） | ✅ 多标签分类的判别力 |

### 数据：用标签自动造 QA

54 万条带标签 ECG × 每条 5-15 个 QA → **几百万 QA 对**，无需额外数据。

### 能做的语言任务

| 任务 | 输入 | 输出 |
|:--|:--|:--|
| 自由文本报告 | ECG → "写份报告" | 自然语言诊断 |
| 结构化 JSON | ECG → "输出JSON" | {"rhythm":"AF",...} |
| 临床问答 | ECG → "LVEF风险?" | "高风险(72%)" |
| 异常解释 | ECG → "为什么说心梗?" | "II,III,aVF ST抬高+Q波" |

### 资源要求

| 资源 | 需求 | 现状 |
|:--|:--|:--:|
| 数据 | 无标签 + 标签自动造 QA | ✅ 54 万 ECG 够 |
| GPU | H100 85GB 跑 1.5B LLM + LoRA | ✅ 够 |
| 参数量 | 投影层 ~几百万 + LLM LoRA | ✅ 可控 |

### 与 agent 的衔接

语言任务 = agent 的"感知 + 表达"底座。在此基础上加规划/工具调用，即成为真正的 ECG agent。

### 实施步骤（5 步，约 3-4 周）

#### Step 1：提取特征（一次性离线，第 1 周）

把 54 万条 ECG 过一遍 LeadGNet encoder，存下 640 维特征（`x_attended`），不走分类头。

```
@torch.no_grad()
def get_feature(ecg):
    x = model.lead_preserve['stem'](ecg)
    x = model.lead_preserve['stage'](x)
    # 真跨导联 token：必须在 fusion 之前取出 (B, 12, 16, T)
    x_leads = x.view(x.shape[0], model.num_leads,
                     model.lead_channels, x.shape[-1])
    x = model.lead_preserve['fusion'](x)
    x = model.features(x)
    x = model.final_conv(x)
    x = model.final_norm(x)
    x_gap = x.mean(-1)
    return model.cross_lead_attention(x_leads, x_gap)   # (B, 640)
```

**输出**：`features/*.npy`，每条一个 640 维向量。一次性算完，训练时直接读。

#### Step 2：造 QA 数据（第 1 周）

用 77 类标签自动生成问答对（每条 ECG 3-8 个 QA），生成几十万到几百万条 `(特征, 问题, 答案)`。

```
def labels_to_qa(labels):
    qa = []
    if 'Afib' in labels:
        qa.append({"q": "这张图的心律是什么?", "a": "心房颤动"})
    if 'ST elevation (inferior)' in labels:
        qa.append({"q": "ST段有什么异常?", "a": "下壁导联(II,III,aVF)ST段抬高, 提示急性下壁心梗"})
    return qa
```

#### Step 3：搭投影层（Q-Former 轻量版，第 2 周）

可学习 query 通过交叉注意力从 640 特征提取信息，输出 32 个 token（768 维）作为 LLM 前缀。

```
class QFormerProjector(nn.Module):
    def __init__(self, feat_dim=640, d_model=768, num_query=32):
        self.query = nn.Parameter(torch.randn(1, num_query, d_model))
        self.cross_attn = nn.MultiheadAttention(d_model, 8, batch_first=True)
        self.to_query = nn.Linear(feat_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, feat):
        feat_tok = self.to_query(feat).unsqueeze(1)      # (B, 1, 768)
        q = self.query.expand(feat.shape[0], -1, -1)
        out, _ = self.cross_attn(q, feat_tok, feat_tok)
        return self.norm(out)                            # (B, 32, 768)
```

#### Step 4：微调 LLM（LoRA，第 2-3 周）

Qwen2.5-1.5B + LoRA（r=8, lora_alpha=16），投影层 + LLM 一起微调，encoder 冻结。

```
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","k_proj","v_proj","o_proj"])
model = get_peft_model(model, lora)
```

#### Step 5：评估（第 3-4 周）

```
1. 问答准确率 (判断题对错)
2. LLM-as-judge (评估回答的临床质量)
3. 报告质量 (和真值报告比 ROUGE/BLEU)
4. 信号依赖测试 (置零输入, 验证回答真的依赖 ECG 特征)
```

### 里程碑

| 周 | 目标 |
|:--|:--|
| 第 1 周 | Step 1 提取特征 + Step 2 造 QA |
| 第 2 周 | Step 3 投影层 + Step 4 跑通训练 |
| 第 3 周 | Step 5 评估 + 调优 |
| 第 4 周 | 报告/问答/结构化输出都测试 |

---

## 任务 ②：回归任务（冻结特征 + MLP）【次优先】

### 动机

LeadGNet 的 640 维特征已包含丰富生理信息，加轻量回归头验证"冻结特征能否直接做回归"。

### 两个回归目标

| 目标 | 输入 | 输出 | 临床意义 |
|:--|:--|:--|:--|
| **年龄** | 12导联 10s ECG | 年龄（如 58.3 岁） | ECG 随年龄变化，预测年龄证明模型学到生理老化特征 |
| **LVEF** | 12导联 10s ECG | 射血分数（如 42.5%） | 从 ECG 估心脏收缩功能，替代超声筛查 |

### 架构

```
LeadGNet encoder (冻结)
  ↓ x_attended (640维，CAB 输出)
回归头: MLP(640 → 256 → 128 → 1)  # 输出 1 个连续值
  ↓
年龄 或 LVEF
```

### 训练

```
Step 1: 冻结 encoder, 只训回归头
Step 2: 损失 = MSE(预测值, 真值)
Step 3: 评估: MAE / Pearson r / R²
Step 4: LVEF 额外评估: 二分类阈值 (LVEF≤40% 的 AUROC)
Step 5: 对比: 与从头训的回归模型比
```

### 数据要求

| 任务 | 真值标签 | 现状 |
|:--|:--|:--:|
| 年龄 | 每条 ECG 对应的病人年龄 | ⚠️ 需查原始数据元数据 |
| LVEF | 每条 ECG 对应的超声 LVEF | ❌ muse301 无超声，需换有超声的数据集 |

---

## 任务 ③：生成任务（掩码重建 / ECG→PPG）【暂缓】

### ⚠️ 重要架构限制：GAP 导致重建不可行

LeadGNet 在分类头之前做 `x.mean(-1)`（GAP），把 `(B, 640, 40)` 压成 `(B, 640)`。**所有时间信息被平均掉**，模型只剩全局概要，无法恢复具体波形 → 掩码重建在信息层面就不可能成功。

### 两个解决方向（暂缓，待资源到位再评估）

**方向 A：用 GAP 前的特征**
```
生成分支用 final_norm 输出 (B, 640, 40), 不用 GAP 后的 (B, 640)
→ 保留 40 个时间点, 上采样回 2500
```

**方向 B：仿 CSFM 加 patch 分支**
```
保留分类路径, 并行加 patch 嵌入分支:
  ECG → patch化(25点) → 100 个 token → Transformer → 重建
```

### ECG→PPG 的数据限制

| 需求 | 现状 |
|:--|:--:|
| paired ECG+PPG (VitalDB/MIMIC) | ❌ 需下载 + 签数据协议 |

### 结论

生成任务**暂缓**：一是 GAP 架构不匹配，二是缺 paired 数据。等语言 + 回归任务做出成果后，再评估是否值得投入。

---

## 时间线与优先级

| 优先级 | 实验 | 预期工时 | 类型 |
|:--:|:--|:--:|:--|
| 🥇 | **语言任务**（投影+LLM 报告/问答） | 3-4 周 | 语言 |
| 🥈 | **回归任务**（年龄/LVEF） | 1-2 周 | 回归 |
| 🥉 | **生成任务**（掩码重建/ECG→PPG） | 3-5 周 | 生成（暂缓） |

**当前阶段** = AUC + Gate + Fisher（分类核心，已完成）  
**扩展阶段** = 语言任务 → 回归任务 → 生成任务（保留分类，多任务覆盖）
