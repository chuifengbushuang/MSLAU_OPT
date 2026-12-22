# V2-NOADAPT 改动说明：MAFA-v2 自适应融合 → 普通求和融合

| 项目 | 内容 |
|---|---|
| 仓库 | `git@github.com:chuifengbushuang/MSLAU_OPT.git` |
| 新分支 | `kvasir-p5-mafa-v2-noadapt`（基于 `kvasir-p5-mafa-v2-cont` @ `c18c2c1`） |
| 提交 | `b239f2f` feat: replace MAFA-v2 adaptive fusion with plain sum fusion |
| 日期 | 2026-12-22 |
| 原版副本 | 服务器 `/home/zsy/projects/mslau-net-backup-20261222`（`kvasir-p5-mafa-v2-cont` @ `c18c2c1`，未改动） |

## 1. 背景与目标

按要求，把 MAFA-v2 适配器（`HieraBlockAdapterMAFAv2`）中的**自适应融合**改为**仅融合**：

- 去掉自适应分支选择机制（`[GAP;GMP]` 描述子 → LayerNorm → 选择 MLP → softmax 分支权重）；
- 多尺度分支输出直接逐元素求和完成融合；
- 模块其余部分（多尺度卷积分支、残差回注、训练/评测接口）保持不变。

## 2. 改动前后对比

### 2.1 原版（`kvasir-p5-mafa-v2-cont`，自适应融合）

设 Hiera block 输入为 `X`，适配器 bottleneck 维度 `d = 32`：

1. 下投影：`F = GELU(Conv1×1^{C→d}(X))`
2. 多尺度分支：`F_k = GELU(Conv_{k×k}^{d→d}(F))`，`k ∈ K_s`
   - `K_s = {1,3,5,7}`，当 `C ∈ {144, 288}`
   - `K_s = {1,3}`，当 `C ∈ {576, 1152}`
3. 双池化描述子：`g_k = [GAP(F_k) ; GMP(F_k)] ∈ R^{2d}`
4. 拼接 + 层归一化：`z̃ = LN([g_1; …; g_n]) ∈ R^{2nd}`
5. 选择网络：`s = W_2 · GELU(W_1 · z̃)`（`W_1: h×2nd`，`W_2: nd×h`，`h = 64`）
6. 分支维 softmax：`α_{k,c} = softmax_k(s_{k,c})`
7. **自适应加权融合**：`F̂ = Σ_k α_k ⊙ F_k`
8. 上投影（零初始化）：`Δ = Conv1×1_{0-init}(F̂)`
9. 回注：`y = Block(X + Δ)`

### 2.2 新版（`kvasir-p5-mafa-v2-noadapt`，普通融合）

第 1、2、8、9 步不变；第 3–7 步整体删除，替换为：

> **普通求和融合：`F̂ = Σ_k F_k`**（逐元素相加，无可学习权重）

### 2.3 代码改动（`networks/mslau_net.py` 中的 `HieraBlockAdapterMAFAv2`）

- 删除 `__init__` 中的 3 个子模块：`fusion_norm`（LayerNorm）、`fusion_fc1`、`fusion_fc2`；
- 删除 `forward` 中的双池化描述子构造、LayerNorm、MLP 与 softmax 权重计算；
- `forward` 融合部分改为：

```python
fused = branch_outputs[0]
for branch_output in branch_outputs[1:]:
    fused = fused + branch_output
```

- 以下内容保持不变：类名、构造函数签名（`stage_adaptive=True, hidden=64`）、`STAGE_KERNELS`、`down` / `branches` / `up`（零初始化）结构、输入输出形状。

## 3. 修改文件清单

| 文件 | 改动 |
|---|---|
| `networks/mslau_net.py` | `HieraBlockAdapterMAFAv2`：删除 3 个自适应子模块，`forward` 融合改为逐分支求和 |
| `kvasir_train.py` | `p5_sam2unet_mafa_v2` 启动日志文案同步更新为 plain fusion 说明 |

`git diff --stat`（相对 `c18c2c1`）：`2 files changed, 14 insertions(+), 34 deletions(-)`

## 4. 参数量变化（bottleneck `d = 32`）

Hiera-L 主干共 48 个适配器（C=144 ×3、288 ×6、576 ×36、1152 ×3）：

| Hiera 通道 C | 分支核 | 改前（自适应） | 改后（求和） | 每个适配器减少 |
|---:|---|---:|---:|---:|
| 144 | 1,3,5,7 | 120,816 | 95,536 | 25,280 |
| 288 | 1,3,5,7 | 130,176 | 104,896 | 25,280 |
| 576 | 1,3 | 60,448 | 47,776 | 12,672 |
| 1152 | 1,3 | 97,888 | 85,216 | 12,672 |
| **全模型合计** | | **3,613,296** | **2,891,568** | **721,728** |

改后整模型可训练参数（含 decoder）为 5,446,899。

## 5. 接口与兼容性

- `decoder_mode` / `adapter_mode` 名称不变：`p5_sam2unet_mafa_v2` → `block_mafa_v2`；训练/评测命令与 `V2CONT_HANDOVER.md` 第 7 节完全一致，无需改任何参数。
- 因删除了 `fusion_norm` / `fusion_fc1` / `fusion_fc2` 参数，V2-cont 已有 checkpoint（Stage1 / Stage2 的 best 权重）**不能**加载到新模块（state_dict 键不一致）；做此消融需要从零训练。
- 零初始化 `up` 仍保证训练初始为恒等映射（`y = Block(X)`）。

## 6. 版本与备份

- 原版完整副本（含自适应能力，未改动）：服务器 `/home/zsy/projects/mslau-net-backup-20261222`（分支 `kvasir-p5-mafa-v2-cont` @ `c18c2c1`）
- 原分支 `kvasir-p5-mafa-v2-cont`（本地与 GitHub）未改动
- 新版本：GitHub 分支 `kvasir-p5-mafa-v2-noadapt`（commit `b239f2f`）
  - 分支页：https://github.com/chuifengbushuang/MSLAU_OPT/tree/kvasir-p5-mafa-v2-noadapt
  - 建 PR：https://github.com/chuifengbushuang/MSLAU_OPT/pull/new/kvasir-p5-mafa-v2-noadapt

## 7. 验证

- `python -m py_compile networks/mslau_net.py kvasir_train.py` 通过
- 冒烟测试（CPU，dummy block，随机输入，C = 144 / 576）：
  - 分支核分别解析为 (1,3,5,7) / (1,3)；
  - 适配器内不存在任何 `fusion_*` 参数；
  - 零初始化时输出严格等于 `Block(X)`；
  - 随机初始化 `up` 后，前向输出与手工"分支求和 → 上投影 → 残差回注"结果完全一致（allclose）；
  - 整模型 `MSLAU_net(decoder_mode="p5_sam2unet_mafa_v2")` 可正常构建（48 个 MAFA-v2 适配器）。

## 8. 复现训练

与 `V2CONT_HANDOVER.md` 第 7 节命令完全相同（`--decoder_mode p5_sam2unet_mafa_v2`），区别仅在于需从零训练（不能加载 V2-cont 旧 checkpoint 作为初始化）。
