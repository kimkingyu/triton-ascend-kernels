# Mamba-2 chunk_state_fwd 算子设计方案

- **算子名称**：`chunk_state_fwd`（Mamba-2 / SSD intra-chunk state 前向算子）
- **适配硬件**：Atlas A2 系列推理/训练产品（如 Ascend 910B）
- **编程语言**：Triton（基于 Triton-Ascend）
- **交付团队**：kingkingyu
- **当前实现**：R7 `x_trans`，源码 SHA-256 `b9f61576d8a31e17a8753ab129272c580cd01623394ec237903f1b88efa8caf6`；FP32、静态 K 上界、constexpr strides、无额外 shape 门槛的转置载入。向量小 chunk 候选、HF32 和混合精度均未采用。本版尚未官方提交或创建 Git 提交。

---

## 1. 需求分析

### 1.1 chunk_state_fwd 算子现状分析

#### 业务背景与算法原理
在 Mamba-2 状态空间模型（State Space Duality, SSD）架构中，`chunk_state_fwd` 是 SSD 分块分解算法的第 2 步核心算子。对于给定的序列输入 $x$ 与低秩因子 $B$，算子在各个 chunk 内按连续状态空间衰减权重进行加权累加，生成当前 chunk 的局部隐藏状态 `states`，供后续跨 chunk 状态传递（`state_passing_fwd`）和状态扫描（`chunk_scan_fwd`）使用。

数学上，对于 chunk 索引 $c$、head 索引 $h$、低秩组索引 $g(h) = \lfloor h / (H/G) \rfloor$（$H$ 为总 head 数，$G$ 为 `ngroups`），chunk 静态容量为 $C_s$（即 `chunk_size`），有效 token 数为 $L_c \le C_s$：

$$\mathrm{scale}_{h,c,k} = \exp\Bigl(\min\bigl(\mathrm{dA\_cs}[h,c,C_s-1] - \mathrm{dA\_cs}[h,c,k],\,0\bigr)\Bigr) \cdot \mathrm{dt}[h,c,k]$$

$$\mathrm{states}[c,h,d,n] = \sum_{k=0}^{L_c-1} x[s_c+k,\,h,\,d] \cdot \mathrm{scale}_{h,c,k} \cdot B[s_c+k,\,g(h),\,n]$$

其中：
- $s_c = \mathrm{cu\_chunk\_seqlens}[c]$ 为 chunk 起始全局偏移；
- $k \in [0, L_c)$ 为 chunk 内部相对时间步；
- $d \in [0, P)$ 为特征维度 `headdim`；
- $n \in [0, N)$ 为状态维度 `dstate`。

#### GPU 版 Triton 算子实现分析
在 GPU 参考实现（vLLM / Mamba-2 官方 `ssd_chunk_state.py`）中：
1. **并行分块**：采用逻辑 Grid 划分，Grid 维度映射至 `(num_pid_m * num_pid_n, nchunks, nheads)`；
2. **K 维内循环**：沿 chunk 长度以 `BLOCK_SIZE_K` 为步长遍历，在片上 SRAM 累加 $P \times N$ 的中间矩阵乘；
3. **数据类型**：$x$ 与 $B$ 以 BF16 加载，在 FP32 精度下完成 $scale$ 计算与 `tl.dot` 矩阵乘累加。

#### 昇腾 NPU 架构适配挑战
1. **多核物理映射限制**：昇腾 AI Core 采用物理核强绑定模式，硬件逻辑块折叠机制（auto-blockify）对 Grid 的规整性与独立性要求严格。
2. **计算单元与访存布局耦合**：昇腾 AI Core 内部由 Vector Core 与 Cube Core 组成。历史源码/编译配置曾观测到 `aiv_scalar_ratio` 约 99.7%，提示当时有标量或控制路径开销；不能据此断言所有 `input_precision="ieee"` 都会标量化，也不能认定改访存无收益。本版仍采用 IEEE FP32，转置载入后的收益以独立设备 profiler 对照为据。HF32 未采用，不能将硬件 eligible 字段当成已启用或提速证明。
3. **片上内存（UB）容量约束**：Atlas A2 单核片上 Unified Buffer 约 192KB，若分块过大（如 $K=256$）极易触发 UB 溢出编译失败；必须精确计算双缓冲（double buffer）和 Tile 大小。
4. **Varlen 尾块与空块保护**：连续批处理（Continuous Batching）场景中存在尾块不满（$L_c < C_s$）及零长度 chunk（$L_c = 0$），必须严格防止内存越界读写及动态分支中累加器未清零的问题。

#### 算子整体流程（图）

```
输入张量 (Packed 布局)
├── B [seqlen, ngroups, dstate] (BF16)
├── x [seqlen, nheads, headdim] (BF16)
├── dt [nheads, nchunks, chunk_size] (FP32)
├── dA_cumsum [nheads, nchunks, chunk_size] (FP32)
└── cu_chunk_seqlens [nchunks + 1] (INT32)
                    │
                    ▼
     [Grid 调度: pid_m, pid_n, pid_c, pid_h]
                    │
          ┌─────────┴─────────┐
     Lc == 0 ?             Lc > 0 ?
          │                   │
   [独立分支写零]      [沿 K 维按 BLOCK_SIZE_K 循环]
   [states <- 0.0]            │
          │            ├── 动态掩码加载 x, B, dt, dA_cs
          │            ├── 计算 delta = min(last - da, 0.0)
          │            ├── 计算 scale = exp(delta) * dt
          │            ├── 加权 w = B * scale[:, None]
          │            └── Cube 累加: acc += tl.dot(x, w)
          │                   │
          └─────────┬─────────┘
                    ▼
           [写入 Global Memory]
      states [nchunks, nheads, headdim, dstate] (FP32)
```

---

### 1.2 算子原型

#### 原型设计
对外统一 Python 接口原型：
```python
def chunk_state_fwd(
    B: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    cu_chunk_seqlens: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Mamba-2 intra-chunk state 前向计算"""
```

#### 输入输出参数表

| 参数名 | 类别 | 数据类型 (dtype) | 维度 (shape) | 物理布局格式 | 语义介绍 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `B` | 输入 | BFLOAT16 | `[seqlen, ngroups, dstate]` | ND (最后维连续) | SSM 低秩参数矩阵，按 `ngroups` 分组 |
| `x` | 输入 | BFLOAT16 | `[seqlen, nheads, headdim]` | ND (最后维连续) | 输入序列激活特征 |
| `dt` | 输入 | FLOAT32 | `[nheads, nchunks, chunk_size]` | ND | 预计算的 per-head 离散时间步步长 |
| `dA_cumsum` | 输入 | FLOAT32 | `[nheads, nchunks, chunk_size]` | ND | 预计算的 $\mathrm{cumsum}(\mathrm{dt} \cdot A)$ per chunk |
| `cu_chunk_seqlens` | 输入 | INT32 / INT64 | `[nchunks + 1]` | ND (1D 连续) | Packed 序列上各 chunk 的起止全局下标 |
| `chunk_size` | 属性/标量 | int | 标量 | - | 固定 chunk 逻辑容量，必须为 2 的幂 |
| `states` | 输出 | FLOAT32 | `[nchunks, nheads, headdim, dstate]` | ND (连续) | 计算得到的 intra-chunk 隐状态张量 |

---

### 1.3 相关约束

1. **维度整除约束**：必须满足 $H \pmod G == 0$，即 `nheads % ngroups == 0`；每个 GQA 组内的 head 共享同一张 $B$ 切片。
2. **块容量约束**：`chunk_size` 必须为 2 的幂（主验收为 256，同时覆盖 8, 16, 32, 128）。
3. **精度类型硬性约束**：
   - $x$ 与 $B$ 输入必须为 **BFLOAT16**；
   - $dt$、$dA\_cumsum$ 与输出 $states$ 必须为 **FLOAT32**；
   - 乘加与 $\exp$ 必须全程在 **FLOAT32 语义** 下完成，严禁通过强制将中间量截断至 BF16 来降低精度。
4. **访存连续性**：$B$ 的最后一维 `dstate` 连续（`stride(-1) == 1`），$x$ 的最后一维 `headdim` 连续（`stride(-1) == 1`）。
5. **设备约束**：所有张量位于同一 Ascend NPU 设备上，输入数据不得包含 NaN 或 $\pm\operatorname{Inf}$。

---

## 2. 需求详细设计（重点）

### 2.1 需求总体设计

本算子设计遵循以下核心架构原则：
1. **端到端融合 Kernel**：将数据搬运、指数衰减系数计算、标量广播乘法和矩阵乘累加融合在单个 Triton Kernel 内，避免向 Global Memory 反复写出中间激活；
2. **分层分块（Tiling）映射**：
   - 输出空间按 `(headdim, dstate)` 划分 Tile；
   - Grid 维度组织为 `(pid_m_n, pid_c, pid_h)`，将独立的 chunk 和 head 映射到不同处理块；
3. **IEEE FP32 路径**：`tl.dot` 显式使用 `input_precision="ieee"`，乘加与累加器保持 FP32；中间衰减项 `delta = min(dA_last - dA_cs, 0.0)` 与 `exp` 均以单精度计算，不采用 HF32 或 BF16/FP16 中间降精度；
4. **完备的边界防御与动态切分**：精确利用 `valid_k = k < length - offset` 动态掩码，确保尾 chunk  padding 区域不参与累加且不发生非法全局内存越界读。

---

### 2.2 算子设计

#### 优化思路与策略

##### 策略一：精度模式选择（实测结论：保留 `ieee`）

- **任务书约束**：任务书要求"乘加与 `exp` 须在 float32 中计算"，因此乘加路径必须保持 FP32 语义。
- **历史观察**：历史 HF32 对照比值为 0.998–1.018，未观察到明确加速；当时 profiler 的 `aic_mac_ratio=0.004`、`aiv_scalar_ratio=0.985` 只属于该源码和编译配置。计数器并非可直接相加的时间占比，也不能据此确认所有 IEEE dot 的 lowering 方式或断言访存优化无收益。
- **当前决策**：保持 `input_precision="ieee"`，正式 run 固定 `RUN_DOT_PRECISION="fp32"`，不启用历史开发接口中保留的 BF16/FP16 实验分支。HF32 没有采用；1.55× / 1.67× 仅属于历史源码 `69dde64eb63dc48da6bde5c4ca312d43c76784d753f82e18d66f1abde2feb604` 的官方公开例 CLI 自测，本版尚无官方评分，不能据此宣称本版达标。
- **证据边界**：`HF32 Eligible=YES` 不是启用 HF32 的证据。本版转置载入的本地设备加速仍在 IEEE FP32 路径上，不能反推具体硬件指令分派或隐藏测试表现。

##### 策略二：静态 K 上界、动态掩码与 stride 特化
- **循环设计**：本版采用 `for offset in range(0, chunk_size, BLOCK_SIZE_K)`，循环上界为静态容量，动态有效长度仅用于 `valid_k = k < length - offset`。尾部及超出有效长度的迭代通过 mask 禁止无效全局加载，零长度 chunk 则进入独立写零分支；不能将其描述为动态有效长度上界循环。
- **地址参数**：16 个 stride 参数保留 `tl.constexpr`，`seqlen` 也保持 constexpr；`pid_c`、chunk 起止偏移保持 int64。动态 K 和运行时 stride 是独立对照候选，均未合入本版。
- **Tile 尺寸选择**：
  - 基准 Tile：`BLOCK_SIZE_M = 64`，`BLOCK_SIZE_N = 128`，`BLOCK_SIZE_K = 32`。
  - 单核 UB 占用估算：
    - $x$ 块：$64 \times 32 \times 4\text{ B} = 8\text{ KB}$
    - $B$ 块：$32 \times 128 \times 4\text{ B} = 16\text{ KB}$
    - $acc$ 块：$64 \times 128 \times 4\text{ B} = 32\text{ KB}$
    - 双缓冲及临时向量开销约 $30\text{ KB}$，总片上占用 $< 90\text{ KB}$，安全处于 Atlas A2 192KB 上限内。
  - 对于大序列场景，备选 Tile 评测支持 `BLOCK_SIZE_K = 64`，以进一步压榨 Cube 算术强度。

##### 策略三：空 chunk 独立分支物化
- **问题**：在部分 varlen 分布中，可能出现相邻偏移相等（$s_{c+1} = s_c$ 即 $L_c = 0$）的空切片。若进入常规累加并尝试写入，易受未初始化累加寄存器或编译器 DCE 优化副作用干扰。
- **实现**：设置前置分支 `if length == 0:`，直接由 `tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)` 生成全零矩阵并通过掩码写回 Global Memory，分支间寄存器生命周期彻底解耦。

##### 策略四：GQA 跨核连续访存
- 通过 `pid_h // (nheads // ngroups)` 计算组索引 $g(h)$；
- 矩阵基址偏移 `b_ptr += start * stride_b_seqlen + g * stride_b_head`，充分利用连续 head 对共享 $B$ 切片的 NPU L2 Cache 命中。

##### 策略五：`x` 的合并访存载入（本版主要收益来源）

- **布局问题**：冻结基线按 `[BLOCK_M, BLOCK_K]` 载入 `x`，即 `x_ptr + m[:, None] * stride_x_hdim + k[None, :] * stride_x_seqlen`。连续 packed 输入的 tile 末维 `k` 跨越 `nheads * headdim` 个元素，不利于合并载入；这不等于已证明它是所有输入上的唯一瓶颈。
- **优化方法**：统一改用 `x_ptr + k[:, None] * stride_x_seqlen + m[None, :] * stride_x_hdim`，按 `[BLOCK_K, BLOCK_M]` 载入后经 `tl.trans` 转回 `[BLOCK_M, BLOCK_K]` 参与原 IEEE dot。掩码同步改为 `valid_k[:, None] & (m[None, :] < hdim)`；`B`、缩放、累加与输出路径不变。
- **边界与通用性**：本版没有额外 shape 门槛或回退分支，不要求末维连续、完整 K tile、M/N 整除。连续 `m` 时可合并访存，非连续输入仍按真实 stride 寻址；小 chunk 与不规则 M/N 由完整掩码保护。不读取测试编号、seed 或输入值进行调度，14/14 本地正确性通过也不等于所有隐藏形状已验证。
- **本版实测**：相对冻结源码 `7f6b7285fd3af71ff2f073ef8d5d71a29691f2dc59db47b4275b53777e997750`，两条公开例设备 profiler 耗时从 5.734304 / 48.298826 ms 降至 0.134659 / 1.000918 ms，约 42.58× / 48.25×。这是本地设备对照，非官方 golden 加速比或分数；两例两轮中的最大基线漂移分别为 12.94% / 4.52%，历史高分基线仍保留。
- **历史区别**：69dde 版本曾使用四项 constexpr 几何/步长门槛，其官方 CLI 1.5514× / 1.6727× 只属于历史版本，不能与本版无门槛方案或本地计时混用。

---

### 2.3 算子约束限制

1. **硬件要求**：仅支持昇腾 Atlas A2 系列架构（如 Ascend 910B），必须配套 CANN 8.0+ 及 Triton-Ascend 3.2+ 环境；
2. **输入形状必须满足契约**：
   - `x.ndim == 3` 且 `B.ndim == 3`；
   - `cu_chunk_seqlens.ndim == 1` 且元素单调不减；
   - `cu_chunk_seqlens[-1] == seqlen`；
3. **输出显存独立性**：`states` 张量不可与任意输入张量共享底层 storage 指针。

---

## 3. 可维可测分析

### 3.1 精度标准

#### 验证标杆
以任务书 `chunk_state_fwd_golden` 为基准实现（基于纯 PyTorch 在 FP32 下逐 chunk/head 进行高精度 einsum 累加）。当前 [correctness-public.csv](.narrafork/artifacts/r7-evidence-001/r7-work-003/correctness-public.csv) 记录 `x_trans` 的 14/14 正确性检查通过，包括非法 GQA 比例拒绝、非连续输入及两条公开例；这是本地 NPU 检查，不是本版官方 CLI 或最终复审通过。下列商业精度比值与工程目标不能仅凭该 PASS 记录视作已逐项认证。

#### 判定标准
1. **商业 L1 级精度标准**：
   遵循 `https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/commercial_standard.md`：
   - 最大相对误差比（$\mathrm{MARE}_{\mathrm{npu}} / \mathrm{MARE}_{\mathrm{cpu}}$）$\le 5.0$；
   - 平均相对误差比（$\mathrm{MERE}_{\mathrm{npu}} / \mathrm{MERE}_{\mathrm{cpu}}$）$\le 1.5$；
   - 均方根误差比（$\mathrm{RMSE}_{\mathrm{npu}} / \mathrm{RMSE}_{\mathrm{cpu}}$）$\le 1.5$。
2. **工程容限（BFLOAT16 输入宽容限）**：
   参考 vLLM `test_mamba_ssm_ssd.py` 判定标准：
   $$\mathrm{atol} \le 5 \times 10^{-2}, \quad \mathrm{rtol} \le 5 \times 10^{-2}$$
   测试要求 100% 样本点处于动态容差边界内，且输出张量严格无 NaN、$\pm\operatorname{Inf}$。

---

### 3.2 性能标准

1. **基本达标线**：算子整体端到端时延相比纯 PyTorch 实现基线（`chunk_state_fwd_golden`）加速比必须 **$> 1.2\times$**；
2. **性能主验收测试集（`chunk_size = 256`）**：

| 用例编号 | seqlen | nheads | headdim | ngroups | dstate | 业务对应场景 | 目标加速比要求 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Workload-1 | 2048 | 128 | 64 | 8 | 128 | Mamba-2 Prefill 2K | $> 1.2\times$ (目标 $> 30\times$) |
| Workload-2 | 8192 | 128 | 64 | 8 | 128 | Mamba-2 Prefill 8K | $> 1.2\times$ (目标 $> 30\times$) |
| Workload-3 | 4096 | 128 | 64 | 8 | 128 | Mamba-2 Prefill 4K | $> 1.2\times$ (目标 $> 30\times$) |
| Workload-4 | 8192 | 16 | 64 | 1 | 128 | TP=8 分片 Head 场景 | $> 1.2\times$ (目标 $> 30\times$) |
| Workload-5 | 2048 | 32 | 128 | 8 | 128 | 大 HeadDim 场景 | $> 1.2\times$ (目标 $> 20\times$) |

3. **目标测试规范**：后续验收计划预热 10 次后采集连续 30 次同步执行取中位耗时；这不是本次实际采样配置，也不能保证消除所有抖动。
4. **本版实际证据与缺口**：[public-profile.csv](.narrafork/artifacts/r7-evidence-001/r7-work-003/public-profile.csv) 使用预热 3 次、每段 10 次设备 profiler 采样、两轮 baseline-before / candidate / baseline-after 对照，两条公开例完成有效对照；相对对象是冻结 7f6b 基线，不是官方 golden。[device-profile.csv](.narrafork/artifacts/r7-evidence-001/r7-work-003/device-profile.csv) 的七例集合只有五例形成有效性能对照；`main_k8` / `main_k16` 的本版正确性 PASS，但基线出现非有限输出，整套七例平均值被拒绝，不发布总体加速比，不能宣称全部性能通过。向量候选未合入，历史高分基线继续保留。
5. **可追溯归档**：[r7-evidence-001.zip](.narrafork/artifacts/r7-evidence-001.zip)，SHA-256 `1b6f79f402bef6670592709a40c92e6f4291ee028bbf021c0054edfac406b5b3`。本版尚未官方提交，任务书相对 golden 的验收要求不能用这些本地相对基线结果替代。
