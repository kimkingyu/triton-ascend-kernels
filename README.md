# 昇腾 NPU 算子开发

| 项目 | 实现 | 源码 |
| --- | --- | --- |
| Mamba-2 分块状态算子 | Triton-Ascend | [kernel.py](kernel.py) |
| [QuantMatmulReluQuant](quant-matmul-relu-quant/) | Ascend C Cube + Vector 融合量化 | [kernel.asc](quant-matmul-relu-quant/kernel.asc) |

## Mamba-2 chunk_state_fwd：FP32 完整精度 + 合并访存优化版

当前生产采用 **R7 `x_trans`：FP32 dot/scale/累加/输出，tile `(64,128,32)`，静态 K 上界、constexpr strides**。源码 SHA-256 为 `b9f61576d8a31e17a8753ab129272c580cd01623394ec237903f1b88efa8caf6`，与真实 NPU 对照中的候选字节一致。只改变 `x` 的载入布局，不增加 shape 门槛；没有采用向量小 chunk 分支、HF32 或混合精度。

**本版已通过本地真实 NPU 的 14/14 正确性检查，并于 2026-11-14 21:51:22 提交平台（记录 id 6946，待评分）；源码已纳入 Git。**下文 1.55× / 1.67× 是历史源码 `69dde64eb63dc48da6bde5c4ca312d43c76784d753f82e18d66f1abde2feb604` 的官方公开例自测，不是本版成绩；历史高分基线与原始证据继续保留。

## 来源与生态关系

本仓是**独立开发仓**，不是任何华为官方仓的 fork，与下列仓库没有 fork 血缘或推送权限关系，仅作接口与生态引用。

- 算子语义对齐 vLLM `ssd_chunk_state._chunk_state_fwd` 与 Mamba-2 SSD 的 intra-chunk state 步骤，接口约定遵循昇腾 Triton（[triton-ascend](https://github.com/Ascend/triton-ascend)）的算子开发与 `tl.dot` 精度约定。该仓为 GitCode 的镜像，实际上游在 `gitcode.com/ascend/triton-ascend`。
- 同生态的已调优算子示例见 [Ascend/triton-ascend-ops](https://github.com/Ascend/triton-ascend-ops)（`src/`、`tutorial/`）。本仓尚未按该仓目录规范重构，未向其提交 PR。
- 本仓对应赛题：昇腾 Triton 算子开发挑战赛 ·（中级）Mamba-2 分块状态算子。比赛正式交付路径为 GitCode 仓 `Ascend/triton-ascend-kernels` 的 `experimental` 分支，该仓在 GitHub 上无对应镜像。

测量与调试证据保存在开发工作区的 `.narrafork/` 目录，**不随本仓发布**；下文以文件名提及的 CSV、zip 均指该本地归档。

## 当前版本：R7 本地设备对照（非官方评分）

- 正确性：14/14 PASS，包括非连续输入、尾块、空块、两条公开例及非法 GQA 比例拒绝。依据为本地归档 `correctness-public.csv`。
- 两条公开例采用真实设备 profiler，预热 3 次、每段采样 10 次、两轮 baseline-before / candidate / baseline-after 对照。结果来自本地归档 `public-profile.csv`：

| 公开例 | 冻结基线设备耗时 ms | 本版设备耗时 ms | 相对冻结基线 | 最大轮内基线漂移 |
| --- | ---: | ---: | ---: | ---: |
| chunkstate-001 | 5.734304 | 0.134659 | 42.58× | 12.94% |
| chunkstate-002 | 48.298826 | 1.000918 | 48.25× | 4.52% |

这里的基线固定为源码 `7f6b7285fd3af71ff2f073ef8d5d71a29691f2dc59db47b4275b53777e997750`，**不是官方 golden，也不是历史 69dde 高分版本**。表中比值不能当成官方加速比或排行榜分数；两轮基线漂移仍须保留，不能据此宣称跨环境稳定性。

本地归档 `device-profile.csv` 的七例性能集合只有五例完成有效对照：`main_k8`、`main_k16` 的 `x_trans` 正确性通过，但冻结基线出现非有限输出，二者未形成性能对照，整套七例平均值因此被拒绝。不能把 14/14 正确性通过写成全部性能通过。

原始归档 `r7-evidence-001.zip` SHA-256 为 `1b6f79f402bef6670592709a40c92e6f4291ee028bbf021c0054edfac406b5b3`。本版保留完整原始失败与 profiler 数据，不修改官方定义或容差。

## 历史官方 CLI 实测（2026-11-13，69dde 合并访存版本）

| 公开例 | 候选耗时 ms | 参考耗时 ms | 官方加速比 | 状态 |
| --- | ---: | ---: | ---: | --- |
| chunkstate-001 | 2.883303 | 4.473168 | 1.551404× | PASSED |
| chunkstate-002 | 21.378047 | 35.758892 | 1.672692× | PASSED |

正式两例最大绝对误差分别为 1.66893e-6、1.90735e-6；matmul demo 两例也均通过。同一实例、同一 `step_trace_time.csv` 口径，为官方 profiler 的 Computing 时间。

## 历史 69dde 版本相对 R3b 的提升

| 公开例 | R3b | 历史 69dde 版本 | 变化 |
| --- | ---: | ---: | ---: |
| chunkstate-001 | 0.401600× | 1.551404× | 3.86× |
| chunkstate-002 | 0.439876× | 1.672692× | 3.80× |

历史 69dde 版本将 `x` 从 `[BLOCK_M, BLOCK_K]` 改为 `[BLOCK_K, BLOCK_M]` 载入后再 `tl.trans` 转回，当时仅在 `stride_x_hdim==1`、`chunk_size>=BLOCK_K`、`hdim%BLOCK_M==0`、`dstate%BLOCK_N==0` 时启用。本版 R7 不继承这些门槛：统一采用转置载入，按原 stride 寻址，以 `valid_k[:, None] & (m[None, :] < hdim)` 完整掩码保护小 chunk、尾块及非整 tile；连续 `m` 时可合并访存，非连续输入仍使用真实步长。循环固定为 `range(0, chunk_size, BLOCK_SIZE_K)`，16 个 stride 参数保持 `tl.constexpr`，不读取测试编号、seed 或输入值。

## 历史 profiler 观察（不作为本版 lowering 结论）

历史 `chunkstate-002` 的 `kernel_details.csv` 记录 `MIX_AIC`、`Block Dim=1024`、`HF32 Eligible=YES`、`aic_mac_ratio=0.004`、`aiv_scalar_ratio=0.985`，提示当时源码/编译配置存在标量或控制路径开销。这些计数器可能重叠，不能直接解读为可相加的时间占比，更不能推导所有 FP32 `ieee` dot 必然标量化、改访存无收益。R7 仍保留 `ieee`，转置载入已有独立设备对照收益。历史 tile 扫描和 `BLOCK_K>=128` 的 `BiShengHIR pipeline` 失败也仅适用于当时环境，不证明本版全局最优；`HF32 Eligible=YES` 不代表启用 HF32，本版没有采用 HF32。

## 上一版（R3b）官方 CLI 实测（2026-11-12，供对照）

| 公开例 | 候选耗时 ms | 参考耗时 ms | 官方加速比 | 状态 |
| --- | ---: | ---: | ---: | --- |
| chunkstate-001 | 10.9102335 | 4.381546 | 0.401600× | PASSED |
| chunkstate-002 | 80.1408787 | 35.252016 | 0.439876× | PASSED |

官方 Score Summary：2/2 通过，Avg Speedup=0.420738×。正式两例最大绝对误差分别为 1.66893e-6、1.90735e-6；两次 kernel signature 检查均未发现不匹配。matmul demo 两例也均通过。

本轮使用未改动的 R3b FP32 源码、CANN8.5、torch/torch-npu2.9 和 Triton-Ascend3.2。四份参考/候选 `step_trace_time.csv` 各10个 Computing 样本的均值与 traces 耗时逐一吻合；不能与下文自建端到端计时混用，因此先前自建基准的约6×不能当作官方加速比。

原始包已回存到 `.narrafork/artifacts/official-eval-return-20261112-013907.zip`，SHA-256 为 `544266b8039c62acf9fe2644a9710583fff70faf7e772c3093dca023ae1be184`；包含40份 profiler CSV、官方日志/HTML/traces/输入快照。完整归档、原始 traces 与生产源码哈希校验通过，核验报告为 `.narrafork/artifacts/official-eval-verified-20261112-013907.json`。核验器已补齐 `work/.../profile/...` 嵌套目录清单，不再漏列CSV。

## 历史自建端到端 NPU 对照结果（非官方计时）

同一个 Ascend910B4 实例、同一批输入（seed=137）、同一进程，预热3次、同步计时10次。参考为题库提供的 PyTorch reference，R2 为冻结的原基线。

| 公开案例 | reference | 冻结 R2 | R3b FP32 | 相对 R2 | 相对 reference |
| --- | --- | --- | --- | --- | --- |
| chunkstate-001 | 66.7187 ms | 20.7443 ms | 11.1931 ms | 1.8533x | 5.9607x |
| chunkstate-002 | 521.6550 ms | 159.9779 ms | 80.3790 ms | 1.9903x | 6.4899x |

- 两例阈值内匹配率均100%，最大绝对误差分别为 `1.1921e-6`、`1.9073e-6`。
- 计时是包含 host 发射和同步开销的端到端中位数，不是纯设备指令耗时。NPU Event 区间亦可能包含等待 host 发射的空隙；原始样本已完整保存，未据此伪造设备侧时间。
- 环境：Python 3.11.14、CANN8.5.0、torch2.9.0+cpu、torch-npu2.9.0、Triton-Ascend3.2.0，实际设备为 Ascend910B4。torch 的 +cpu 标签不等于在 CPU 执行，本次候选实际在 NPU 上运行。
- BF16 大 tile 与 FP32 大 tile 速度接近，却增加了中间舍入误差。因此在速度差距小于5%时选择完整精度路径；BF16/FP16 只保留为显式实验选项，不是生产默认。

### 额外真实 NPU 回归

| 回归 | 结果 | 最大绝对误差 |
| --- | --- | --- |
| 正式生成器 varlen_mode=1 | 100%匹配 | 2.1458e-6 |
| 非整除 M/N 与尾块 | 100%匹配 | 1.7881e-7 |
| 空尾 chunk | 100%匹配 | 1.7881e-7 |
| 单 token | 100%匹配 | 0 |

这些是额外回归，不冒称新增官方公开题。其 oracle 在 CPU 计算，候选在真实 NPU 执行。空块还分别使用 NaN、12345 预填输出，验证空切片被实际写成精确的零，而非靠分配器残留碰巧通过。

## 两个实际发现的编译/运行问题

1. 首版动态尾块分支曾触发 MLIR `scf.if` UB/GM memref 类型不一致。改为单一 masked K 循环及显式 `acc += dot` 后，原 R2 通过两条公开案例。
2. 后续边界测试发现，R2 和初始 BF16 候选在零次循环时会向空 chunk 写入非零残留值。NaN/12345 预填诊断确认这不是简单的漏写，也不是 BF16 舍入误差。

R3b 将空 chunk 独立物化零并 store；正长度分支中的初始化、循环和 store 自闭环，不让 `acc` 作为动态 if 的 region 结果合并。具体后端累加器生命周期机制仍需进一步 IR/profiler 取证，不能仅凭症状声称已证明某个 L0C 原因。

原始失败和诊断数据均保留。冻结 R2 **仅作为已测公开案例基线**，已知不满足空块回归，不能再称作完整功能回退实现。

## 正式接口与计算

```python
# kernel.py::run，位置参数顺序以正式 definition.json 为准
states = run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size)
```

| 参数 | 正式布局与类型 |
| --- | --- |
| B | `[T,G,N]` BF16 |
| x | `[T,H,M]` BF16 |
| dt、dA_cumsum | `[H,C,K]` FP32 |
| cu_chunk_seqlens | `[C+1]` int32；入口也接受边界列表 |
| chunk_size | 正整数 K |
| 返回 states | 单个 `[C,H,M,N]` FP32 Tensor，不是 tuple/dict |

```text
scale[k] = exp(min(dA[h,c,K-1] - dA[h,c,k], 0)) * dt[h,c,k]
states[c,h,m,n] = sum_k float32(x[k,h,m]) * scale[k] * float32(B[k,group(h),n])
```

H 必须是 G 的整数倍，`group(h)=h//(H/G)`。本算子只计算 chunk 局部状态，不包括完整 Mamba-2 前缀运算或跨 chunk 递推。尾块仍读取固定 `K-1` 衰减槽位。

正式 run 只做元数据校验，按评测器约定使用有效边界，不在 host 读回 NPU 输入。数值计算全部由 Triton 完成，无 CPU/PyTorch 算术回退。当前只验证了表中范围，不承诺所有隐藏 shape、非连续 stride、其他芯片或其他 SDK 均已通过。

## 开发接口与文件

`chunk_state_fwd(..., semantics="legacy", dot_precision="fp32", block_sizes=(64,64,32))` 保留历史开发接口；正式评测始终使用 run。

- legacy 不截断指数差值，FP32 缩放 B 后转换为 X dtype，默认输出 X dtype，支持 packed/batched 并检查边界值。
- competition 默认完整FP32，只有显式 dot_precision=bf16/fp16 才进行 dot 输入近似；输出仍为FP32。不能拿近似 CPU 参考替换正式 oracle。
- 生产常量 RUN_DOT_PRECISION=fp32、RUN_BLOCK_SIZES=(64,128,32) 是固定配置，不按测试编号或数据内容硬编码。
- `kernel.py`：真实生产源码。`reference.py`：独立 CPU 参考和严格输入检查，不打进正式 sources。
- `build_solution.py`：可重复生成独立候选，默认拒绝覆盖；无上传或提交行为。
- `benchmark_r3.py`：同输入基准对照与额外回归。实测使用脚本 SHA `99235894125c60ce33b0de808dbdeb471aaafc0ce0ec3969c8a8bbcd63ea5e75`，快照保存在本地 artifacts。后续仅将配置生成器改为与生产默认 tile 解耦，计时及数值检查逻辑未变。
- `run_official_cases.py`：简单真实 NPU 检查入口，不是官方评分器。
- `run_kernelbench.py`：调用未改动的官方 `npu-kernelbench eval` 的启动器，不实现替代评分。
- `sweep_configs.py`：tile/精度候选枚举与本地可验证检查工具，见下节。
- `assets.png`：历史 R3b 原始 Notebook 截图，不是本版结果或绘制的模拟结果。

## tile / 精度扫描（本地只做可验证部分，延迟待 NPU）

`sweep_configs.py` 只改 `build_solution` 允许的显式编译期常量，不触碰官方容差或计时。现在默认只枚举 FP32 × BLOCK_M∈{16,32,64} × BLOCK_N∈{32,64,128} × BLOCK_K∈{16,32,64,128}，共36组；这不是推荐全量真机扫描。BF16/FP16须显式指定且仅是未验证实验，不作为本轮提交候选。任务书要求乘加与exp使用FP32，公开容差通过本身不能替代计算精度要求。

```bash
.venv/Scripts/python.exe competitions/01_official/2026TritonAscendOpDevChallenge/03_chunk_state_fwd/kingkingyu/sweep_configs.py --output-dir <新目录>
```

工具对每个候选生成独立solution，核对签名、常量及哈希，把内嵌源码物化成临时 `kernel.py`，读回一致性检查和语法解析后才调用官方 `run_ast_scan`。本地结构检查与官方AST执行/通过状态分别记录；缺SDK、读取失败或异常不能算官方通过。`--dry-run` 仅校验和枚举，不创建候选目录、不加载扫描器或发射NPU。

**更正历史结论**：早期扫描工具把JSON而非.py传给官方扫描器，后者直接跳过，因此“108组全过官方AST”无效。已加入真实黑名单ctypes/vllm负向测试并修复；R3b本身的单独.py检查及真实官方CLI通过不受影响。默认SDK缺失曾是 `HERE.parents[5]` 层级写错，现为 `parents[4]`；先前归咎Git Bash中文路径没有依据。Windows扫描器默认文本编码与UTF-8可能不同，现分别记录物化字节哈希与规范UTF-8源码哈希并严格读回。

扫描工具仍不计时、不判数值精度、不选优。当前生产已采用本地真实 NPU 验证的 R7 `x_trans`，保持 FP32 `(64,128,32)`；本版官方 CLI 验证与正式提交尚未完成，不能沿用历史官方成绩作为本版验收。

## R4：六候选已完成真机验证，保留为实验结果

- `analyze_official_profile.py` 流式读取原始CSV而非巨大trace_view.json：已确认每步候选只有一个kernel，两个案例aiv_scalar_ratio约0.997。计数器不可直接相加；这提示设备标量/控制路径值得查，并未证明具体瓶颈。
- `build_r4_candidates.py` 仅接受冻结R3b源码哈希，生成对照、K64、K128、M32、固定chunk_size上界masked循环、固定循环加stride constexpr共六组。后两组保留动态length mask、空块独立store和64位索引，不读取数据进行host特判。
- `run_r4_regressions.py` 包含固定12组边界、两次同输入确定性检查、空块NaN/12345预填验证；CPU只运行契约测试，缺NPU明确UNAVAILABLE，不标PASSED。
- `run_r4_candidates.py` 串行NPU0、最多6个候选、计算阶段总预算3600秒。每组先过全部边界再跑两条原始公开例，缺失/失败均保留；仅对达到初筛目标者与R3b追加确认轮，始终不自动采用。原始定义/容差、seed200、5预热/10迭代和反作弊不变。
- 本轮本地回归：**401 passed / 13 skipped / 1 xfailed**，Black22.10.0/compileall通过。六候选真实.py静态扫描已通过（`.narrafork/artifacts/r4-actual-ast-001.json`），不代表NPU编译、正确性或提速。

候选快照在 `.narrafork/artifacts/r4-fp32-candidates-001/`；基线诊断在 `r4-profile-analysis-001.json`。生产源码、旧证据和截图未替换，也未提交作品。

### R4 实际结果（同一910B4、原隔离环境）

| 候选 | 001 耗时 ms | 002 耗时 ms | 001 官方加速比 | 002 官方加速比 |
| --- | ---: | ---: | ---: | ---: |
| R3b 对照 | 10.874169 | 80.926468 | 0.405985× | 0.436611× |
| K64 | 10.846290 | 81.682216 | 0.404879× | 0.432595× |
| K128 | 10.838846 | 81.596878 | 0.418052× | 0.442691× |
| M32 | 10.309269 | 81.701486 | 0.439802× | 0.444036× |
| 固定 K 循环上界 | 10.886247 | 81.850445 | 0.404286× | 0.430634× |
| 固定 K + stride constexpr | 6.401279 | 45.518815 | 0.692082× | 0.779918× |

六候选均通过各自12组边界与2条官方公开例，合计72组边界检查、12条官方公开例结果；每组边界还重复同输入检查确定性。最后一组相对本轮R3b耗时改善1.69875×/1.77787×，源码SHA256为 `7f6b7285fd3af71ff2f073ef8d5d71a29691f2dc59db47b4275b53777e997750`。它仍慢于官方参考，未达到任务书>1.2×目标，因此本轮不升级为生产默认，也未触发达标候选确认轮；不声称跨轮稳定性或隐藏测试全部通过。

大用例的aiv_scalar_ratio从约0.9969降至0.0281，aiv_mte2_time从约121.04us升至43874.44us。这是改变stride特化后的设备计数器观察，支持下一轮排查数据搬运；计数器可能重叠，不能直接当成可相加的精确时间占比。

完整R4证据已回存：`.narrafork/artifacts/r4-evidence-002.zip`（SHA256 `a7a87295a1bee0330f354920338c9833fc7f8b1c51fd7f22a62e23c0fa092185`），703个文件哈希核验通过，含120份profiler CSV；`r4-evidence-verified-002.json`记录逐例源码/配置/原始traces/Computing样本交叉校验。实际计算预算2400秒，运行约1376秒。首包曾因Windows CRLF与Git blob LF的题目哈希不同在启动前拒绝；日志留存，第二包仅修复换行规范化校验，未改定义或容差。

## 可追溯的测试来源与结果

正式公开题库：`https://gitcode.com/linjianyong00111/Triton-1`，版本 `78d27fb86f9f172d58e5d86f6e7adc20acbe89f0`，目录 `公开案例题/Mamba-2 分块状态算子/`。

公开 workload 的 max_atol=max_rtol=0.05；已核对的评测器版本 `3e0bae2e8b7ee469ba9ed5755d44976cc71047ad` 按逐元素 `0.05+0.05*abs(ref)` 门限统计，默认至少99%匹配。没有修改这些条件来放行候选。

本地 `.narrafork/artifacts/` 保留：
- `r3-benchmark-unfixed.json`：首次大 tile 提速但空块失败，未采用。
- `empty-diagnostic.json`：R2/BF16、NaN/12345预填的真实逐块诊断。
- `r3b-benchmark.json`：修复版完整原始样本、事件区间、环境、源码哈希及4组回归。
- `benchmark-r3b-measured.py`：与云端实测 SHA 一致的脚本快照。
- `chunk-state-solution-r3b-fp32-n128.json`：与实测选中包逐字一致的冻结文件。
- `chunk-state-solution.json`：历史推荐上传包，不视为当前 R7 生产源码的打包或验收证据。
- R1/R2旧报告和旧截图仍保留；不能把旧证据当成新源码的验证。

历史原始报告均回传后核验完整 SHA-256，不是手工改写测量数值。该阶段 IR 缓存观察未得到可用文件，没有据此虚构 IR 或设备结论；R7 的本地设备 profiler 数据单列于文首，仍不据此推断未核实的具体 lowering。

## 本地验证与打包

Windows 使用仓库 `.venv/Scripts/python.exe`，不要误用 Amesim 的 Python3.6：

```bash
.venv/Scripts/python.exe -m pytest competitions/01_official/2026TritonAscendOpDevChallenge/03_chunk_state_fwd/kingkingyu/tests -q -ra
.venv/Scripts/python.exe competitions/01_official/2026TritonAscendOpDevChallenge/03_chunk_state_fwd/kingkingyu/build_solution.py --output candidate.json
```

Python3.12 / torch2.6 CPU 的本地回归与真实 NPU 验证是两回事。NPU用例在本地会明确 skip，历史不兼容 FP32 golden 对照严格 xfail；这些都不是通过。当前具体数量见最终运行记录。

打包时 sources 只包含 kernel.py，不含参考计算和测试。正式 run 不依赖 reference 模块；legacy 延迟导入只用于本地开发。作者 kingkingyu，入口 kernel.py::run，destination_passing_style=false。生产源码需通过官方 AST 合规检查。

## 官方 CLI 接入与复现方法

`run_kernelbench.py` 只调用未改动的官方 `npu-kernelbench eval`，不实现替代评分。R3b 单文件包已通过官方静态及运行时检查，生产源码和冻结包没有改动。本轮由用户在原Notebook手动启动驱动，随后恢复浏览器访问并回存核验了完整结果；实测数据见本文顶部。

启动器固定记录官方默认配置：seed=200、预热5次、迭代10次、NPU0、参考计时开启，`ast_scan` 与 `kernel_signature` 保持开启。正式题运行全部公开 workload，不加 `--limit`，不使用 `--resume`。demo 仅取官方 matmul_triton 的前两例；两阶段各用独立的输出目录。

沿用现有 CANN、torch、torch-npu 和 Triton，先创建隔离 Python 环境并核对缺失依赖，不直接运行系统升级脚本，也不 `uv sync`。若独立环境不在 SDK 的 `.venv` 中，使用 `--launcher python --python /实际隔离环境/bin/python`；启动器会确认实际加载的 CLI 来自指定 SDK 源码。

```bash
# 云端示例路径：先核对环境和安装评测器依赖；不在本地 Windows 上跑 NPU。
RUNNER=/opt/atomgit/my-chunk-state/run_kernelbench.py
SDK=/opt/atomgit/ascendc-kernelgen-data/npu-kernelbench
TOPIC="/opt/atomgit/kernelbeanch-example/公开案例题/Mamba-2 分块状态算子"
SOLUTION=/opt/atomgit/my-chunk-state/solution.json

# 输出目录的父目录必须已存在；拒绝覆盖任何已有轮次。
python "$RUNNER" --sdk "$SDK" --topic "$SDK/tests/samples/matmul_triton" --solution "$SDK/tests/samples/matmul_triton/solution.json" --output-dir /opt/atomgit/demo-official-001 --demo

# 仅在 demo 真正通过后再运行正式题。
python "$RUNNER" --sdk "$SDK" --topic "$TOPIC" --solution "$SOLUTION" --output-dir /opt/atomgit/chunk-official-001 --expect-source-sha256 69dde64eb63dc48da6bde5c4ca312d43c76784d753f82e18d66f1abde2feb604
```

加 `--dry-run` 只核对输入并打印命令，不创建结果目录、不启动 CLI、不探测 NPU。实际运行会保存 `run.json`、输入快照、配置、stdout/stderr、官方日志、traces.jsonl、HTML、work 和 profile 目录，并计算文件 SHA-256。**退出码0不是通过凭据**：启动器还要求 UUID 完整且无重复、每条 PASSED、正确性字段有效、参考/候选耗时和加速比均为有限正数；异常、缺报告或不完整覆盖均判失败。

官方 profiler 本身可能回退 NPU Event。CSV 文件清单只证明文件存在，不能单凭该清单宣称使用了纯设备计时；具体口径须核对原始日志与 CSV。官方 CLI 的公开例自测也不等于排行榜或主办方最终复审。

本地接入验证：新增67项CPU契约测试，全目录 **174 passed / 13 skipped / 1 xfailed / 0 failed**，并通过仓库指定 Black22.10.0 和语法检查。模拟报告仅在 pytest 临时目录生成，不作为实测证据。真实推荐包 dry-run 已核对；本机官方模块导入探测因缺少 rich 停止，日志另存，`official_cli_started=false`，没有尝试以 Windows CPU 冒充 NPU 评测。

本次没有系统升级、付费开通、并行申请第二张NPU或提交作品。云端文件受实例时限影响，可靠备份以本地源码、结果与截图为准。
