"""R6 候选模板：FP32 乘加走 cube，仅切换 tl.dot 的 input_precision。

本文件是实验模板，不是已验证的生产实现；生产 kernel.py 保持不动。

依据昇腾官方 triton.language.dot 文档：对 f32 x f32，input_precision 只有
"ieee" 与 "hf32" 两个取值，二者都在 Cube（Tensor Core）上执行，区别仅是
精度档位；Atlas A2（910B）的 tl.dot 原生支持 fp32 输入输出。R4 真机
profiler 显示写死 input_precision="ieee" 的 FP32 dot 几乎全部落在标量路径
（aiv_scalar_ratio≈0.997）。R6 的假设是：改用默认的 "hf32" 高精度 Cube 档
可让大 workload 真正用上 cube，而乘加与累加仍在 FP32 语义内完成——这与把
数据硬降 bf16 的 R5 是两种不同性质。

本模板刻意复刻已在真机 18/18 通过的生产 _chunk_state_fwd_kernel 结构：
* 动态 length 循环上界（range(0, length, BLOCK_SIZE_K)），非静态 chunk_size；
* valid_k 动态 mask，尾 chunk 不读越界 token；
* 零长度 chunk 走独立分支写零；
* GQA 分组索引与 64 位 chunk 偏移不变。

唯一的实验变量是 DOT_PRECISION（"ieee" 或 "hf32"）；x/B 升 FP32 后相乘，
scale 与 exp 全程 FP32，states 输出 FP32。不包含任何 bf16/fp16 降精度路径。
hf32 能否通过 L1 精度、是否真正提速，只能由 910B 真机回答。
"""

from types import SimpleNamespace
from typing import Optional

import torch

# 显式编译期配置，由 build_r6_candidates.py 改写，运行期不自适应。
RUN_R6_DOT_PRECISION = "hf32"
RUN_R6_BLOCK_SIZES = (64, 128, 64)
RUN_R6_X_TRANS = False

DOT_PRECISIONS = ("ieee", "hf32")

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _r6_chunk_state_kernel(
        x_ptr,
        b_ptr,
        states_ptr,
        dt_ptr,
        dA_cumsum_ptr,
        cu_chunk_seqlens_ptr,
        hdim: tl.constexpr,
        dstate: tl.constexpr,
        chunk_size: tl.constexpr,
        nheads_ngroups_ratio: tl.constexpr,
        stride_x_seqlen: tl.int64,
        stride_x_head: tl.int64,
        stride_x_hdim: tl.constexpr,
        stride_b_seqlen: tl.int64,
        stride_b_head: tl.int64,
        stride_b_dstate: tl.constexpr,
        stride_states_chunk: tl.int64,
        stride_states_head: tl.int64,
        stride_states_hdim: tl.int64,
        stride_states_dstate: tl.constexpr,
        stride_dt_head: tl.int64,
        stride_dt_chunk: tl.int64,
        stride_dt_csize: tl.constexpr,
        stride_dA_cs_head: tl.int64,
        stride_dA_cs_chunk: tl.int64,
        stride_dA_cs_csize: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        HF32: tl.constexpr,
        X_TRANS: tl.constexpr,
    ):
        pid_c = tl.program_id(1).to(tl.int64)
        pid_h = tl.program_id(2)
        num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
        pid_m = tl.program_id(0) // num_pid_n
        pid_n = tl.program_id(0) % num_pid_n
        start = tl.load(cu_chunk_seqlens_ptr + pid_c).to(tl.int64)
        end = tl.load(cu_chunk_seqlens_ptr + pid_c + 1).to(tl.int64)
        length = end - start
        b_ptr += (
            start * stride_b_seqlen + (pid_h // nheads_ngroups_ratio) * stride_b_head
        )
        x_ptr += start * stride_x_seqlen + pid_h * stride_x_head
        dt_ptr += pid_c * stride_dt_chunk + pid_h * stride_dt_head
        dA_cumsum_ptr += pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head

        m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        k = tl.arange(0, BLOCK_SIZE_K)
        states_ptr += pid_c * stride_states_chunk + pid_h * stride_states_head
        output_ptrs = (
            states_ptr
            + m[:, None] * stride_states_hdim
            + n[None, :] * stride_states_dstate
        )
        out_mask = (m[:, None] < hdim) & (n[None, :] < dstate)
        if length == 0:
            # 零次循环可能写回残留累加值；此路径独立物化并写出零。
            zeros = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
            tl.store(output_ptrs, zeros.to(states_ptr.dtype.element_ty), mask=out_mask)
        else:
            x_ptrs = x_ptr + m[:, None] * stride_x_hdim + k[None, :] * stride_x_seqlen
            b_ptrs = b_ptr + k[:, None] * stride_b_seqlen + n[None, :] * stride_b_dstate
            dt_ptrs = dt_ptr + k * stride_dt_csize
            da_ptrs = dA_cumsum_ptr + k * stride_dA_cs_csize
            last = tl.load(dA_cumsum_ptr + (chunk_size - 1) * stride_dA_cs_csize).to(
                tl.float32
            )
            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
            for offset in range(0, length, BLOCK_SIZE_K):
                valid_k = k < length - offset
                if X_TRANS:
                    # x 以 [k, m] 载入：最后一维 m 步长为 1，可向量化/合并访存。
                    # 原路径的 [m, k] tile 最后一维是 k（步长 nheads*headdim），
                    # 无法向量化，是本 kernel 唯一非合并的访存。
                    xt = tl.load(
                        x_ptr
                        + (offset + k)[:, None] * stride_x_seqlen
                        + m[None, :] * stride_x_hdim,
                        mask=valid_k[:, None] & (m[None, :] < hdim),
                        other=0.0,
                    ).to(tl.float32)
                    x = tl.trans(xt)
                else:
                    x = tl.load(
                        x_ptrs, mask=(m[:, None] < hdim) & valid_k[None, :], other=0.0
                    ).to(tl.float32)
                b = tl.load(
                    b_ptrs, mask=(n[None, :] < dstate) & valid_k[:, None], other=0.0
                ).to(tl.float32)
                da = tl.load(da_ptrs, mask=valid_k, other=0.0).to(tl.float32)
                dt = tl.load(dt_ptrs, mask=valid_k, other=0.0).to(tl.float32)
                delta = tl.where(valid_k, tl.minimum(last - da, 0.0), 0.0)
                scale = tl.exp(delta) * dt
                weighted_b = b * scale[:, None]
                # 输入输出全程 FP32；仅 Cube 乘加精度档在 ieee / hf32 间切换。
                if HF32:
                    acc = tl.dot(x, weighted_b, acc, input_precision="hf32")
                else:
                    acc = tl.dot(x, weighted_b, acc, input_precision="ieee")
                x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
                b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
                dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
                da_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize
            tl.store(output_ptrs, acc.to(states_ptr.dtype.element_ty), mask=out_mask)

else:
    _r6_chunk_state_kernel = None


def _r6_spec(x, b, dt, dA_cumsum, chunk_size, cu):
    """正式路径只做 host 元数据校验，不读回输入数值、不执行 Torch 算术。"""
    tensors = (x, b, dt, dA_cumsum, cu)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("competition inputs must be tensors")
    if x.ndim != 3 or b.ndim != 3 or cu.ndim != 1 or cu.numel() < 1:
        raise ValueError("competition requires packed x/B and 1D chunk boundaries")
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    seqlen, nheads, hdim = x.shape
    ngroups, dstate = b.shape[-2:]
    nchunks = cu.numel() - 1
    if b.shape[0] != seqlen or min(nheads, hdim, ngroups, dstate) <= 0:
        raise ValueError("invalid competition feature dimensions")
    if nheads % ngroups or seqlen > nchunks * chunk_size:
        raise ValueError("invalid head/group ratio or sequence/chunk dimensions")
    expected_shape = (nheads, nchunks, chunk_size)
    if tuple(dt.shape) != expected_shape or tuple(dA_cumsum.shape) != expected_shape:
        raise ValueError("dt/dA_cumsum must have shape {}".format(expected_shape))
    floating = (torch.float16, torch.bfloat16, torch.float32)
    if any(tensor.dtype not in floating for tensor in tensors[:-1]):
        raise TypeError("competition floating inputs must be FP16/BF16/FP32")
    if cu.dtype not in (torch.int32, torch.int64):
        raise TypeError("chunk boundaries must be int32/int64")
    if any(tensor.device != x.device for tensor in tensors):
        raise ValueError("all competition inputs must share the same device")
    return SimpleNamespace(
        seqlen=seqlen,
        nheads=nheads,
        hdim=hdim,
        ngroups=ngroups,
        dstate=dstate,
        nchunks=nchunks,
        output_shape=(nchunks, nheads, hdim, dstate),
    )


def r6_chunk_state_fwd(
    b: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    cu_chunk_seqlens: torch.Tensor,
    chunk_size: int,
    *,
    dot_precision: str = RUN_R6_DOT_PRECISION,
    block_sizes=RUN_R6_BLOCK_SIZES,
    x_trans: bool = RUN_R6_X_TRANS,
    states: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FP32 chunk-state 前向；乘加走 cube，精度档由 dot_precision 决定。"""
    if dot_precision not in DOT_PRECISIONS:
        raise ValueError("dot_precision must be one of {}".format(DOT_PRECISIONS))
    if len(block_sizes) != 3 or any(
        not isinstance(size, int)
        or isinstance(size, bool)
        or size < 16
        or size & (size - 1)
        for size in block_sizes
    ):
        raise ValueError("block_sizes must be three powers of two, each at least 16")
    spec = _r6_spec(x, b, dt, dA_cumsum, chunk_size, cu_chunk_seqlens)
    if x.device.type not in ("npu", "cuda"):
        raise RuntimeError("r6_chunk_state_fwd requires an NPU/CUDA device")
    if _r6_chunk_state_kernel is None:
        raise RuntimeError("Triton is not installed; Ascend requires Triton-Ascend")
    if states is None:
        states = torch.empty(spec.output_shape, device=x.device, dtype=torch.float32)
    elif states.dtype != torch.float32 or tuple(states.shape) != spec.output_shape:
        raise ValueError("states must be contiguous float32 with the output shape")
    if spec.nchunks == 0:
        return states
    block_m, block_n, block_k = block_sizes
    grid = (
        ((spec.hdim + block_m - 1) // block_m)
        * ((spec.dstate + block_n - 1) // block_n),
        spec.nchunks,
        spec.nheads,
    )
    cu = cu_chunk_seqlens.contiguous()
    _r6_chunk_state_kernel[grid](
        x_ptr=x,
        b_ptr=b,
        states_ptr=states,
        dt_ptr=dt,
        dA_cumsum_ptr=dA_cumsum,
        cu_chunk_seqlens_ptr=cu,
        hdim=spec.hdim,
        dstate=spec.dstate,
        chunk_size=chunk_size,
        nheads_ngroups_ratio=spec.nheads // spec.ngroups,
        stride_x_seqlen=x.stride(0),
        stride_x_head=x.stride(1),
        stride_x_hdim=x.stride(2),
        stride_b_seqlen=b.stride(0),
        stride_b_head=b.stride(1),
        stride_b_dstate=b.stride(2),
        stride_states_chunk=states.stride(0),
        stride_states_head=states.stride(1),
        stride_states_hdim=states.stride(2),
        stride_states_dstate=states.stride(3),
        stride_dt_head=dt.stride(0),
        stride_dt_chunk=dt.stride(1),
        stride_dt_csize=dt.stride(2),
        stride_dA_cs_head=dA_cumsum.stride(0),
        stride_dA_cs_chunk=dA_cumsum.stride(1),
        stride_dA_cs_csize=dA_cumsum.stride(2),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        HF32=(dot_precision == "hf32"),
        X_TRANS=x_trans,
    )
    return states


@torch.no_grad()
def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):
    """正式评测入口；参数顺序以 definition.json 为准，返回单个 FP32 Tensor。"""
    if not isinstance(x, torch.Tensor) or x.ndim != 3:
        raise ValueError("competition run requires packed x[seqlen,nheads,headdim]")
    if not isinstance(cu_chunk_seqlens, torch.Tensor):
        cu_chunk_seqlens = torch.as_tensor(
            cu_chunk_seqlens, dtype=torch.int32, device=x.device
        )
    return r6_chunk_state_fwd(
        B,
        x,
        dt,
        dA_cumsum,
        cu_chunk_seqlens,
        chunk_size,
        dot_precision=RUN_R6_DOT_PRECISION,
        block_sizes=RUN_R6_BLOCK_SIZES,
    )
