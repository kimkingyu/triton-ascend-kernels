"""R5 候选模板：单 kernel 融合 chunk-state，乘积走 cube、累加与 exp 保持 FP32。

本文件是实验模板，不是已验证的生产实现；生产 kernel.py 保持不动。
R4 真机 profiler 显示 FP32 ``tl.dot`` 几乎全部落在标量路径（aiv_scalar_ratio≈0.997），
因此这里把 B*scale 做 bf16 误差补偿拆分后交给 cube，FP32 累加器不变：

* ``fp32_dot``    —— R4 对照，直接 FP32 dot。
* ``bf16_single`` —— 单次 bf16 乘积，精度最低，仅作上界对照。
* ``bf16_split2`` —— w = hi + lo（两次 bf16 乘积），相对误差约 2^-16。
* ``bf16_split3`` —— w = hi + mid + lo（三次），相对误差约 2^-24，与 FP32 乘积等价量级。

x/B 本身就是 bf16，x 侧不存在额外舍入；被拆分的只有 FP32 的 scale 加权结果。
"""

from types import SimpleNamespace
from typing import Optional

import torch

# 显式编译期配置，由 build_r5_candidates.py 改写，运行期不自适应。
RUN_R5_SCALE_MODE = "bf16_split2"
RUN_R5_X_LOAD = "strided"
RUN_R5_BLOCK_SIZES = (64, 128, 64)

SCALE_MODES = ("fp32_dot", "bf16_single", "bf16_split2", "bf16_split3")
X_LOADS = ("strided", "trans")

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
    def _r5_chunk_state_kernel(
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
        stride_x_seqlen: tl.constexpr,
        stride_x_head: tl.constexpr,
        stride_x_hdim: tl.constexpr,
        stride_b_seqlen: tl.constexpr,
        stride_b_head: tl.constexpr,
        stride_b_dstate: tl.constexpr,
        stride_states_chunk: tl.constexpr,
        stride_states_head: tl.constexpr,
        stride_states_hdim: tl.constexpr,
        stride_states_dstate: tl.constexpr,
        stride_dt_head: tl.constexpr,
        stride_dt_chunk: tl.constexpr,
        stride_dt_csize: tl.constexpr,
        stride_dA_cs_head: tl.constexpr,
        stride_dA_cs_chunk: tl.constexpr,
        stride_dA_cs_csize: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        SCALE_MODE: tl.constexpr,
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
            zeros = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
            tl.store(output_ptrs, zeros.to(states_ptr.dtype.element_ty), mask=out_mask)
        else:
            m_mask = m < hdim
            n_mask = n < dstate
            last = tl.load(dA_cumsum_ptr + (chunk_size - 1) * stride_dA_cs_csize).to(
                tl.float32
            )
            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
            # 静态上界 + 动态 mask：尾 chunk 不读越界 token，循环次数编译期已知。
            for offset in range(0, chunk_size, BLOCK_SIZE_K):
                kk = offset + k
                valid_k = kk < length
                if X_TRANS:
                    xt = tl.load(
                        x_ptr
                        + kk[:, None] * stride_x_seqlen
                        + m[None, :] * stride_x_hdim,
                        mask=valid_k[:, None] & m_mask[None, :],
                        other=0.0,
                    )
                    x = tl.trans(xt)
                else:
                    x = tl.load(
                        x_ptr
                        + m[:, None] * stride_x_hdim
                        + kk[None, :] * stride_x_seqlen,
                        mask=m_mask[:, None] & valid_k[None, :],
                        other=0.0,
                    )
                b = tl.load(
                    b_ptr
                    + kk[:, None] * stride_b_seqlen
                    + n[None, :] * stride_b_dstate,
                    mask=valid_k[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                da = tl.load(
                    dA_cumsum_ptr + kk * stride_dA_cs_csize, mask=valid_k, other=0.0
                ).to(tl.float32)
                dt = tl.load(dt_ptr + kk * stride_dt_csize, mask=valid_k, other=0.0).to(
                    tl.float32
                )
                delta = tl.where(valid_k, tl.minimum(last - da, 0.0), 0.0)
                scale = tl.where(valid_k, tl.exp(delta) * dt, 0.0)
                w = b * scale[:, None]
                if SCALE_MODE == 0:
                    acc += tl.dot(
                        x.to(tl.float32), w.to(tl.float32), input_precision="ieee"
                    )
                else:
                    xb = x.to(tl.bfloat16)
                    hi = w.to(tl.bfloat16)
                    acc += tl.dot(xb, hi)
                    if SCALE_MODE >= 2:
                        r1 = w - hi.to(tl.float32)
                        mid = r1.to(tl.bfloat16)
                        acc += tl.dot(xb, mid)
                        if SCALE_MODE >= 3:
                            lo = (r1 - mid.to(tl.float32)).to(tl.bfloat16)
                            acc += tl.dot(xb, lo)
            tl.store(output_ptrs, acc, mask=out_mask)

else:
    _r5_chunk_state_kernel = None


def _r5_spec(x, b, dt, dA_cumsum, chunk_size, cu):
    """只做元数据校验，不回读数值、不在 host 侧做算术。"""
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
    if x.stride(2) != 1 or b.stride(2) != 1:
        raise ValueError("x headdim and B dstate must be contiguous")
    return SimpleNamespace(
        seqlen=seqlen,
        nheads=nheads,
        hdim=hdim,
        ngroups=ngroups,
        dstate=dstate,
        nchunks=nchunks,
        output_shape=(nchunks, nheads, hdim, dstate),
    )


@torch.no_grad()
def r5_chunk_state_fwd(
    b: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    cu_chunk_seqlens: torch.Tensor,
    chunk_size: int,
    states: Optional[torch.Tensor] = None,
    *,
    scale_mode: str = RUN_R5_SCALE_MODE,
    x_load: str = RUN_R5_X_LOAD,
    block_sizes=RUN_R5_BLOCK_SIZES,
) -> torch.Tensor:
    if scale_mode not in SCALE_MODES:
        raise ValueError("scale_mode must be one of {}".format(SCALE_MODES))
    if x_load not in X_LOADS:
        raise ValueError("x_load must be one of {}".format(X_LOADS))
    if len(block_sizes) != 3 or any(
        not isinstance(size, int)
        or isinstance(size, bool)
        or size < 16
        or size & (size - 1)
        for size in block_sizes
    ):
        raise ValueError("block_sizes must be three powers of two, each at least 16")
    spec = _r5_spec(x, b, dt, dA_cumsum, chunk_size, cu_chunk_seqlens)
    if x.device.type not in ("npu", "cuda"):
        raise RuntimeError("r5 kernel requires an NPU/CUDA device")
    if _r5_chunk_state_kernel is None:
        raise RuntimeError("Triton is not installed in this environment")
    if states is None:
        states = torch.empty(spec.output_shape, device=x.device, dtype=torch.float32)
    elif states.dtype != torch.float32 or tuple(states.shape) != spec.output_shape:
        raise TypeError(
            "states must be float32 with shape {}".format(spec.output_shape)
        )
    if spec.nchunks == 0:
        return states
    block_m, block_n, block_k = block_sizes
    # chunk_size 小于一个 K 块时收缩块长，避免编译期循环体完全被 mask 掉。
    block_k = min(block_k, max(16, 1 << (chunk_size - 1).bit_length()))
    grid = (
        ((spec.hdim + block_m - 1) // block_m)
        * ((spec.dstate + block_n - 1) // block_n),
        spec.nchunks,
        spec.nheads,
    )
    _r5_chunk_state_kernel[grid](
        x_ptr=x,
        b_ptr=b,
        states_ptr=states,
        dt_ptr=dt,
        dA_cumsum_ptr=dA_cumsum,
        cu_chunk_seqlens_ptr=cu_chunk_seqlens.contiguous(),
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
        SCALE_MODE=SCALE_MODES.index(scale_mode),
        X_TRANS=x_load == "trans",
    )
    return states


@torch.no_grad()
def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):
    """正式评测入口；参数顺序与 definition.json 一致，返回单个 FP32 Tensor。"""
    if not isinstance(x, torch.Tensor) or x.ndim != 3:
        raise ValueError("competition run requires packed x[seqlen,nheads,headdim]")
    if not isinstance(cu_chunk_seqlens, torch.Tensor):
        cu_chunk_seqlens = torch.as_tensor(
            cu_chunk_seqlens, dtype=torch.int32, device=x.device
        )
    return r5_chunk_state_fwd(
        B,
        x,
        dt,
        dA_cumsum,
        cu_chunk_seqlens,
        chunk_size,
        scale_mode=RUN_R5_SCALE_MODE,
        x_load=RUN_R5_X_LOAD,
        block_sizes=RUN_R5_BLOCK_SIZES,
    )
