"""R7 实验：小 chunk 使用 FP32 外积归约，大 chunk 保留高分静态 dot。

尚未通过真机筛选，不是生产提交版本；不使用降精度乘法或容差调整。
"""

from types import SimpleNamespace
from typing import Optional, Tuple

import torch

# 显式实验配置；默认保留已验证的 FP32 回退路径。
RUN_DOT_PRECISION = "fp32"
RUN_BLOCK_SIZES = (64, 128, 32)
RUN_VECTOR_BLOCK_M = 4
RUN_VECTOR_BLOCK_N = 64
RUN_VECTOR_MAX_CHUNK = 32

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
    def _chunk_state_fwd_kernel(
        x_ptr,
        b_ptr,
        states_ptr,
        dt_ptr,
        dA_cumsum_ptr,
        cu_chunk_seqlens_ptr,
        hdim: tl.constexpr,
        dstate: tl.constexpr,
        chunk_size: tl.constexpr,
        seqlen: tl.constexpr,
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
        COMPETITION_MODE: tl.constexpr = False,
        DOT_MODE: tl.constexpr = 0,
    ):
        # 保留历史低层参数，供 .pt 中的 input_data/grid 直接调用。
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
            # 实测零次循环可能写回残留累加值；此路径独立物化并写出零。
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
            for offset in range(0, chunk_size, BLOCK_SIZE_K):
                valid_k = k < length - offset
                x = tl.load(
                    x_ptrs, mask=(m[:, None] < hdim) & valid_k[None, :], other=0.0
                )
                b = tl.load(
                    b_ptrs, mask=(n[None, :] < dstate) & valid_k[:, None], other=0.0
                ).to(tl.float32)
                da = tl.load(da_ptrs, mask=valid_k, other=0.0).to(tl.float32)
                dt = tl.load(dt_ptrs, mask=valid_k, other=0.0).to(tl.float32)
                delta = tl.where(valid_k, last - da, 0.0)
                if COMPETITION_MODE:
                    delta = tl.minimum(delta, 0.0)
                scale = tl.exp(delta) * dt
                weighted_b = b * scale[:, None]
                if COMPETITION_MODE:
                    if DOT_MODE == 1:
                        dot_x = x.to(tl.bfloat16)
                        weighted_b = weighted_b.to(tl.bfloat16)
                    elif DOT_MODE == 2:
                        dot_x = x.to(tl.float16)
                        weighted_b = weighted_b.to(tl.float16)
                    else:
                        dot_x = x.to(tl.float32)
                else:
                    dot_x = x
                    weighted_b = weighted_b.to(x.dtype)
                acc += tl.dot(dot_x, weighted_b, input_precision="ieee")
                x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
                b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
                dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
                da_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize
            # 每个动态分支各自完成 store，不将 acc 作为 if 的 region 结果合并。
            tl.store(output_ptrs, acc.to(states_ptr.dtype.element_ty), mask=out_mask)

    @triton.jit
    def _chunk_state_vector_kernel(
        x_ptr, b_ptr, states_ptr, dt_ptr, dA_cumsum_ptr, cu_chunk_seqlens_ptr,
        hdim: tl.constexpr, dstate: tl.constexpr, chunk_size: tl.constexpr,
        seqlen: tl.constexpr, nheads_ngroups_ratio: tl.constexpr,
        stride_x_seqlen: tl.constexpr, stride_x_head: tl.constexpr,
        stride_x_hdim: tl.constexpr, stride_b_seqlen: tl.constexpr,
        stride_b_head: tl.constexpr, stride_b_dstate: tl.constexpr,
        stride_states_chunk: tl.constexpr, stride_states_head: tl.constexpr,
        stride_states_hdim: tl.constexpr, stride_states_dstate: tl.constexpr,
        stride_dt_head: tl.constexpr, stride_dt_chunk: tl.constexpr,
        stride_dt_csize: tl.constexpr, stride_dA_cs_head: tl.constexpr,
        stride_dA_cs_chunk: tl.constexpr, stride_dA_cs_csize: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr, COMPETITION_MODE: tl.constexpr = True,
        DOT_MODE: tl.constexpr = 0,
    ):
        # [K,M,N] 的外积全部在 vector FP32 计算，再沿 K 归约。
        # 只供短 chunk：避免把 IEEE dot 降成逐输出元素的标量模拟。
        pid_c = tl.program_id(1).to(tl.int64)
        pid_h = tl.program_id(2)
        tiles_n = tl.cdiv(dstate, BLOCK_SIZE_N)
        m = (tl.program_id(0) // tiles_n) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        n = (tl.program_id(0) % tiles_n) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        k = tl.arange(0, BLOCK_SIZE_K)
        start = tl.load(cu_chunk_seqlens_ptr + pid_c).to(tl.int64)
        end = tl.load(cu_chunk_seqlens_ptr + pid_c + 1).to(tl.int64)
        length = end - start
        output = (states_ptr + pid_c * stride_states_chunk + pid_h * stride_states_head
                  + m[:, None] * stride_states_hdim + n[None, :] * stride_states_dstate)
        out_mask = (m[:, None] < hdim) & (n[None, :] < dstate)
        if length == 0:
            zeros = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
            tl.store(output, zeros, mask=out_mask)
        else:
            valid = (k < length) & (k < chunk_size)
            x = tl.load(
                x_ptr + (start + k)[:, None] * stride_x_seqlen
                + pid_h * stride_x_head + m[None, :] * stride_x_hdim,
                mask=valid[:, None] & (m[None, :] < hdim), other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_ptr + (start + k)[:, None] * stride_b_seqlen
                + (pid_h // nheads_ngroups_ratio) * stride_b_head
                + n[None, :] * stride_b_dstate,
                mask=valid[:, None] & (n[None, :] < dstate), other=0.0,
            ).to(tl.float32)
            dt_base = dt_ptr + pid_h * stride_dt_head + pid_c * stride_dt_chunk
            da_base = dA_cumsum_ptr + pid_h * stride_dA_cs_head + pid_c * stride_dA_cs_chunk
            last = tl.load(da_base + (chunk_size - 1) * stride_dA_cs_csize).to(tl.float32)
            da = tl.load(da_base + k * stride_dA_cs_csize, mask=valid, other=0.0).to(tl.float32)
            dt = tl.load(dt_base + k * stride_dt_csize, mask=valid, other=0.0).to(tl.float32)
            delta = tl.where(valid, tl.minimum(last - da, 0.0), 0.0)
            scale = tl.exp(delta) * dt
            weighted_b = b * scale[:, None]
            products = x[:, :, None] * weighted_b[:, None, :]
            result = tl.sum(products, axis=0)
            tl.store(output, result, mask=out_mask)

else:
    _chunk_state_fwd_kernel = None
    _chunk_state_vector_kernel = None


def is_competition_mode(semantics: str) -> bool:
    if semantics not in ("legacy", "competition"):
        raise ValueError("semantics must be 'legacy' or 'competition'")
    return semantics == "competition"


def _competition_spec(x, b, dt, dA_cumsum, chunk_size, cu, states):
    """正式路径只做 host 元数据校验，不读回输入数值、不执行 Torch 算术。

    cu 数值有效性由题目输入契约保证。CPU reference 仅留在本地测试中。
    """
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
    output_shape = (nchunks, nheads, hdim, dstate)
    if states is not None:
        if not isinstance(states, torch.Tensor) or tuple(states.shape) != output_shape:
            raise ValueError("states must have shape {}".format(output_shape))
        if states.device != x.device or states.dtype != torch.float32:
            raise TypeError("competition states must be float32 on the input device")
        if not states.is_contiguous():
            raise ValueError("competition preallocated states must be contiguous")
        if states.numel():
            pointer = states.untyped_storage().data_ptr()
            if any(
                tensor.numel() and tensor.untyped_storage().data_ptr() == pointer
                for tensor in tensors
            ):
                raise ValueError("states must not share input storage")
    return SimpleNamespace(
        batched=False,
        batch_size=1,
        seqlen=seqlen,
        nheads=nheads,
        hdim=hdim,
        ngroups=ngroups,
        dstate=dstate,
        nchunks=nchunks,
        output_shape=output_shape,
    )


def _require_backend(device: torch.device) -> None:
    if device.type not in ("npu", "cuda"):
        raise RuntimeError(
            "chunk_state_fwd requires an NPU/CUDA device; use reference.py for CPU checks"
        )
    if _chunk_state_fwd_kernel is None:
        raise RuntimeError(
            "Triton is not installed; Ascend requires the matching Triton-Ascend environment"
        )


@torch.no_grad()
def chunk_state_fwd(
    x: torch.Tensor,
    b: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    chunk_size: int,
    cu_chunk_seqlens: torch.Tensor,
    states: Optional[torch.Tensor] = None,
    *,
    block_sizes: Tuple[int, int, int] = (64, 64, 32),
    validate: bool = True,
    semantics: str = "legacy",
    dot_precision: str = "fp32",
) -> torch.Tensor:
    """局部分块状态；不包含跨 chunk 递推，也不会回退到 CPU。

    legacy 保留历史协议；competition 启用正式题目的衰减截断和 FP32 输出。
    legacy 中 validate 控制边界值检查；competition 按题目约定使用有效边界，
    只检查元数据，不在 host 读回数值。
    Batched 首版逐批发射；混合 dot 精度是显式数值近似，必须逐配置验证。
    """
    competition = is_competition_mode(semantics)
    if dot_precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("dot_precision must be fp32, bf16 or fp16")
    if not competition and dot_precision != "fp32":
        raise ValueError("mixed dot precision is only available in competition mode")
    dot_mode = ("fp32", "bf16", "fp16").index(dot_precision)
    if competition:
        spec = _competition_spec(
            x, b, dt, dA_cumsum, chunk_size, cu_chunk_seqlens, states
        )
    else:
        # 历史开发接口才使用本地严格值校验；正式 run 不导入参考计算模块。
        from reference import validate_inputs

        spec = validate_inputs(
            x,
            b,
            dt,
            dA_cumsum,
            chunk_size,
            cu_chunk_seqlens,
            states,
            check_values=validate,
        )
    if competition and states is not None and states.dtype != torch.float32:
        raise TypeError("competition states must be float32")
    if len(block_sizes) != 3 or any(
        not isinstance(size, int)
        or isinstance(size, bool)
        or size < 16
        or size & (size - 1)
        for size in block_sizes
    ):
        raise ValueError(
            "block_sizes must contain three powers of two, each at least 16"
        )
    _require_backend(x.device)
    if states is None:
        states = torch.empty(
            spec.output_shape,
            device=x.device,
            dtype=torch.float32 if competition else x.dtype,
        )
    if spec.nchunks == 0:
        return states
    block_m, block_n, block_k = block_sizes
    launch_kernel = _chunk_state_fwd_kernel
    if competition and dot_mode == 0 and chunk_size <= RUN_VECTOR_MAX_CHUNK:
        # 正式布局要求 x/B 末维连续；额外跨步压力测试在该后端出现错误。
        # 非标准布局只复制特征输入，不改变 dt/dA 的 stride 或 FP32 运算。
        # 保留两个 Tensor 的 Python 引用到 launch 完成，标准布局不触发复制。
        if x.stride(-1) != 1:
            x = x.contiguous()
        if b.stride(-1) != 1:
            b = b.contiguous()
        block_m = RUN_VECTOR_BLOCK_M
        block_n = RUN_VECTOR_BLOCK_N
        block_k = 1 << (chunk_size - 1).bit_length()
        launch_kernel = _chunk_state_vector_kernel
    grid = (
        ((spec.hdim + block_m - 1) // block_m)
        * ((spec.dstate + block_n - 1) // block_n),
        spec.nchunks,
        spec.nheads,
    )
    for batch_index in range(spec.batch_size):
        x_batch = x[batch_index] if spec.batched else x
        b_batch = b[batch_index] if spec.batched else b
        dt_batch = dt[batch_index] if spec.batched else dt
        da_batch = dA_cumsum[batch_index] if spec.batched else dA_cumsum
        out_batch = states[batch_index] if spec.batched else states
        cu = (
            cu_chunk_seqlens[batch_index]
            if cu_chunk_seqlens.ndim == 2
            else cu_chunk_seqlens
        )
        launch_kernel[grid](
            x_ptr=x_batch,
            b_ptr=b_batch,
            states_ptr=out_batch,
            dt_ptr=dt_batch,
            dA_cumsum_ptr=da_batch,
            cu_chunk_seqlens_ptr=cu.contiguous(),
            hdim=spec.hdim,
            dstate=spec.dstate,
            chunk_size=chunk_size,
            seqlen=spec.seqlen,
            nheads_ngroups_ratio=spec.nheads // spec.ngroups,
            stride_x_seqlen=x_batch.stride(0),
            stride_x_head=x_batch.stride(1),
            stride_x_hdim=x_batch.stride(2),
            stride_b_seqlen=b_batch.stride(0),
            stride_b_head=b_batch.stride(1),
            stride_b_dstate=b_batch.stride(2),
            stride_states_chunk=out_batch.stride(0),
            stride_states_head=out_batch.stride(1),
            stride_states_hdim=out_batch.stride(2),
            stride_states_dstate=out_batch.stride(3),
            stride_dt_head=dt_batch.stride(0),
            stride_dt_chunk=dt_batch.stride(1),
            stride_dt_csize=dt_batch.stride(2),
            stride_dA_cs_head=da_batch.stride(0),
            stride_dA_cs_chunk=da_batch.stride(1),
            stride_dA_cs_csize=da_batch.stride(2),
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            COMPETITION_MODE=competition,
            DOT_MODE=dot_mode,
        )
    return states


@torch.no_grad()
def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):
    """正式评测入口 kernel.py::run；参数顺序以 definition.json 为准。

    输入为 packed 布局；返回单个 [C,H,M,N] FP32 Tensor，而非 tuple/dict。
    NPU/CUDA 后端不可用时明确报错，不通过 CPU reference 冒充执行成功。
    """
    if not isinstance(x, torch.Tensor) or x.ndim != 3:
        raise ValueError("competition run requires packed x[seqlen,nheads,headdim]")
    if not isinstance(cu_chunk_seqlens, torch.Tensor):
        cu_chunk_seqlens = torch.as_tensor(
            cu_chunk_seqlens, dtype=torch.int32, device=x.device
        )
    return chunk_state_fwd(
        x,
        B,
        dt,
        dA_cumsum,
        chunk_size,
        cu_chunk_seqlens,
        semantics="competition",
        dot_precision=RUN_DOT_PRECISION,
        block_sizes=RUN_BLOCK_SIZES,
    )