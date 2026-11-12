"""chunk_state_fwd 的输入契约与独立 PyTorch 参考；不依赖 Triton/NPU。"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True)
class ChunkSpec:
    batched: bool
    batch_size: int
    seqlen: int
    nheads: int
    hdim: int
    ngroups: int
    dstate: int
    nchunks: int

    @property
    def output_shape(self) -> Tuple[int, ...]:
        shape = (self.nchunks, self.nheads, self.hdim, self.dstate)
        return (self.batch_size,) + shape if self.batched else shape


def _check_output_storage(states: torch.Tensor, inputs: tuple) -> None:
    """保守拒绝重叠输出，以及与任一输入共享 storage 的输出。"""
    if states.numel() == 0:
        return
    span = 1
    axes = sorted(
        (stride, size)
        for size, stride in zip(states.shape, states.stride())
        if size > 1
    )
    for stride, size in axes:
        if stride < span:
            raise ValueError("states must have non-overlapping strides")
        span += (size - 1) * stride
    pointer = states.untyped_storage().data_ptr()
    for tensor in inputs:
        if tensor.numel() and tensor.untyped_storage().data_ptr() == pointer:
            raise ValueError("states must not share storage with any input")


def validate_inputs(
    x: torch.Tensor,
    b: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    chunk_size: int,
    cu_chunk_seqlens: torch.Tensor,
    states: Optional[torch.Tensor] = None,
    *,
    check_values: bool = True,
) -> ChunkSpec:
    """校验 packed 或 batched 布局。

    packed: X[T,H,M], B[T,G,N], dt/dA[H,C,K], cu[C+1]。
    batched: X[B,T,H,M], B[B,T,G,N], dt/dA[B,H,C,K]；
    cu 可为所有 batch 共用的 [C+1]，或各自的 [B,C+1]。
    cu 从 0 到 T，非递减，每段长度不超过 K；允许空 chunk。
    check_values=False 仅跳过 cu 数值校验，供已验证的性能测量使用。
    """
    tensors = {"x": x, "b": b, "dt": dt, "dA_cumsum": dA_cumsum}
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("{} must be a torch.Tensor".format(name))
        if tensor.layout != torch.strided or tensor.dtype not in FLOAT_DTYPES:
            raise TypeError("{} must be a strided FP16/BF16/FP32 tensor".format(name))
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(cu_chunk_seqlens, torch.Tensor):
        raise TypeError("cu_chunk_seqlens must be a torch.Tensor")
    if cu_chunk_seqlens.layout != torch.strided or cu_chunk_seqlens.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("cu_chunk_seqlens must be a strided int32/int64 tensor")
    if x.ndim not in (3, 4) or b.ndim != x.ndim:
        raise ValueError("x and b must both be packed 3D or batched 4D tensors")
    batched = x.ndim == 4
    batch_size = x.shape[0] if batched else 1
    seqlen, nheads, hdim = x.shape[-3:]
    ngroups, dstate = b.shape[-2:]
    if b.shape[:-2] != x.shape[:-2]:
        raise ValueError("x and b must have matching batch/token dimensions")
    if min(batch_size, nheads, hdim, ngroups, dstate) <= 0:
        raise ValueError("batch, heads, groups and feature dimensions must be positive")
    if nheads % ngroups:
        raise ValueError("nheads must be divisible by ngroups")
    allowed_cu_ranks = (1, 2) if batched else (1,)
    if cu_chunk_seqlens.ndim not in allowed_cu_ranks:
        raise ValueError("cu_chunk_seqlens has an invalid rank")
    if cu_chunk_seqlens.ndim == 2 and cu_chunk_seqlens.shape[0] != batch_size:
        raise ValueError("cu_chunk_seqlens batch size does not match x")
    if cu_chunk_seqlens.shape[-1] < 1:
        raise ValueError("cu_chunk_seqlens must contain at least the initial zero")
    nchunks = cu_chunk_seqlens.shape[-1] - 1
    expected_dt_shape = (nheads, nchunks, chunk_size)
    if batched:
        expected_dt_shape = (batch_size,) + expected_dt_shape
    if (
        tuple(dt.shape) != expected_dt_shape
        or tuple(dA_cumsum.shape) != expected_dt_shape
    ):
        raise ValueError(
            "dt and dA_cumsum must have shape {}".format(expected_dt_shape)
        )
    inputs = tuple(tensors.values()) + (cu_chunk_seqlens,)
    if any(tensor.device != x.device for tensor in inputs):
        raise ValueError("all inputs must be on the same device")
    if any(stride < 0 for tensor in inputs for stride in tensor.stride()):
        raise ValueError("negative strides are not supported")
    spec = ChunkSpec(
        batched, batch_size, seqlen, nheads, hdim, ngroups, dstate, nchunks
    )
    if states is not None:
        if not isinstance(states, torch.Tensor):
            raise TypeError("states must be a torch.Tensor")
        if states.layout != torch.strided or tuple(states.shape) != spec.output_shape:
            raise ValueError("states must have shape {}".format(spec.output_shape))
        if states.dtype not in (x.dtype, torch.float32):
            raise TypeError("states dtype must be x.dtype or float32")
        if states.device != x.device:
            raise ValueError("states must be on the same device as x")
        _check_output_storage(states, inputs)
    if check_values:
        boundaries = cu_chunk_seqlens.detach().cpu()
        rows = boundaries.tolist() if boundaries.ndim == 2 else [boundaries.tolist()]
        for row in rows:
            if row[0] != 0 or row[-1] != seqlen:
                raise ValueError("chunk boundaries must start at 0 and end at seqlen")
            if any(
                right < left or right - left > chunk_size
                for left, right in zip(row, row[1:])
            ):
                raise ValueError("chunk lengths must be between 0 and chunk_size")
    return spec


def is_competition_mode(semantics: str) -> bool:
    if semantics not in ("legacy", "competition"):
        raise ValueError("semantics must be 'legacy' or 'competition'")
    return semantics == "competition"


@torch.no_grad()
def chunk_state_fwd_reference(
    x: torch.Tensor,
    b: torch.Tensor,
    dt: torch.Tensor,
    dA_cumsum: torch.Tensor,
    chunk_size: int,
    cu_chunk_seqlens: torch.Tensor,
    states: Optional[torch.Tensor] = None,
    *,
    mathematical: bool = False,
    semantics: str = "legacy",
    dot_precision: str = "fp32",
) -> torch.Tensor:
    """独立张量参考，不执行 Triton。

    legacy：不截断指数差值，FP32 缩放 B 后转换为 X dtype。
    competition 默认 FP32：exp(min(last-dA,0))，无中间 BF16 舍入，输出 FP32。
    显式 dot_precision=bf16/fp16 仅模拟候选的 dot 输入舍入，不替代正式 oracle。
    mathematical=True 使用 FP64 计算，不能同时启用低精度近似。
    """
    competition = is_competition_mode(semantics)
    if dot_precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("dot_precision must be fp32, bf16 or fp16")
    if dot_precision != "fp32" and (not competition or mathematical):
        raise ValueError(
            "mixed dot precision requires competition without mathematical mode"
        )
    target_dtype = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[dot_precision]
    spec = validate_inputs(x, b, dt, dA_cumsum, chunk_size, cu_chunk_seqlens, states)
    if competition and states is not None and states.dtype != torch.float32:
        raise TypeError("competition states must be float32")
    if states is None:
        states = torch.empty(
            spec.output_shape,
            dtype=torch.float32 if competition else x.dtype,
            device=x.device,
        )
    boundaries = cu_chunk_seqlens.detach().cpu()
    head_to_group = torch.arange(spec.nheads, device=x.device) // (
        spec.nheads // spec.ngroups
    )
    compute_dtype = torch.float64 if mathematical else torch.float32
    for batch_index in range(spec.batch_size):
        x_batch = x[batch_index] if spec.batched else x
        b_batch = b[batch_index] if spec.batched else b
        dt_batch = dt[batch_index] if spec.batched else dt
        da_batch = dA_cumsum[batch_index] if spec.batched else dA_cumsum
        out_batch = states[batch_index] if spec.batched else states
        row = boundaries[batch_index] if boundaries.ndim == 2 else boundaries
        for chunk_index, (start, end) in enumerate(
            zip(row[:-1].tolist(), row[1:].tolist())
        ):
            length = end - start
            if length == 0:
                out_batch[chunk_index].zero_()
                continue
            last = da_batch[:, chunk_index, chunk_size - 1].to(compute_dtype)
            cumulative = da_batch[:, chunk_index, :length].to(compute_dtype)
            delta = last[:, None] - cumulative
            if competition:
                delta = torch.clamp_max(delta, 0.0)
            scale = torch.exp(delta) * dt_batch[:, chunk_index, :length].to(
                compute_dtype
            )
            grouped_b = b_batch[start:end].index_select(1, head_to_group)
            grouped_b = grouped_b.permute(1, 0, 2).to(compute_dtype)
            weighted_b = grouped_b * scale[:, :, None]
            if not mathematical and not competition:
                weighted_b = weighted_b.to(x.dtype).float()
            features = x_batch[start:end].permute(1, 2, 0).to(compute_dtype)
            if competition and dot_precision != "fp32":
                features = features.to(target_dtype).float()
                weighted_b = weighted_b.to(target_dtype).float()
            out_batch[chunk_index].copy_(torch.matmul(features, weighted_b))
    return states
