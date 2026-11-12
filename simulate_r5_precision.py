"""CPU 数值模拟：检验 R5 的 bf16 误差补偿拆分是否满足题目容差。

这里只模拟乘积舍入与 FP32 累加，不代表 NPU 真机结果，也不测性能。
"""

import argparse
import json

import torch

SCALE_MODES = ("fp32_dot", "bf16_single", "bf16_split2", "bf16_split3")
CASES = (
    ("main-256", 256, 128, 64, 8, 128, 256),
    ("main-2048", 2048, 128, 64, 8, 128, 256),
    ("tp-shard", 2048, 16, 64, 1, 128, 256),
    ("big-headdim", 1024, 32, 128, 8, 128, 256),
    ("small-chunk", 128, 16, 32, 4, 64, 32),
    ("odd-pn", 500, 16, 100, 4, 96, 256),
)


def make_inputs(seqlen, nheads, headdim, ngroups, dstate, chunk_size, seed):
    generator = torch.Generator().manual_seed(seed)
    lengths = []
    remaining = seqlen
    while remaining > 0:
        lengths.append(min(chunk_size, remaining))
        remaining -= lengths[-1]
    nchunks = len(lengths)
    cu = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).to(torch.int32)
    x = torch.randn(
        seqlen, nheads, headdim, generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    b = torch.randn(
        seqlen, ngroups, dstate, generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    a = torch.randn(nheads, generator=generator) * 0.02
    dt = (
        torch.rand(nheads, nchunks, chunk_size, generator=generator) * 0.05 + 0.01
    ).float()
    dA_cumsum = (dt * a.view(nheads, 1, 1)).cumsum(dim=-1)
    return x, b, dt, dA_cumsum, cu, nchunks


def golden(x, b, dt, dA_cumsum, cu, chunk_size):
    nchunks = cu.numel() - 1
    nheads, headdim = x.shape[1], x.shape[2]
    ngroups, dstate = b.shape[1], b.shape[2]
    ratio = nheads // ngroups
    states = torch.zeros(nchunks, nheads, headdim, dstate, dtype=torch.float32)
    for c in range(nchunks):
        s, e = int(cu[c]), int(cu[c + 1])
        last = dA_cumsum[:, c, chunk_size - 1].float()
        for h in range(nheads):
            dA = dA_cumsum[h, c, : e - s].float()
            scale = torch.exp(torch.minimum(last[h] - dA, torch.zeros_like(dA)))
            scale = scale * dt[h, c, : e - s].float()
            states[c, h] = torch.einsum(
                "kd,k,kn->dn", x[s:e, h].float(), scale, b[s:e, h // ratio].float()
            )
    return states


def emulate(x, b, dt, dA_cumsum, cu, chunk_size, scale_mode, block_k):
    """按 K 块模拟 kernel：scale/exp/累加 FP32，乘积按所选模式舍入。"""
    nchunks = cu.numel() - 1
    nheads, headdim = x.shape[1], x.shape[2]
    ngroups, dstate = b.shape[1], b.shape[2]
    ratio = nheads // ngroups
    states = torch.zeros(nchunks, nheads, headdim, dstate, dtype=torch.float32)
    for c in range(nchunks):
        s, e = int(cu[c]), int(cu[c + 1])
        length = e - s
        last = dA_cumsum[:, c, chunk_size - 1].float()
        for h in range(nheads):
            acc = torch.zeros(headdim, dstate, dtype=torch.float32)
            for offset in range(0, length, block_k):
                stop = min(offset + block_k, length)
                dA = dA_cumsum[h, c, offset:stop].float()
                scale = torch.exp(torch.minimum(last[h] - dA, torch.zeros_like(dA)))
                scale = scale * dt[h, c, offset:stop].float()
                xk = x[s + offset : s + stop, h]
                w = b[s + offset : s + stop, h // ratio].float() * scale[:, None]
                if scale_mode == "fp32_dot":
                    acc += xk.float().T @ w
                    continue
                xf = xk.float()
                hi = w.to(torch.bfloat16)
                acc += xf.T @ hi.float()
                if scale_mode in ("bf16_split2", "bf16_split3"):
                    r1 = w - hi.float()
                    mid = r1.to(torch.bfloat16)
                    acc += xf.T @ mid.float()
                    if scale_mode == "bf16_split3":
                        lo = (r1 - mid.float()).to(torch.bfloat16)
                        acc += xf.T @ lo.float()
            states[c, h] = acc
    return states


def evaluate(block_k=64, atol=0.05, rtol=0.05, seed=20261112):
    report = {"atol": atol, "rtol": rtol, "block_k": block_k, "cases": []}
    for name, seqlen, nheads, headdim, ngroups, dstate, chunk_size in CASES:
        x, b, dt, dA, cu, _ = make_inputs(
            seqlen, nheads, headdim, ngroups, dstate, chunk_size, seed
        )
        ref = golden(x, b, dt, dA, cu, chunk_size)
        denominator = ref.abs().max().clamp_min(1e-12)
        entry = {"case": name, "max_abs_reference": float(denominator), "modes": {}}
        for mode in SCALE_MODES:
            got = emulate(x, b, dt, dA, cu, chunk_size, mode, block_k)
            diff = (got - ref).abs()
            tolerance = atol + rtol * ref.abs()
            entry["modes"][mode] = {
                "max_abs_err": float(diff.max()),
                "normalized_max_abs_err": float((diff / denominator).max()),
                "max_elementwise_rel_err_eps1e12": float(
                    (diff / ref.abs().clamp_min(1e-12)).max()
                ),
                "within_official_tolerance": bool((diff <= tolerance).all()),
                "finite": bool(torch.isfinite(got).all()),
            }
        report["cases"].append(entry)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-k", type=int, default=64)
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    report = evaluate(block_k=args.block_k)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "x", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
