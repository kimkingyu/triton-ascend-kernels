# QuantMatmulReluQuant

面向昇腾 NPU 的 Ascend C 融合量化算子。输入是两个 INT8 矩阵和两组反量化 scale，输出是 INT8 矩阵与逐行 FP32 scale。

Cube 完成 INT8 矩阵乘并累加到 INT32，结果通过 VECIN 送入片上统一缓冲区（UB）。同核 Vector 依次完成反量化、ReLU 和逐行动态量化。分块保留矩阵乘结果的整行，供行最大值归约使用。

| 文件 | 用途 |
| --- | --- |
| [kernel.asc](kernel.asc) | 算子源码和 cannjudge 的 `run_kernel` 入口 |
| [main.asc](main.asc) | 独立板测入口，负责设备初始化、数据搬运和 Matmul 工作区 |
| [run.sh](run.sh) | 构建、生成测试数据、运行并校验 |
| [scripts/QuantMatmulReluQuant.py](scripts/QuantMatmulReluQuant.py) | NumPy 参考实现 |

## 板端运行

在装有 CANN 9.0、CMake、make、Python 3 和 NumPy 的昇腾 910B Linux 环境中，从本目录运行。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh
```

脚本会重新生成本目录下的 `build/`，运行一个样例。校验脚本逐元素比较 INT8 输出，并按脚本中的绝对和相对容差检查 FP32 scale。
