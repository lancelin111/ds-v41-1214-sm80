# 各型号 SM80 显卡适配指南（A100 / A800 / CMP 170HX）
# SM80 Hardware Guide (A100 / A800 / CMP 170HX)

返回主页：[简体中文 README](../README.md) · [English README](../README.en.md)

NVIDIA Ampere **GA100 (`sm_80`)** 家族共享同一套核心计算指令集（TF32/BF16 Tensor Core、SM80 CuTe DSL / Marlin / Triton 算子），区别主要在于**单卡显存容量**和**卡间互联方式（NVSwitch NVLink vs PCIe）**。

---

## 一、推荐配置对照表

| 硬件组合 | 总显存 | 互联类型 | 推荐命令参数 | 预期可用 KV 池与并发建议 | 状态 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **8× A100 SXM4 40GB** | `320 GiB` | NVSwitch (`NV12`) | `--tp 8 --interconnect nvlink` *(默认)* | `nvfp4_ds_mla` 约 `341K` tokens（256K，4 并发）；`fp8_ds_mla` 约 `170–190K`（128K） | **已实测验收** |
| **8× A800 SXM4 40GB** | `320 GiB` | NVSwitch (`400 GB/s`) | `--tp 8 --interconnect nvlink` *(默认)* | 与 A100 SXM4 基本一致，解码略受卡间带宽微差影响 | 架构完全兼容 |
| **8× A100 / A800 PCIe 40GB** | `320 GiB` | PCIe Gen4（无 NVSwitch） | `--tp 8 --interconnect pcie` | 显存池接近 320G 档；无 NVLink 时通信走 NCCL，延迟高于 SXM | 架构兼容 |
| **8× CMP 170HX（40GB / 64GB 解锁版）** | `320–512 GiB` | PCIe | `--tp 8 --interconnect pcie` | 64GB 版可把 `MAX_NUM_SEQS` 提到 `8–16`、KV 切回 `fp8_ds_mla` 仍可开 256K+ | 架构兼容 |
| **4× CMP 170HX（64GB / 80GB 解锁版）** | `256–320 GiB` | PCIe | `--tp 4 --interconnect pcie` | 自动走 1 字节 MXFP8 `wo_a` + 标准 NCCL；64G×4 建议 `nvfp4_ds_mla`，80G×4 可选 `fp8_ds_mla` | 架构兼容 |
| **4× A100 SXM4 80GB** | `320 GiB` | NVSwitch | `--tp 4 --interconnect nvlink` | 可选 `fp8_ds_mla` 256K，并放宽 `MAX_NUM_SEQS=8`、`DECODE_CG_SIZES=[1,2,4,8]` | 架构兼容 |

> **如何判断自己的机器该用 `nvlink` 还是 `pcie`？**
> 运行 `./setup.sh --check` 查看 `nvidia-smi topo -m`：如果显卡之间显示 `NV12` / `NV8` / `NV4`，就是 `nvlink`；如果显示 `PIX` / `PHB` / `NODE` / `SYS`，就是 `pcie`（`./setup.sh` 默认也会自动探测）。

---

## 二、CMP 170HX 特别说明

**NVIDIA CMP 170HX** 使用的正是 **GA100 (`sm_80`)** 核心，因此本仓库全部 SM80 算子（单份 CuTe DSL FP8 GEMV、位运算 Triton 解包、Marlin MXFP4 MoE、24 MiB 流式视觉、UVA 锁页查表、256-token 预填微切块、`nvfp4_ds_mla` KV）均可直接运行。

使用时注意三点差异：

1. **互联模式必须设 `--interconnect pcie`（或让 `./setup.sh` 自动探测）**：
   - CMP 170HX 没有 NVSwitch，且部分矿卡主板为 PCIe x4/x8 通道。`INTERCONNECT=pcie` 会自动关闭依赖 NVSwitch P2P 的 Lamport AllReduce、列切分 `all_gather_columns` 和 `ShardedMarkovSampling`，平滑退回标准 NCCL，避免启动卡死或 P2P 报错。
2. **关于锁频（`TUNE_HOST`）**：
   - 部分 CMP 170HX 固件不允许执行 `nvidia-smi -ac` / `-lgc`。`scripts/launch.sh` 已对锁频命令做了容错跳过（`|| true`），不会影响正常启动；如希望完全跳过可传 `TUNE_HOST=0`。
3. **显存宽裕时可以适当放宽并发与 KV 精度**：
   - 如果你使用的是 **4× 64GB / 80GB** 或 **8× 64GB** 扩容/解锁版 CMP 170HX，可以在启动时加大并发与 KV 精度：
     ```bash
     TP_SIZE=4 INTERCONNECT=pcie MAX_NUM_SEQS=8 DECODE_CG_SIZES="[1,2,4,8]" \
     MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 API_KEY="sk-your-key" \
     bash scripts/launch.sh
     ```
   - 注意：`TP_SIZE=4` 下每张卡持有 2 组 `wo_a`（`n_local_groups=2`），覆盖层会自动保持 1 字节 MXFP8 并在计算时按需反量化，无需任何手动修改。

---

## 三、主机内存与磁盘要求

- **主机物理内存（RAM）**：建议 `≥ 256 GiB`。Engram 知识表卸载在 CPU 内存，外加常驻内存的 BF16 视觉编码器和锁页 UVA 词表（约 ~220 MiB × 8 进程或共享映射）。
- **磁盘空间与 IO**：原生 48 分片 safetensors 权重需留足对应 SSD 空间；NVMe SSD 可显著缩短冷加载权重时间。
- **共享内存（`/dev/shm`）**：启动脚本默认挂载 `--shm-size=64g` 和 `--ipc=host`，确保多卡 NCCL 与 Python 多进程稳定通信。

---

<br/>

## English Hardware Notes

All NVIDIA **GA100 (`sm_80`)** GPUs — **A100 40GB/80GB, A800 40GB/80GB, and unlocked/repurposed CMP 170HX (40GB/64GB/80GB)** — share the same SM80 compute instruction set. The only practical differences are per-GPU VRAM capacity and interconnect (**NVSwitch vs. PCIe**):

- **SXM NVSwitch nodes (`8× A100/A800 40GB` or `4× A100 80GB`)**: Use `--interconnect nvlink` (auto-detected by `./setup.sh`). Unlocks ~6 µs Two-Shot Lamport NVLink P2P collectives, TP8 column sharding, and SM80 `ShardedMarkovSampling`.
- **PCIe / CMP 170HX rigs (`4× 64G/80G` or `8× 40G+`)**: Use `--interconnect pcie` (auto-detected when `nvidia-smi topo -m` shows no `NV*` links). Automatically disables NVSwitch-only P2P collectives and falls back to NCCL while keeping all VRAM savings (single-copy FP8 weights, streaming Vision, UVA tables, micro-chunking, `nvfp4_ds_mla` KV).
- **Host RAM**: `>= 256 GiB` recommended for Engram CPU offload, idle Vision weights, and pinned UVA tables.
