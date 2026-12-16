# DeepSeek-V4.1-Flash on 8×A100-40GB

<p align="center">
  <b>用 6 年前的 8 张 A100-40GB 老卡，跑出满血 DeepSeek-V4.1-Flash（256K 上下文 · 原生识图 · 480+ tok/s 解码 · Claude Code 直连）</b><br/>
  <sub>Run Full-Featured DeepSeek-V4.1-Flash on Legacy 8× NVIDIA A100-SXM4-40GB GPUs — No Extra Weight Quantization, 256K Context, Native Vision &amp; Speculative Decoding</sub>
</p>

<p align="center">
  <b><a href="#中文文档">简体中文（下方）</a></b> | <a href="#english-documentation">English</a> | <a href="./docs/architecture.md">深度技术原理与显存精算 / Architecture Deep Dive</a>
</p>

---

<a id="中文文档"></a>

## 为什么做这个项目？

很多团队手里还有一批几年前采购的 **8× A100-40GB** 机器。跟动辄 80GB～192GB 显存的 H100/H200/B200 相比，这套硬件在今天看起来已经很“丐”了——**显存只有新卡的 1/2 到 1/5，还没有 Hopper/Blackwell 的原生 FP8 矩阵计算单元**。

如果你直接拿官方默认配置在这台机器上拉起 **DeepSeek-V4.1-Flash**（原生 MXFP4+MXFP8 权重 + 原生多模态视觉 + DSpark 投机解码 + 256K 上下文），会立刻撞上两堵墙：

1. **显存根本塞不下**：权重还没加载完、或者一建 CUDA Graph 就直接 OOM，更别提留空间给 256K KV Cache 和视觉模型了。
2. **就算硬缩上下文勉强跑起来，速度也很慢**：老架构（SM80）被主流框架当成“二等公民”，大量高速内核（融合 FP8 解码、低延迟 NVSwitch 通信、分片投机采样）要么退化成慢速兼容路径，要么直接按版本号给禁用了。

**这个项目的核心目标只有一件事**：不对模型做任何“阉割”或二次降精度量化，纯靠系统工程把 8 张 40GB 老卡的每一兆显存和每一分硬件底子榨干，让它既能**稳跑 256K 上下文 + 原生识图**，又能**在日常写代码（尤其是 Claude Code）时飙到接近顶级新卡的顺滑体感**。

---

## 最终实测效果（8× A100-SXM4-40GB NVSwitch）

配置：8 卡全量原生权重 + 原生多模态识图 + DSpark `K=5` 完整概率投机解码 + 256K 上下文（实际可用物理 KV 池 **`341,420 tokens`**，即 `1.30 倍` 256K），全程 **0 OOM、0 请求抢占**。

### 生成速度（Decode，Anthropic `/v1/messages` 流式实测）

| 使用场景 | 单人单流 (`C=1`) | 4 并发同时跑 (`C=4` 总吞吐) | 体感说明 |
| :--- | :---: | :---: | :--- |
| **写代码（`T=0.0`）** | **`481.6 tok/s`** *(峰值 `487.2`)* | **`1,271.9 tok/s`** | 刷屏级出码，单流每秒近 500 token |
| **输出大段 JSON（`T=0.0`）** | **`443.2 tok/s`** | **`1,244.9 tok/s`** | 结构化输出极稳 |
| **中文深度思考（`T=0.6`）** | **`215.9 tok/s`** *(峰值 `228.2`)* | **`596.9 tok/s`** | 保留完整 `<think>` 思考链与概率采样 |
| **长文/散文创作（`T=0.6`）** | **`189.4 tok/s`** | **`491.4 tok/s`** | 高随机度文本同样流畅 |

### 长上下文吞吐与识图（0 缓存冷启动实测）

| 测试项 | 实测耗时与速度 | 5Hz 监控最低剩余显存 |
| :--- | :--- | :---: |
| **122K 仓库代码冷读入**（`109,021` 新 token） | **`12.33 秒`（`8,841 tok/s`）** | `144 MiB` |
| **182K 超长文本冷读入 + 大海捞针**（`182,108` 新 token） | **`21.05 秒`（`8,651 tok/s`）**，精确命中 | `106 MiB` |
| **原生截图识图 OCR** | **`0.404 秒`**，文字逐字识别 | `106 MiB` |

> 日常在 Claude Code 里多轮对话命中前缀缓存（Prefix Cache）后，无需重新冷读入，首字延迟基本在毫秒～亚秒级。

---

## 核心思路：怎么把 40GB 老卡调教成这样？

撇开琐碎的代码改动，整个方案其实围绕着 **5 个极其朴素但关键的系统原则**：

### 1. 显存瘦身：把“不该长驻 GPU 显存”的东西统统请出去（立省 `3.3+ GB/卡`）
40GB 卡最怕浪费。我们逐字节核算了每一块显存去向，消灭了四类无意义的占用，**且全程 100% 数学等价、不损模型精度**：
- **一份权重两用，砍掉 2.4 GB/卡双份冗余**：默认实现为了兼顾老卡预填速度，把 MXFP8 权重在显存里同时存了一套 1 字节 FP8（给解码）和一套 2 字节 BF16（给预填）。我们改为只存一份紧致 FP8：解码时直接走高速 FP8 GEMV，预填时用单遍位运算 Triton 算子在显存里“现用现解”成 BF16 交给 Tensor Core 算完即放，直接省出 `2.4 GB/卡`。
- **视觉编码器平时躺内存，传图时“流式过卡”**：写代码 95% 都是纯文本，把几百兆的原生 BF16 视觉编码器常驻每张 GPU 太奢侈。我们让它常驻主机内存，只有真正收到图片时，才每次只搬一个 Block（约 `24 MB`）进 GPU 算完马上撤回——**纯文本 0 显存占用、0 速度损耗，传图照样 0.4 秒识图**。
- **低频查表交给主机锁页内存（UVA）**：词表 `embed_tokens` 和草稿查表 `markov_w1` 每步只按 ID 读极少数几行，对显存带宽毫无需求。直接放进锁页主机内存由 GPU 通过 PCIe 零拷贝读取，白赚 `220+ MB/卡`，延迟不到 1 微秒。
- **消灭 8 卡“各自存一份”的重复矩阵与过宽临时缓存**：把原本 8 张卡各存一份的注意力输入投影、MoE 路由门控、草稿投影矩阵、以及启动时的重复占位权重全部切分或去重；同时在长文预填时对 Engram 和草稿上下文做 256-token 微切块、收紧 MoE 过分配的工作区和为 80GB 卡设定的超大冗余预留。

### 2. 长上下文破局：靠 MLA 天然低维 + 4-bit KV 在 40GB 里开出 256K
把上面硬抠出来的 `3.3+ GB/卡` 显存全部让给 KV Cache，再配合 DeepSeek MLA 架构支持的 `nvfp4_ds_mla`（16 元素细粒度分块压缩 KV，显存比 FP8 KV 再减半），单卡 40GB 最终能稳定划分出 **`341,420 tokens`** 的 KV 池——既能吃下完整 `256K` 单会话，也能扛住 4 并发同时工作不抢占。
- **关于精度透明说一句**：模型权重本身、全部算子优化和投机解码都是 **100% 数学无损**；整套方案唯一带一点压缩的只有 KV Cache 的 `nvfp4_ds_mla`（理论微差 `< 0.3%～0.5%`，实测 182K 大海捞针精确命中）。如果你追求极致无损 KV，启动时加一个环境变量 `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072` 就能一键切回 FP8 KV。

### 3. 硬件潜能全开：别让“老架构”的保守判断封印 A100 的底子
A100-SXM4 其实硬件底子并不差（单卡 `1.55 TB/s` 带宽 + 8 卡 `600 GB/s` 全互联 NVSwitch），只是默认框架对老架构有很多保守回退：
- **修好注意力输出投影（`wo_a`）的慢速回退**：8 卡并行时每卡只有 1 组输出投影，但原生加载流程误把它划进了慢速模拟反量化路径。接回融合 FP8 GEMV + 位运算解包后，单流解码直接跳涨 30%+、预填提速 14%。
- **解锁 A100 原生能跑的分片投机采样（DSpark `K=5`）**：框架里把高速的 CuTe DSL 分片马尔可夫采样用版本号锁在了最新架构上，但检查底层 PTX 指令发现全部是 A100 原生支持的。放开后，投机草稿的显存读取骤降 40 倍、省掉跨卡拼词表，还释放了重复权重，同时**完整保留概率采样**（不用为了刷分强切成死板的 Greedy）。
- **绕开笨重通信，直走 NVSwitch 低延迟路径**：在 8 卡单机专家并行（`EP=8, DP=1`）下打通 Ampere 专用的 Two-Shot Lamport 卡间直接同步（约 6 微秒级），同时精简闲置的 NCCL 通道缓冲，既更快又更省显存。
- **纯文本不替多模态背锅**：即使开启了原生多模态，系统也会按请求自动区分——纯文本请求依然触发深层预填剪枝加速，带图请求自动保留完整路径，互不干扰。
- **避开“切太碎反而更慢”的 MoE 陷阱**：A100 锁满 `1410 MHz` 避免空闲降频；实测发现 DeepSeek 有 384 个专家，把长文预填硬切到 512 token 会让每个专家每次只算 8 个 token、陷入频繁搬权重的泥潭，反而慢 2.8 倍。保持 `1536` 批量大小才是 40GB 显存与 `8,800 tok/s` 预填速度的甜点。

### 4. 为日常写代码（特别是 Claude Code）把坑提前填平
不用再外挂 LiteLLM 或任何中转转换器，一个端口直接把高频痛点全解决：
- **双协议一把 Key**：同时原生支持 OpenAI（`/v1/chat/completions`、`Authorization: Bearer`）和 Anthropic（`/v1/messages`、`x-api-key`），`/health` 保持免鉴权方便探活。
- **开箱兼容 Claude Code 默认参数**：补齐 Claude Code 默认下发的 `effort="medium"` / `"minimal"` 思考强度映射，彻底告别一连上去就报 HTTP 400。
- **0 额外显存的“主模型 + 快速探索”双档位**：同一份权重和 KV 池同时暴露 `DeepSeek-V4.1-Flash`（完整深度思考写代码）和 `DeepSeek-V4.1-Flash-Fast`（对应 `haiku` 别名，自动跳过冗长 `<think>` 过程，让 Claude Code 并行翻文件、搜代码快如闪电），并确保工具调用报错信息完整透传给模型。

### 5. 零魔改基础镜像：外挂式一键部署
本仓库**不打包、不分发庞大的定制镜像**。首次启动时，脚本自动从社区公开镜像（`lazymio/vllm-backport:latest-sm80`）里提取所需源文件，完成改造、语法编译检查和 SHA256 签名后，以只读方式挂载进容器。任何一台干净的 8×A100-40GB Linux 服务器，一条命令即可复现全部效果。

更底层的逐项原理与显存明细表见 [docs/architecture.md](./docs/architecture.md)。

---

## 快速部署（3 分钟上手）

### 前置条件
- **硬件**：`8× NVIDIA A100-SXM4-40GB`（推荐 NVSwitch / NVLink 全互联）+ 建议 `≥ 256 GB` 主机内存（用于 Engram 词表卸载和视觉编码器常驻）。
- **软件**：Linux x86_64、NVIDIA 驱动 `≥ 535`、Docker + NVIDIA Container Toolkit。
- **拉取基础镜像**：
  ```bash
  docker pull lazymio/vllm-backport:latest-sm80
  ```
- **下载模型权重**：将 `DeepSeek-V4.1-Flash` 原生 48 分片 safetensors 权重放到本地目录（如 `/models/DeepSeek-V4.1-Flash`）。

### 第一步：硬件与环境预检
```bash
git clone https://github.com/lancelin111/deepseek-v41-flash-a100-40g.git
cd deepseek-v41-flash-a100-40g

MODEL_DIR=/models/DeepSeek-V4.1-Flash bash scripts/doctor.sh
```

### 第二步：一条命令启动（自动生成覆盖文件 + 锁频 + 拉起服务）
```bash
MODEL_DIR=/models/DeepSeek-V4.1-Flash \
API_KEY="sk-your-secret-key" \
API_PORT=8005 \
bash scripts/launch.sh
```

按需切换的常用选项：
- **纯文本大 KV 模式**（不加载视觉）：`PROFILE=text MODEL_DIR=... bash scripts/launch.sh`
- **绝对无损 FP8 KV 模式**（128K 上下文）：`KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072 MODEL_DIR=... bash scripts/launch.sh`
- **Docker Compose 方式**：见 [`deploy/docker-compose.yml`](./deploy/docker-compose.yml)
- **跨网段 SSE 零缓冲反代**：如果 GPU 节点无法被办公网直连，直接套用 [`deploy/nginx-reverse-proxy.conf.example`](./deploy/nginx-reverse-proxy.conf.example) 即可零缓冲中转（含 256MB 多模态请求体与长超时配置）。

### 第三步：跑一遍端到端验证与压测
```bash
# 验证鉴权、OpenAI、Anthropic 流式（effort=medium）、原生识图 OCR、长文大海捞针
python3 benchmarks/smoke_test.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-secret-key

# 复现本文顶部的 C=1 / C=4 多场景解码 + 62K/122K 冷预填压测
python3 benchmarks/bench_suite.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-secret-key
```

### 第四步：直连 Claude Code
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
export ANTHROPIC_API_KEY="sk-your-secret-key"
export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1

claude
```
或直接参考 [`deploy/claude-code-settings.example.json`](./deploy/claude-code-settings.example.json) 填入 `~/.claude/settings.json`。

---

<br/>

<a id="english-documentation"></a>

# English Documentation

## Why This Project Exists

Many teams still operate **8× NVIDIA A100-SXM4-40GB** nodes bought years ago. Compared to modern H100/H200/B200 clusters (80–192 GB HBM3/HBM3e + native FP8 Tensor Cores), 40 GB Ampere cards look severely constrained: **half to a fifth of the VRAM per GPU, and no hardware FP8 matrix units**.

Trying to launch **DeepSeek-V4.1-Flash** with its **native multimodal Vision encoder**, **DSpark speculative decoding**, and a **256K context window** using stock settings hits two walls immediately:

1. **Out of Memory before serving a single token**: BF16 weight duplication, resident Vision weights, replicated per-rank matrices, and 80 GB-oriented memory margins overflow 40 GB cards during load or CUDA Graph capture.
2. **Legacy-architecture slow paths**: Even if you shrink the context to barely fit, older SM80 GPUs hit conservative framework fallbacks — disabling fast fused FP8 kernels, low-latency NVSwitch collectives, and sharded speculative sampling.

**Our goal is straightforward**: run the **full native model (no secondary weight quantization, full Vision, full probabilistic DSpark `K=5`, and 256K context)** on humble 8× A100-40GB hardware at near-flagship interactive speeds — especially for real-world coding workflows like **Claude Code**.

---

## Measured Production Results (8× A100-SXM4-40GB NVSwitch)

All benchmarks measured with full native MXFP4+MXFP8+BF16 weights, native Vision loaded, `DSpark K=5` probabilistic speculative decoding, and **`341,420 tokens` (`1.30× 256K`)** of physical KV cache — with **0 OOM** and **0 preemptions**.

### Decode Speed (Anthropic `/v1/messages` SSE)

| Workload | Single-Stream (`C=1`) | 4-Way Concurrent (`C=4` Aggregate) | Notes |
| :--- | :---: | :---: | :--- |
| **Code Generation (`T=0.0`)** | **`481.6 tok/s`** *(peak `487.2`)* | **`1,271.9 tok/s`** | End-to-end Python/Rust module generation |
| **Structured JSON (`T=0.0`)** | **`443.2 tok/s`** | **`1,244.9 tok/s`** | Large schemas & inventories |
| **Chinese Deep Thinking (`T=0.6`)** | **`215.9 tok/s`** *(peak `228.2`)* | **`596.9 tok/s`** | Full adaptive `<think>` + probabilistic sampling |
| **Creative Prose (`T=0.6`)** | **`189.4 tok/s`** | **`491.4 tok/s`** | High-entropy writing |

### Cold Prefill & Native Vision (0% Prefix Cache Hit)

| Test | Measured Speed / Latency | Min Free VRAM (5 Hz Monitor) |
| :--- | :--- | :---: |
| **122K Cold Prefill** (`109,021` uncached tokens) | **`12.33 s` (`8,841 tok/s`)** | `144 MiB` |
| **182K Cold Prefill + Needle** (`182,108` uncached tokens) | **`21.05 s` (`8,651 tok/s`)**, exact match | `106 MiB` |
| **Native Vision OCR** | **`0.404 s`**, exact text match | `106 MiB` |

---

## How We Make 40GB Legacy GPUs Fly: 5 System Principles

Rather than treating this as a bag of ad-hoc tweaks, the entire deployment is built around five clean systems-engineering principles (full breakdown & VRAM ledger in [`docs/architecture.md`](./docs/architecture.md)):

1. **Evict Everything That Does Not Belong Permanently in HBM (`3.3+ GB/GPU` reclaimed, 100% mathematically lossless)**
   - **Single-copy FP8 weights (`-2.4 GB/GPU`)**: Eliminate the duplicated BF16 copy kept for prefill. Keep only 1-byte packed FP8 in VRAM — run fused CuTe DSL FP8 GEMV for decode (`M ≤ 24`), and unpack on the fly into BF16 via a single-pass bitwise Triton kernel for cuBLAS prefill (`M > 24`).
   - **On-demand streaming Vision (`~24 MB` transient peak)**: Keep the full BF16 Vision & Aligner in host RAM; stream one block at a time onto the GPU only when an image arrives (`0 ms` text overhead, `0.40s` OCR).
   - **Host-pinned UVA lookup tables (`-220+ MB/GPU`)**: Move sparse-access `embed_tokens` and `markov_w1` tables to pinned host memory read directly by GPUs over PCIe UVA (`< 1 µs` per lookup).
   - **Shard replicated matrices & right-size transient peaks**: TP8-shard `fused_wqa_wkv`, MoE router gates, and DSpark `main_proj`; drop redundant placeholder allocations; micro-chunk Engram & DSpark prefill intermediates to 256 tokens; fix oversized MoE workspaces and 80 GB-sized margins.

2. **Unlock 256K Context Inside 40 GB via MLA + `nvfp4_ds_mla` KV**
   - Feeding all `3.3+ GB/GPU` of reclaimed VRAM into `nvfp4_ds_mla` yields **`341,420 tokens`** (`1.30× 256K`) of physical KV capacity with `>100 MiB` verified headroom under 182K prefill + Vision.
   - **Precision transparency**: Weights, all compute kernels, and probabilistic DSpark verification are **100% mathematically lossless**; `nvfp4_ds_mla` KV is the only slightly compressed component (`< 0.3–0.5%` theoretical delta at extreme depth, passing 182K exact needle). Switch back to FP8 KV anytime with `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072`.

3. **Unshackle Ampere's Real Silicon Capabilities**
   - **Restore fast fused `wo_a` execution**: Under `TP=8`, each GPU holds a single `wo_a` group, yet upstream loading overwrote it with slow emulation dequantization. Routing all 43 `wo_a` layers back through CuTe DSL GEMV + Triton unpack boosted decode by `30%+` and prefill by `14%`.
   - **Enable SM80 Sharded Markov Speculative Sampling (`DSpark K=5`)**: The underlying PTX instructions in `ShardedMarkovSampling` are native SM80 instructions gated only by an overly strict version check. Enabling it cuts Markov HBM traffic by `40×`, removes draft LM-head AllGather, frees replicated `markov_w2`, and preserves full probabilistic sampling.
   - **Use 600 GB/s NVSwitch directly**: Unlock SM80 Two-Shot Lamport NV12 P2P AllReduce (`~6 µs`) for `EP=8, DP=1`, and trim redundant NCCL buffers.
   - **Zero-penalty coexistence for text & vision**: Pure-text requests automatically trigger deep-layer prefill tail-skip even with Vision loaded, while image requests keep full replay.
   - **Respect 384-expert MoE batch physics**: Lock A100 clocks to `1410 MHz`, and avoid overly tiny long-prefill chunks (`512` tokens drops per-expert utilization to `8` tokens and slows 30K prefill `2.8×`; `MAX_BATCHED_TOKENS=1536` hits the throughput/VRAM sweet spot).

4. **First-Class Claude Code & Dual-Protocol Ergonomics**
   - Single port serving OpenAI (`/v1/chat/completions`, `Bearer`) and native Anthropic (`/v1/messages`, `x-api-key`) with one API key.
   - Adds missing `"minimal"` / `"medium"` reasoning effort mappings so Claude Code's default `output_config.effort="medium"` works out of the box without HTTP 400 errors.
   - Zero-extra-VRAM dual routing: `DeepSeek-V4.1-Flash` for deep coding/thinking and `DeepSeek-V4.1-Flash-Fast` (`haiku` alias) for ultra-fast non-thinking repo exploration, plus deterministic `[Tool Error]` propagation.

5. **Zero Custom Docker Images — Declarative Read-Only Overlays**
   - No multi-GB forked images to maintain. `scripts/launch.sh` extracts upstream files directly from `lazymio/vllm-backport:latest-sm80`, applies and syntax-verifies the overlays with a SHA256 manifest, and mounts them read-only.

---

## Quickstart

```bash
# 1. Pull the public SM80 base image
docker pull lazymio/vllm-backport:latest-sm80

# 2. Clone & run hardware preflight check
git clone https://github.com/lancelin111/deepseek-v41-flash-a100-40g.git
cd deepseek-v41-flash-a100-40g
MODEL_DIR=/models/DeepSeek-V4.1-Flash bash scripts/doctor.sh

# 3. One-command launch (auto-builds overlays, locks A100 clocks, starts serving)
MODEL_DIR=/models/DeepSeek-V4.1-Flash \
API_KEY="sk-your-secret-key" \
API_PORT=8005 \
bash scripts/launch.sh

# 4. Run end-to-end smoke & benchmark suites
python3 benchmarks/smoke_test.py --base-url http://127.0.0.1:8005 --api-key sk-your-secret-key
python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8005 --api-key sk-your-secret-key
```

Connect **Claude Code** directly (no LiteLLM/proxy needed):

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
export ANTHROPIC_API_KEY="sk-your-secret-key"
export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

---

## Repository Layout

```text
deepseek-v41-flash-a100-40g/
├── scripts/
│   ├── launch.sh                        # Turnkey launcher (auto-overlay build + clock lock + serve)
│   ├── build_patches.py                 # Declarative SM80 40GB overlay generator + SHA256 verifier
│   ├── doctor.sh                        # Hardware, NVLink, RAM, Docker & model shard checker
│   └── stop.sh                          # Graceful container stop/remove
├── deploy/
│   ├── docker-compose.yml               # Declarative Docker Compose template
│   ├── nginx-reverse-proxy.conf.example # Zero-buffering SSE & 256MB multimodal proxy template
│   └── claude-code-settings.example.json
├── benchmarks/
│   ├── smoke_test.py                    # Auth, OpenAI, Anthropic SSE, Vision OCR & needle smoke test
│   └── bench_suite.py                   # Multi-category C=1/C=4 decode & cold prefill suite
├── docs/
│   └── architecture.md                  # System architecture, VRAM ledger & lessons learned
├── README.md
└── LICENSE                              # Apache-2.0
```

## Credits & License

- Built on [vLLM](https://github.com/vllm-project/vllm) and [`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport).
- Model architecture by **DeepSeek-AI** (`DeepSeek-V4.1-Flash`).
- Licensed under the [Apache License 2.0](./LICENSE).
