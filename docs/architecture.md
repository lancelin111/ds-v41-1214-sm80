# 系统架构、40GB 显存精算与实战避坑指南
# Architecture, 40GB VRAM Ledger & Engineering Lessons

<p align="center">
  <b><a href="#中文技术解析">简体中文（下方）</a></b> | <a href="#english-architecture-guide">English</a>
</p>

---

<a id="中文技术解析"></a>

## 一、在 8×A100-40GB 这种受限硬件上，真正卡脖子的地方在哪？

很多人觉得老卡跑不动新模型是因为“算力不够”，其实在 **8× A100-SXM4-40GB** 上部署 **DeepSeek-V4.1-Flash** 时，真正的矛盾不是算力，而是**“显存空间极度紧缺”与“框架对老架构的保守退化”叠加**：

1. **物理显存死线**：单卡一共只有 `40,960 MiB`（40 GiB）。光是加载原生 MXFP4 MoE + MXFP8 Attention + BF16 关键层 + CUDA 上下文，就吃掉了绝大部分空间；如果再加载原生多模态视觉编码器、DSpark 投机草稿模型、CUDA Graph 以及 256K KV Cache，默认配置连启动阶段都撑不过去。
2. **老架构（SM80 Ampere）没有硬件 FP8 Tensor Core**：推理框架为了在老卡上能跑通 MXFP8 权重，默认选择了一种“拿显存换省事”的策略——加载时把所有 MXFP8 权重在显存里完整反量化一份 BF16 留着，或者每步推理时走慢速反量化回退；同时把不少为新架构准备的高效内核（例如分片马尔可夫投机采样、NVLink 低延迟集体通信）直接按架构代际或并行模式关掉了。

因此，要在这种硬件上把满血模型跑稳、跑快，不能靠“砍模型精度”或“砍功能”，而必须系统性地从 **显存布局、计算路径、卡间通信、长文调度、客户端协议** 五个层面做全链路治理。

---

## 二、五大系统工程支柱

### 支柱 1：显存空间精算——无损抠出 `3.3+ GB/卡`

下面每一项显存回收都严格满足 **100% 数学等价**，没有任何权重二次量化或精度近似：

| 优化维度 | 默认框架的显存浪费 | 我们的系统方案 | 显存与延迟收益 |
| :--- | :--- | :--- | :--- |
| **MXFP8 权重单份存储** | 同一层权重在显存存两份：1 字节 FP8（给解码 GEMV）+ 2 字节 BF16（给预填 cuBLAS） | 只留 1 份紧致 FP8；解码（行少、吃带宽）直接跑 CuTe DSL FP8 GEMV，预填（行多、吃算力）现场用单遍位运算 Triton 算子瞬时解包为 BF16 算完即释放 | **省 `~2.4 GB/卡`**，预填吞吐反而更高 |
| **多模态视觉流式上卡** | 完整 BF16 Vision 与 Aligner 常驻 8 张 GPU 显存，即便只聊纯文本 | 视觉模块常驻主机内存；收到图片时按 Block 逐块异步拷入 GPU 算完即卸载，单块峰值仅约 `24 MiB` | **省 `~0.6+ GB/卡`**，纯文本 `0 ms` 损耗，识图 `0.40s` |
| **低频查表移至 UVA 主机内存** | `embed_tokens` 与草稿 `markov_w1` 占着宝贵 HBM，每步却只查极少数几行 | 搬进锁页主机内存（Pinned RAM），由 GPU 通过 PCIe UVA 零拷贝直接寻址 | **省 `~221 MiB/卡`**，单步查表 `< 1 µs` |
| **消灭 8 卡重复矩阵与占位副本** | `fused_wqa_wkv`、384 专家路由 `gate`、DSpark `main_proj`、`markov_w2` 8 卡全量重复；草稿初始化还先分配一遍 `embed/lm_head` 占位 | 全部按 TP8 切分到 8 卡，推理时用极快 NVSwitch `all_gather_columns` 拼回；初始化直接延迟绑定主模型权重 | **省 `~800+ MiB/卡`** |
| **削平预填瞬态峰值与冗余预留** | Engram / DSpark 预填一次性分配整批中间缓存；Marlin MoE `workspace1` 按 `max(N, K)` 过分配；Lamport 邮箱按 128 行分配；KV 保留了按 80GB 卡设定的 `1.5 GB` 冗余 | Engram 与 DSpark 预填按 `256 token` 微切块；修正 `workspace1` 为 `(M*topk, N)`；Lamport 邮箱收紧至 24 行；KV 安全余量精细化到 40GB 黄金值（`96 MiB / 0.25 / 64 MiB`）；加载期 Marlin scale 改为逐专家转换消峰 | **削平 `300+ MiB/卡` 瞬态尖峰**，确保 182K+ 识图同时运行仍有 `>100 MiB` 实测余量 |

### 支柱 2：KV Cache 策略——在 40GB 里稳开 256K 上下文

- **物理机制**：DeepSeek 的 MLA（Multi-head Latent Attention）天然把 KV 压缩到了低维潜在向量；在此之上启用 `nvfp4_ds_mla`（每 16 个元素共享独立缩放因子）后，KV 占用再降一半。
- **实测容量**：上述显存瘦身全部反哺 KV 池后，8 张 40GB 卡合计划出 **`341,420 tokens`** 的物理 KV 空间（`1.30 倍` 256K），可以同时支撑单条 256K 超长上下文，或 4 条并发会话无抢占运行。
- **精度与可切换性**：这是整套系统里唯一存在极轻微压缩的地方（182K 大海捞针实测 100% 精确命中）。如果你的业务不需要 256K、只需要 128K 且希望 KV 也完全使用 FP8，启动时传 `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072` 即可切换。

### 支柱 3：解除老架构的计算与投机解码封印

1. **修复 43 层 Attention 输出投影（`wo_a`）的慢速回退**：
   - 在 `TP=8` 切分后，每张 GPU 只剩 1 组 `wo_a`（40 层主模型 + 3 层 DSpark），数学上就是普通二维矩阵乘法。但上游模型加载逻辑在看到分组标记（`is_bmm`）时会把它强制覆盖回慢速模拟反量化路径，导致每生成一个 token 都要在 43 层上反复反量化。
   - 修正加载逻辑、让单组 `wo_a` 走与其余线性层一致的 CuTe DSL FP8 GEMV（解码）+ Triton 位运算解包（预填）后，**单流解码直接提速 `+31%`、4 并发提速 `+20%`、122K 冷预填提速 `+14%`**。
2. **为 A100 解锁分片马尔可夫投机采样（DSpark `K=5`）**：
   - DSpark 投机解码在生成 5 步草稿词时，默认会在每张卡上读取整张词表头并跨卡 AllGather，成为明显的带宽瓶颈。
   - 框架自带的高速 CuTe DSL `ShardedMarkovSampling` 原本用版本号限制在 SM100 以上，但核对底层 PTX 后发现全部是 A100 原生支持的指令（`mma.m16n8k16`、`ld/st.relaxed.sys`、`membar.sys`）。放开 SM80 支持并切分连续本地分片后，草稿采样 HBM 读取量下降 **40 倍**、还顺带释放了 `55.2 MiB/卡` 副本权重，且**完整保留概率采样**（不牺牲随机性与多样性）。
3. **打通 600 GB/s NVSwitch 直连通信**：
   - 在单机 8 卡专家并行（`EP=8, DP=1, PCP=1`）场景下，MoE 路由后不需要跨节点 All2All，因此可以直接启用 Ampere 专用的 Two-Shot Lamport 卡间直接同步（约 `6 µs`）替代通用 NCCL AllReduce；同时将退居二线的 NCCL 通道数收敛至 `2`，既快又省显存。
4. **多模态共存下的纯文本预填剪枝（CED Tail-Skip）**：
   - 上游在开启多模态时全局关闭了纯文本预填的后半段层跳过优化。我们改为在每个请求槽位上记录该请求是否真的携带图片——**纯文本请求照常触发剪枝极速预填，带图请求保持完整多模态路径**。

### 支柱 4：面向真实开发流（Claude Code）的原生适配

- **双协议统一鉴权**：Auth 中间件同时识别 `Authorization: Bearer` 与 `x-api-key`，OpenAI 与 Anthropic 客户端共用一把 Key，`/health` 免鉴权。
- **思考档位补齐**：补充 `minimal (25)` 与 `medium (65)` 推理强度映射，解决 Claude Code 默认请求 `output_config.effort="medium"` 触发 HTTP 400 的问题。
- **零显存双模型路由 + 错误保留**：主模型（`DeepSeek-V4.1-Flash` / `opus` / `sonnet`）完整深度思考；快模型别名（`DeepSeek-V4.1-Flash-Fast` / `haiku`）共享同一份显存与 KV 池，自动关闭冗长 `<think>`，专门承接并行代码探索子代理；并确定性保留 `tool_result.is_error=true` 的错误前缀。

### 支柱 5：声明式无侵入部署

所有改造全部收敛在 [`scripts/build_patches.py`](../scripts/build_patches.py) 这一个可读、可审计的脚本里。[`scripts/launch.sh`](../scripts/launch.sh) 启动前自动以当前基础镜像为源头生成只读覆盖文件，并做编译检查和哈希校验，不污染宿主机、不依赖私有构建镜像。

---

## 三、几条真金白银的实战避坑结论

1. **不要对 384 专家的 MoE 开启过小的长文预填分块（实证：`LONG_PREFILL_THRESHOLD=512` 反而慢 `2.8 倍`）**
   - 直觉上大家以为把 30K+ 长提示词切成 `512` token 小块能降延迟、防阻塞；但 DeepSeek-V4.1 有 **384 个路由专家（每次激活 6 个）**，512 token 分摊到每个专家平均只有 `8` 个 token，GPU 几乎全在空等 HBM 搬运专家权重，实测 30K 预填从 `3.75s` 恶化到了 `10.57s`。
   - 保持 `LONG_PREFILL_THRESHOLD=0` 并采用 `MAX_BATCHED_TOKENS=1536`（平均每专家 ~24 tokens），才能在 40GB 显存安全线内维持 `8,650～8,840 tok/s` 的高吞吐冷预填。
2. **CUDA Graph 捕获规模按真实并发精准定制（`[1, 2, 4]`）**
   - 40GB 卡上每多捕获一个无用的大批量 CUDA Graph 都会永久吃掉可观的 KV 空间。面向个人极速编码 + 最多 4 路并发子代理，精准锁定 `DECODE_CG_SIZES=[1,2,4]` 与 `MAX_NUM_SEQS=4`，即可 100% 覆盖全部解码路径且把省下的显存全部留给长上下文。
3. **一定要锁 A100 满频（`1410 MHz`）**
   - A100 在对话间隙会自动降频，下一轮请求到来时有明显的升频爬坡抖动。启动脚本默认执行 `nvidia-smi -pm 1` 与 `1215,1410 MHz` 锁频，可显著压低首字与单步尾延迟。

---

<br/>

<a id="english-architecture-guide"></a>

## English Architecture Guide

### 1. What Actually Bottlenecks Legacy 8× A100-40GB Hardware?

Deploying **DeepSeek-V4.1-Flash** (native MXFP4+MXFP8+BF16 weights + Vision + DSpark `K=5` + 256K context) on **8× A100-SXM4-40GB** fails out of the box not because A100 lacks compute, but because **strict 40 GB per-GPU HBM ceilings** collide with **conservative legacy-SM80 framework fallbacks**:

- **HBM starvation**: Stock vLLM duplicates MXFP8 Dense weights in BF16 (`~2.4 GB/GPU`), keeps the full BF16 Vision encoder resident on all 8 ranks, replicates multiple auxiliary projections across ranks, and reserves `1.5 GB/GPU` of 80 GB-sized margins.
- **Disabled SM80 fast paths**: Without Hopper FP8 Tensor Cores, stock code falls back to slow per-step emulation on `wo_a`, disables SM80 Lamport P2P AllReduce under `EP=8`, and gates CuTe DSL `ShardedMarkovSampling` behind an SM100 check even though its PTX is native SM80.

### 2. Five Systems-Engineering Pillars

1. **Lossless VRAM Reclamation (`3.3+ GB/GPU` freed, 100% mathematically equivalent)**
   - **Single-copy MXFP8 storage (`-2.4 GB/GPU`)**: Keep 1-byte packed FP8 only — CuTe DSL FP8 GEMV for decode (`M ≤ 24`), single-pass bitwise Triton unpack to BF16 -> cuBLAS for prefill (`M > 24`).
   - **24 MiB Streaming Vision**: Hold Vision & Aligner in host RAM and stream one block at a time onto GPU only when an image is present (`0 ms` text penalty, `0.40s` OCR).
   - **Pinned-RAM UVA lookup tables (`-221 MiB/GPU`)**: Serve sparse row lookups (`embed_tokens`, `markov_w1`) directly over PCIe UVA (`< 1 µs`).
   - **Eliminate 8-way duplication & transient spikes**: TP8-shard `fused_wqa_wkv`, MoE router gates, DSpark `main_proj`, and `markov_w2`; skip `316 MiB` placeholder allocations; micro-chunk Engram/DSpark prefill intermediates to 256 tokens; fix Marlin `workspace1` over-allocation and right-size 40 GB margins.

2. **256K Context Inside 40 GB (`341,420` Physical KV Tokens)**
   - Reinvesting reclaimed HBM into `nvfp4_ds_mla` delivers `1.30× 256K` KV capacity with `>100 MiB` verified 5 Hz free VRAM under simultaneous 182K prefill + Vision OCR.
   - Prefer pure FP8 KV? Pass `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072` at launch.

3. **Unleashing Native Ampere Silicon & NVSwitch**
   - **Fix single-group `wo_a` fallback**: Prevent `ModelOptLinearMethod` from overwriting `DecodeGemvMxfp8LinearKernel` when `bmm_batch_size == 1` (`TP=8`). Unlocks **`+31%`** C=1 decode and **`+14%`** cold prefill across all 43 layers.
   - **Unlock SM80 `ShardedMarkovSampling`**: Lower the capability guard `(10,0) -> (8,0)` (all PTX instructions are native SM80), keep contiguous local shards, free replicated `markov_w2`, slash Markov HBM traffic **`40×`**, and preserve full probabilistic sampling.
   - **NVSwitch Two-Shot Lamport AllReduce**: Enable `~6 µs` SM80 P2P collectives for `EP=8, DP=1, PCP=1`, slimming unused NCCL channels to `2`.
   - **Per-slot multimodal tracking for CED tail-skip**: Pure-text prompts keep fast deep-layer tail-skip while multimodal prompts retain full replay.

4. **Claude Code Native Readiness**
   - Unified `Authorization: Bearer` + `x-api-key` middleware, `"minimal"`/`"medium"` reasoning effort mappings, zero-VRAM dual-profile routing (`DeepSeek-V4.1-Flash` vs. non-thinking `-Fast`/`haiku`), and deterministic `[Tool Error]` preservation.

5. **Empirical Lessons Worth Knowing**
   - **Avoid tiny prefill chunks on 384-expert MoE**: Setting `LONG_PREFILL_THRESHOLD=512` reduced average tokens/expert to `8` and slowed 30K prefill **`2.8×`** (`3.75s -> 10.57s`). Keep `LONG_PREFILL_THRESHOLD=0` with `MAX_BATCHED_TOKENS=1536` (`~24` tokens/expert) for `8,650–8,840 tok/s` cold prefill.
   - **Capture only real decode batch sizes (`[1,2,4]`)** and **lock A100 clocks to `1410 MHz`** to eliminate idle P-state ramp latency while maximizing KV headroom.
