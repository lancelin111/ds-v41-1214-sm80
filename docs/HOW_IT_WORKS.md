# 它是怎么工作的？
# How Does It Work?

返回主页：[简体中文 README](../README.md) · [English README](../README.en.md) · 详细数据与全参数表见 [DETAILS.md](DETAILS.md)。

---

## 1. 谁干什么活？（把 40GB 显存当成一块紧巴巴的料理台）

DeepSeek-V4.1-Flash-1214 是一个带 384 个专家（MoE）、原生视觉编码器和 Engram 记忆表的超大模型。原版通常部署在单卡 80GB–192GB 的 H100/H200/B200 节点上；而每张 A100-40GB（或低显存 SM80 卡）只有 **40 GB 显存**。

我们的做法和整理小厨房一样：**每一步高频要算的东西留在显卡台面上，偶尔用到的放进主机内存这个大储藏柜，按需取用。**

- **主机内存（储藏柜）：** 存放体积庞大但每次只读一小块的 Engram 知识表、平时待命的视觉编码器，以及按 token ID 稀疏查表的词表（`embed_tokens` / `markov_w1`）。
- **GPU 显存（核心台面）：** 只存一份紧致的主模型权重、投机草稿核心、极小的临时工作区，以及省下来全部喂给 256K 对话记忆池的 KV Cache。

**用技术术语来说：**
- **单份 MXFP8 存储 + 现场按位解包（省 `~2.4 GiB/卡`）：** vLLM 默认的 SM80 路径为了同时照顾小批量解码和大批量预填，会把 MXFP8 Dense 权重在显存里保存两份——一份打包的 1 字节 FP8 给 CuTe DSL GEMV，另一份展开的 2 字节 BF16 给 cuBLAS。我们移除了 BF16 副本：当行数 `M ≤ 24`（解码）时直接调用融合 CuTe DSL `mxfp8_gemv`；当 `M > 24`（预填）时，用一个单遍合并访存的 SM80 位运算 Triton 内核现场无损解包出 BF16 送入 cuBLAS Tensor Core，算完即释放。
- **24 MiB 逐块流式视觉（省 `~600+ MiB/卡`）：** 通过 PyTorch forward pre/post hook 将原生 BF16 Vision blocks 与 Aligner 保持在主机内存，只有真正收到图像输入时，才异步逐块搬入 GPU 计算并立即移回主机——纯文本请求 `0 ms` 开销、单张 OCR 约 `0.40 s`。
- **UVA 锁页主机查表（省 `~221 MiB/卡`）：** `embed_tokens`（158 MiB）和 DSpark `markov_w1`（63 MiB）每步仅按 token ID 读取极少数行，移入 pinned RAM 后由 GPU 通过 PCIe UVA 直接寻址，单步耗时 `< 1 µs`。
- **消除 8 卡重复与峰值尖峰（省 `~1.1 GiB/卡`）：** 将原本 8 卡全量复制的 `fused_wqa_wkv`（329 MiB）、MoE 路由 `gate`（32 MiB）、DSpark `main_proj`（66 MiB）和 `markov_w2`（55 MiB）切分到各卡；延迟绑定 DSpark 共享的 `embed_tokens` / `lm_head` 省去 316 MiB 占位；对预填期 Engram / DSpark 中间缓存做 `256 token` 微切块并修复 Marlin MoE `workspace1` 过分配。

---

## 2. 为什么老卡 A100 写回答能冲到 480 tokens/s？

很多人在 A100 上跑同类模型只有 100–200 tokens/s，并不是硬件带宽不够，而是框架把几条关键快路径留给了新卡，在 SM80 上悄悄退化成了慢路径。我们做了三件“解封印”的事：

- **先猜，再检查（DSpark `K=5` 投机解码）：** 模型自带的小草稿头每步先一口气猜出后面 5 个词，主模型用一次前向计算把 5 个词全部验收完——猜对的直接保留，猜错的立刻纠正。因为最终每个词都经过主模型严格数学校验，**输出质量和概率分布与不用投机解码 100% 相同**，但写代码速度能直接翻倍以上。
- **不把老卡挡在门外：** 原版框架里把高速的「分片马尔可夫采样」按版本号锁死在了 SM100 以上，但底层指令其实 A100 原生全部支持；同时 8 卡并行时注意力输出投影（`wo_a`）的 43 层也被加载流程误打回了慢速模拟反量化路径。把这两处接通后，草稿阶段的显存读写降了 40 倍，单流速度直接跃升 37%+。
- **用好卡间高速路（NVSwitch）：** A100 SXM4 8 卡之间有 600 GB/s 全互联 NVSwitch。单机专家并行下绕开笨重的通用通信，直接走微秒级卡间同步；而对于没有 NVSwitch 的 CMP 170HX / PCIe 卡，脚本则会自动切回安全稳定的标准 NCCL 路径。

**用技术术语来说：**
- **修复 `wo_a` 加载覆盖（`+31%` 解码、`+14%` 预填）：** 在 `TP=8` 下每卡 `n_local_groups = 1`（`bmm_batch_size = 1`），我们在 `BF16Mxfp8LinearMethod.process_weights_after_loading` 中阻止 `ModelOptLinearMethod` 将其覆盖回 `EmulationMxfp8LinearKernel`，让全部 43 层 `wo_a`（40 目标层 + 3 草稿层）统一跑单份 CuTe DSL FP8 GEMV（解码）与位运算 Triton 解包（预填）。
- **解锁 SM80 `ShardedMarkovSampling`：** 检查 `sharded_markov_cute.py` 确认全部 PTX（`mma.m16n8k16`、`ld/st.relaxed.sys`、`membar.sys`）均原生支持 SM80。将门槛从 `(10, 0)` 放宽至 `(8, 0)`，使用连续切片 `head_shard` 并释放重复 `markov_w2`，完整保留 `probabilistic` 概率采样。
- **解锁 `EP=8, DP=1` 下的 Two-Shot Lamport `AmpereAllReduce`：** 单机无跨节点 All2All 时，80 处同步边界全部走约 `6 µs` 的 NV12 P2P 通道，同时将退居二线的 NCCL 通道数降为 `2` 以减少显存缓冲。

---

## 3. 读超长代码库时怎么做到又快又不爆显存？

- **纯文本不替看图背锅：** 开启多模态后，框架默认把纯文本长提示词的后半段加速剪枝（CED）一并关掉了。我们改为按请求逐条判断：没带图的纯文本照常走剪枝快路径，带图请求自动走完整多模态路径。
- **不能切太碎：** DeepSeek-V4.1 有 384 个专家（每 token 激活 6 个）。如果把长预填切得太碎（例如 512 token 一块），平均每个专家每次只分到 8 个 token，GPU 全在反复搬运专家权重，实测反而慢了 **2.8 倍**。保持单步 `1536` token 批量，同时把 Engram 和 DSpark 自己的临时中间层按 `256` token 切小，就能做到**既有 `8,800 tok/s` 的读入速度，又绝不爆 40GB 显存**。
- **256K 对话记忆（KV Cache）：** 省下来的 `3.3+ GiB/卡` 显存全部交给 DeepSeek 的低维 MLA KV Cache（默认 `nvfp4_ds_mla`），在 8×40GB 上直接划出 **`341,420 tokens`** 的物理记忆空间；如果你更偏好零压缩 FP8 KV，也可随时切回 `fp8_ds_mla`（128K）。

---

<br/>

## English Summary

DeepSeek-V4.1-Flash-1214 normally targets 80–192 GB Hopper/Blackwell GPUs. To run the **full native weights + native Vision + probabilistic DSpark `K=5` + 256K context** inside 40 GB SM80 GPUs without secondary weight quantization:

1. **Keep only the hot working set in VRAM (`~3.3+ GiB/GPU` reclaimed, 100% lossless):**
   - **Single-copy MXFP8 weights (`-2.4 GiB/GPU`):** drop the duplicate BF16 weight copy; run fused CuTe DSL FP8 GEMV for decode (`M ≤ 24`) and a coalesced bitwise Triton unpack kernel into cuBLAS BF16 for prefill (`M > 24`).
   - **Streaming Vision (`~24 MiB` peak, `0 ms` on text):** hold BF16 Vision & Aligner in host RAM and stream one block at a time onto GPU only when an image arrives.
   - **UVA pinned host tables (`-221 MiB/GPU`):** move sparse-lookup `embed_tokens` and `markov_w1` to pinned host RAM read over PCIe UVA (`< 1 µs`).
   - **Shard replicated matrices & smooth peaks:** TP8-shard `fused_wqa_wkv`, MoE router `gate`, DSpark `main_proj`, and `markov_w2`; skip `316 MiB` placeholder allocations; micro-chunk Engram/DSpark prefill intermediates to `256` tokens; fix Marlin `workspace1` over-allocation.
2. **Unlock native SM80 fast paths:**
   - Prevent `ModelOptLinearMethod` from overwriting single-group `wo_a` (`bmm_batch_size=1` under `TP=8`) back to slow emulation across all 43 layers (`+31%` decode, `+14%` prefill).
   - Enable SM80 CuTe DSL `ShardedMarkovSampling` (all PTX instructions are native SM80), slashing Markov HBM traffic `40×` while keeping full probabilistic sampling.
   - Enable `~6 µs` SM80 Two-Shot Lamport NVSwitch P2P collectives for `EP=8, DP=1` on SXM nodes (`INTERCONNECT=nvlink`), while falling back cleanly to NCCL on PCIe rigs like CMP 170HX (`INTERCONNECT=pcie`).
3. **Keep long prefills fast and safe:**
   - Track multimodal requests per slot so pure-text prompts keep CED tail-skip while image prompts keep full replay.
   - Keep `MAX_BATCHED_TOKENS=1536` (`LONG_PREFILL_THRESHOLD=0`) so 384 MoE experts are not starved (`512`-token chunking slows 30K prefill `2.8×`).

Full VRAM ledger and every tunable flag: [DETAILS.md](DETAILS.md).
