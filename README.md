<h1 align="center">ds-v41-1214-sm80</h1>

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <b>在 SM80 老显卡上满血运行 DeepSeek-V4.1-Flash-1214</b><br/>
  NVIDIA A100 / A800 / CMP 170HX · 256K 上下文 · 原生看图 · Claude Code 免代理直连 · Apache-2.0
</p>

**ds-v41-1214-sm80** 让手头有 **A100-40GB、A800 或 CMP 170HX** 等 NVIDIA SM80 显卡的机器，也能不降精度、不阉割功能地跑起 **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai)**：保留原生 MXFP4+MXFP8 权重、原生视觉看图、DSpark 投机加速和 256K 超长上下文，直接给 Claude Code、Cursor、Codex 或你自己的应用提供 OpenAI 与 Anthropic 双协议接口。

## 速度有多快？

以下是在 **8× A100-SXM4-40GB（NVSwitch）** 上全量开齐原生看图 + DSpark 投机加速 + 256K 上下文（可用 KV 池 `341,420 tokens`）的实测结果：

- **写回答：** 模型往外吐字的速度。日常阅读大概每秒 15–20 个 token，写代码刷屏能到近 500 个 token/s。
- **读提示：** 从零读入一整份超长代码库或文档的速度（未命中缓存的冷启动实测）。

| 场景 | 单人写回答 (`C=1`) | 4 人同时写回答 (`C=4` 总计) | 说明 |
| :--- | ---: | ---: | :--- |
| **写代码** | **481.6 tokens/s** *(峰值 487)* | **1,271.9 tokens/s** | `T=0.0`，整模块生成 |
| **输出大段 JSON** | **443.2 tokens/s** | **1,244.9 tokens/s** | `T=0.0`，结构化数据 |
| **中文深度思考** | **215.9 tokens/s** *(峰值 228)* | **596.9 tokens/s** | `T=0.6`，完整 `<think>` + 概率采样 |
| **长文/散文写作** | **189.4 tokens/s** | **491.4 tokens/s** | `T=0.6`，高随机度文本 |

- **读提示（冷启动，0 缓存）：** 读入 `122K` 耗时 **`12.3 秒`（8,841 tokens/s）**；读入 `182K` 耗时 **`21.1 秒`（8,651 tokens/s）**，大海捞针精确命中。多轮对话命中前缀缓存后只需几百毫秒。
- **看图片（原生 OCR）：** 单张图片约 **`0.40 秒`**，平时纯文本聊天不占显存、不掉速。

完整测试条件、各档位与显存记录见 [docs/DETAILS.md](docs/DETAILS.md#实测数据与口径)。

## 你需要什么

| | |
| :--- | :--- |
| **显卡** | NVIDIA **SM80** 显卡，总显存建议 **256–320 GB 及以上**。例如 **8× A100 / A800 40GB**、**8× CMP 170HX 40G+** 或 **4× CMP 170HX 64G/80G**、**4× A100 80GB**。 |
| **内存** | 建议 **256 GB 或以上**（用来存放 Engram 词表、待命的视觉编码器和锁页查表）。 |
| **系统与环境** | Linux x86_64、NVIDIA 驱动 **535 及以上**、Docker + NVIDIA Container Toolkit。 |
| **模型文件** | 本机下载好的 **DeepSeek-V4.1-Flash-1214** 原生 48 分片权重目录（不需二次量化）。 |

不同显卡（NVSwitch vs PCIe、A100 vs CMP 170HX 4 卡/8 卡）的详细说明与差异见 [docs/HARDWARE.md](docs/HARDWARE.md)。

## 安装与启动

### 让你的 AI 帮你装

如果你在用 AI 编程助手（Claude Code、Cursor、Codex 等），直接把下面这句话发给它：

```text
帮我在这台服务器上部署 ds-v41-1214-sm80：https://github.com/lancelin111/ds-v41-1214-sm80 —— 按仓库里的 docs/AI_SETUP.md 一步步检查显卡并启动。
```

AI 会先只读检查显卡型号、显存、NVLink/PCIe 拓扑和模型目录，自动选好最稳的参数、生成随机 API Key、拉起服务并跑完冒烟测试再把连接方式交给你。

### 或者自己动手

先拉取公开的 SM80 基础镜像（本仓库不分发臃肿的私有镜像）：

```bash
docker pull lazymio/vllm-backport:latest-sm80
git clone https://github.com/lancelin111/ds-v41-1214-sm80.git
cd ds-v41-1214-sm80
```

先做一次硬件预检，确认显卡和模型分片都没问题：

```bash
./setup.sh --check --model-dir /models/DeepSeek-V4.1-Flash-1214
```

然后一条命令启动（自动识别 4 卡/8 卡、自动识别 NVLink 或 CMP 170HX PCIe，一路回车就是推荐配置）：

```bash
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214
```

想跳过交互直接按默认拉起，加 `--yes` 即可：

```bash
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214 --api-key "sk-your-key" --yes
```

> **第一次启动会需要几分钟：** 程序会先从基础镜像自动生成并校验只读覆盖文件，再把模型加载进显存并编译 CUDA Graph。之后重启会快很多。

用完想停机，运行 `bash scripts/stop.sh`。验证服务是否健康并跑测速：

```bash
./bench.sh --base-url http://127.0.0.1:8005 --api-key "sk-your-key"         # 快速冒烟（鉴权/流式/看图/大海捞针）
./bench.sh --full --base-url http://127.0.0.1:8005 --api-key "sk-your-key"  # 完整 C=1/C=4 + 122K 压测
```

Docker Compose 部署与跨网段 Nginx SSE 反代模板见 [deploy/](deploy/)。

## 该选哪种模式？

默认启动即最推荐的 **多模态 256K 模式**。如果有特殊偏好，启动时换个参数即可：

| 你的需求 | 启动参数 | 说明 |
| :--- | :--- | :--- |
| **日常编码 + 看图（推荐默认）** | *(默认即可)* | 256K 上下文（`341K` KV 池），支持贴图识图，4 路并发 |
| **纯文本、不要看图** | `--profile text` | 不加载视觉模块，显存余量更大 |
| **追求 FP8 无损 KV Cache** | `--kv fp8_ds_mla --context 131072` | 128K 上下文，KV 也不做 4-bit 压缩 |
| **CMP 170HX / 无 NVLink 的 PCIe 卡** | `--interconnect pcie --tp 4` *(或 `8`)* | `./setup.sh` 默认也会自动识别，安全走标准 NCCL 通信 |

## 使用方法

服务默认监听 `8005` 端口，**同一个地址和同一把 API Key** 同时支持 OpenAI 与 Anthropic 协议：

- **直连 Claude Code（免任何第三方转换器）：**
  ```bash
  export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
  export ANTHROPIC_API_KEY="sk-your-key"
  export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
  export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
  export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
  claude
  ```
  - **`DeepSeek-V4.1-Flash`**（别名 `claude-opus-4-6`、`claude-sonnet-4-6`）：完整深度思考，适合改代码、查 Bug、做设计。
  - **`DeepSeek-V4.1-Flash-Fast`**（别名 `claude-haiku-4-5-20251001`）：共享同一份权重和 KV 池（**0 额外显存**），自动跳过冗长 `<think>`，专门给 Claude Code 并行扫仓库、读文件，响应飞快。
- **OpenAI 兼容应用（Cursor / Cline / 自研代码）：** Base URL 填 `http://127.0.0.1:8005/v1`，鉴权头用 `Authorization: Bearer <key>`。
- **思考强度：** 原生支持 `minimal`、`low`、`medium`、`high`、`xhigh`、`max`，Claude Code 默认的 `medium` 直接可用不报 400。
- **跨网段访问：** 如果 GPU 机器不在办公网段，把 [deploy/nginx-reverse-proxy.conf.example](deploy/nginx-reverse-proxy.conf.example) 放到有公网/办公网出口的跳板机上中转即可（已关闭缓冲、支持 256 MB 贴图与长流式超时）。

## 出问题了？

- **启动提示 GPU 被占用：** 启动脚本默认保护正在跑任务的其他容器/进程；先停掉旧服务，或者用 `GPU_DEVICES='device=0,1,2,3'` 指定空闲卡。
- **CMP 170HX / PCIe 机器卡在通信或报错：** 确认启动时使用了 `--interconnect pcie`（关闭 NVSwitch P2P 直连）。
- **第一次启动等了两三分钟没响应：** 正常现象。执行 `docker logs -f ds-v41-1214-sm80` 可以实时看到权重加载与 CUDA Graph 编译进度。
- **长上下文输入报错超过长度：** 默认开到 256K；若选了 `fp8_ds_mla` 请配合 `--context 131072`。

更多报错与解决办法见 [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)。

## 它是怎么工作的？

DeepSeek-V4.1-Flash-1214 原本面向 80GB–192GB 显存的新一代服务器。要在每张只有 40GB 的 SM80 卡上既装得下、又跑得快，核心思路和整理一个小工作台一样——**只把每一步高频要用的核心放在紧巴巴的显存里，其余按需协作**：

```mermaid
flowchart LR
    subgraph RAM["主机内存 (台面外的储藏柜)"]
        ENG["Engram 知识表"]
        VIT["视觉编码器 (平时待命)"]
        UVA["低频查表 (词表 / 草稿表)"]
    end

    subgraph GPU["8x SM80 显存 (紧巴巴的核心工作台)"]
        W["单份紧致权重 (不存双份)"]
        DEC["写回答: 直接算 FP8 + 分片投机猜词"]
        PRE["读提示: 现场极速解包给 Tensor Core"]
        VBLK["看图临时区 (每次仅搬 24 MB)"]
        KV["256K 对话记忆池 (341K KV)"]
    end

    VIT -. "有图才逐块搬上卡" .-> VBLK
    UVA -- "PCIe 直接按行查" --> W
    ENG --> W
    W --> DEC
    W --> PRE
    DEC <--> KV
    PRE --> KV
```

- **一份权重两用，不再存双份：** 默认方式为了迁就老显卡，会在显存里同时存一份 FP8（写回答用）和一份 BF16（读提示用）。我们只留一份紧致 FP8：写回答直接算，读提示现场极速位运算解包、算完即释放，一下腾出 `~2.4 GB/卡`。
- **平时不看图，就不占显存：** 视觉编码器平时躺在主机内存里；真发图片进来时，每次只搬一个 `24 MB` 的小块上卡算完就撤。纯文本对话 0 显存占用、0 速度损失。
- **先猜，再检查（DSpark `K=5`）：** 内置小草稿头每步先猜后面 5 个词，主模型一次并行验收，**答案和分布与原版完全一致**。我们为 SM80 解锁了分片马尔可夫采样与单组输出投影的高速路径，并把 8 卡重复存放的辅助矩阵切开共享，让 A100 的带宽和 600 GB/s NVSwitch 真正跑满。

想看“大白话 + 技术术语”的双层原理讲解，读 [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)；想查完整显存账本和所有开关参数，读 [docs/DETAILS.md](docs/DETAILS.md)。

## 致谢与许可证

- 模型：[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai)（DeepSeek-AI），模型权重不包含在本仓库内，请遵守其原始许可。
- 推理底座：[vLLM](https://github.com/vllm-project/vllm) 与 [`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport)。
- 本仓库脚本与文档以 [Apache-2.0](LICENSE) 许可证开源。
