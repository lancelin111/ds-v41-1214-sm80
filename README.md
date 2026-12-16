<h1 align="center">ds-v41-1214-sm80</h1>

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/lancelin111/ds-v41-1214-sm80/actions/workflows/ci.yml"><img src="https://github.com/lancelin111/ds-v41-1214-sm80/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-blue" alt="Model">
  <img src="https://img.shields.io/badge/Arch-SM80%20(A100%20%2F%20A800%20%2F%20CMP%20170HX)-76B900" alt="SM80">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="License"></a>
</p>

<p align="center">
  <b>在 SM80 老显卡上满血运行 DeepSeek-V4.1-Flash-1214</b><br/>
  NVIDIA A100 / A800 / CMP 170HX · 256K 上下文 · 原生看图 · Claude Code 免代理直连
</p>

<p align="center">
  <img src="docs/media/benchmark-overview.png" width="900" alt="DeepSeek-V4.1-Flash-1214 在 8×A100-40GB 上的实测吞吐与显存回收总览">
</p>

**ds-v41-1214-sm80** 让手头有 **A100-40GB、A800 或 CMP 170HX** 等 NVIDIA SM80 显卡的机器，也能不降精度、不阉割功能地跑起 **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai)**：保留原生 MXFP4+MXFP8 权重、原生视觉看图、DSpark 投机加速和 256K 超长上下文，直接给 Claude Code、Cursor、Codex 或你自己的应用提供 OpenAI 与 Anthropic 双协议接口。

## 速度有多快？

以下是在 **8× A100-SXM4-40GB（NVSwitch）** 上全量开齐原生看图 + DSpark `K=5` 完整概率投机加速 + 256K 上下文（可用物理 KV 池 `341,420 tokens`）的现场实测结果：

- **写回答：** 模型往外吐字的速度。日常阅读大概每秒 15–20 个 token，写代码刷屏能到近 500 个 token/s。
- **读提示：** 从零读入一整份超长代码库或文档的速度（严格校验 `cached=0` 冷启动）。

| 场景 | 单人写回答 (`C=1`) | 4 人同时写回答 (`C=4` 总计) | DSpark 平均命中长度 |
| :--- | ---: | ---: | ---: |
| **写代码 (`T=0.0`)** | **481.3 tokens/s** *(峰值 485.8)* | **1,285.3 tokens/s** | `5.22 tokens/步` |
| **输出大段 JSON (`T=0.0`)** | **444.7 tokens/s** *(峰值 459.9)* | **1,244.0 tokens/s** | `5.04–5.15 tokens/步` |
| **中文深度思考 (`T=0.6`)** | **208.1 tokens/s** *(峰值 243.6)* | **563.2 tokens/s** | `2.23–2.28 tokens/步` |
| **长文/散文写作 (`T=0.6`)** | **185.7 tokens/s** | **506.0 tokens/s** | `1.99–2.00 tokens/步` |

- **读提示（冷启动，0 缓存）：** `62K` 耗时 **`6.8 秒`（7,957 tokens/s）**；`122K` 耗时 **`12.4 秒`（8,796 tokens/s）**；`182K` 耗时 **`21.1 秒`（8,651 tokens/s）** 且大海捞针精确命中。多轮对话命中前缀缓存后只需几百毫秒。
- **看图片（原生 OCR）：** 单张图片 **`0.37 秒`**，平时纯文本聊天不占显存、不掉速。

<p align="center">
  <img src="docs/media/live-benchmark-terminal.png" width="900" alt="端到端冒烟测试与多场景实时跑分终端输出截图"><br/>
  <sub>实测终端完整输出：鉴权校验、Anthropic SSE (<code>effort=medium</code>)、原生 Vision OCR、84K 大海捞针、4 场景 <code>C=1/C=4</code> 解码与冷预填（<code>preemptions: 0.0</code>）</sub>
</p>

完整测试口径与显存记录见 [docs/DETAILS.md](docs/DETAILS.md#实测数据与口径)。

## 你需要什么

| | |
| :--- | :--- |
| **显卡** | NVIDIA **SM80** 显卡，总显存建议 **256–320 GB 及以上**。例如 **8× A100 / A800 40GB**、**8× CMP 170HX 40G+** 或 **4× CMP 170HX 64G/80G**、**4× A100 80GB**。 |
| **内存** | 建议 **256 GB 或以上**（用来存放 Engram 词表、待命的视觉编码器和锁页查表）。 |
| **系统与环境** | Linux x86_64、NVIDIA 驱动 **535 及以上**、Docker + NVIDIA Container Toolkit、Python 3.10+。 |
| **模型文件** | 本机下载好的 **DeepSeek-V4.1-Flash-1214** 原生 48 分片权重目录（不需二次量化）。 |

不同显卡（NVSwitch vs PCIe、A100 vs CMP 170HX 4 卡/8 卡）的差异与调优见 [docs/HARDWARE.md](docs/HARDWARE.md)。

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

先做一次硬件预检（或者使用零依赖 Python CLI `python3 -m ds_sm80 doctor --json`）：

```bash
./setup.sh --check --model-dir /models/DeepSeek-V4.1-Flash-1214
```

然后一条命令启动（自动识别 4 卡/8 卡、自动识别 NVLink 或 CMP 170HX PCIe，一路回车就是推荐配置）：

```bash
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214
```

想先预览完整的 `docker run` 命令而不实际启动，或跳过交互直接拉起：

```bash
python3 -m ds_sm80 serve --model-dir /models/DeepSeek-V4.1-Flash-1214 --dry-run
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214 --api-key "sk-your-key" --yes
```

> **第一次启动会需要 2–4 分钟：** 程序会从基础镜像自动生成并校验只读覆盖文件，再把模型加载进显存并编译 CUDA Graph。之后重启会快很多。

日常运维、查实时指标（KV 占用、DSpark 命中率、缓存命中率）与跑分：

```bash
python3 -m ds_sm80 status --base-url http://127.0.0.1:8005 --api-key "sk-your-key"
./bench.sh --base-url http://127.0.0.1:8005 --api-key "sk-your-key"        # 快速冒烟
./bench.sh --full --base-url http://127.0.0.1:8005 --api-key "sk-your-key" # 完整压测
bash scripts/stop.sh                                                       # 优雅停机
```

Docker Compose 与跨网段 Nginx SSE 零缓冲反代模板见 [deploy/](deploy/)。

## 该选哪种模式？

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
- **跨网段访问：** 如 GPU 机器不在办公网段，套用 [deploy/nginx-reverse-proxy.conf.example](deploy/nginx-reverse-proxy.conf.example) 在跳板机中转即可（关闭 SSE 缓冲、放行 256 MB 贴图与长超时）。

## 代码结构与核心模块

整个项目采用纯 Python 标准库（零第三方运行依赖）分域组织，每个底层改造都可独立审阅与单元测试：

```text
ds-v41-1214-sm80/
├── ds_sm80/                       # 核心控制面、算子与分域覆盖包（支持 python3 -m ds_sm80）
│   ├── kernels/
│   │   └── mxfp8_unpack.py        # SM80 单遍合并访存位运算 Triton 反量化核 + 0-ULP 数学参考实现
│   ├── patches/
│   │   ├── memory.py              # 显存治理：单份 MXFP8、24MB 流式视觉、UVA 查表、微切块与工作区修正
│   │   ├── ampere_kernels.py      # SM80 快路径：wo_a 融合 GEMV、EP8 Lamport P2P、纯文本 CED 剪枝
│   │   ├── dspark_spec.py         # 投机解码：DSpark 去占位、TP8 main_proj、SM80 ShardedMarkovSampling
│   │   ├── protocol.py            # 协议层：双鉴权头、minimal/medium 思考档位、-Fast 零显存路由
│   │   └── registry.py            # 声明式覆盖注册表、py_compile 语法校验与 SHA256 清单
│   ├── topology.py                # GPU / NVLink / PCIe (CMP 170HX) 拓扑探测与准入推荐引擎
│   ├── profiles.py                # 声明式运行档位与确定性 Docker/vLLM 命令生成器
│   └── cli.py                     # 统一 CLI（doctor / build-overlays / list-overlays / serve / status / stop）
├── tests/                         # 20 项自动化单测（256 全码表 0-ULP 精度、覆盖编译、170HX/A100 拓扑、协议）
├── benchmarks/                    # 端到端冒烟与多场景 C=1/C=4 + 冷预填压测套件
├── deploy/                        # Docker Compose、SSE 零缓冲 Nginx 反代与 Claude Code 配置模板
├── docs/                          # 分层文档（AI_SETUP / HOW_IT_WORKS / HARDWARE / DETAILS / TROUBLESHOOTING）
├── setup.sh / bench.sh            # 根目录友好入口
└── scripts/                       # 底层 launcher、预检与停机脚本
```

本地跑一遍全套单元测试（无需 GPU）：

```bash
pip install -e ".[dev]"
pytest -v
```

## 它是怎么工作的？

想看“大白话 + 技术术语”的双层原理讲解，读 [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)；想查完整 40GB 显存账本与全部可调开关，读 [docs/DETAILS.md](docs/DETAILS.md)；遇到启动或 CMP 170HX 排错，读 [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)。

## 致谢与许可证

- 模型：[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai)（DeepSeek-AI），模型权重不包含在本仓库内，请遵守其原始许可。
- 推理底座：[vLLM](https://github.com/vllm-project/vllm) 与 [`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport)。
- 本仓库代码与文档以 [Apache-2.0](LICENSE) 许可证开源。
