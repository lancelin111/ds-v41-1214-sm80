# 常见问题与排错手册
# Troubleshooting

返回主页：[简体中文 README](../README.md) · [English README](../README.en.md)

---

## 一、启动阶段

**提示 `[ABORT] GPUs are currently occupied by other compute processes`**
启动脚本默认检测 `nvidia-smi` 上是否已有运行中的 GPU 进程，防止误撞生产任务。
- 如果是重拉本服务，先执行 `bash scripts/stop.sh` 再启动；
- 如果只想用其中几张空闲卡（例如 4 卡 CMP 170HX / A100-80GB），传 `GPU_DEVICES='device=4,5,6,7' TP_SIZE=4` 启动。

**首次启动 2–4 分钟没看到 `/health` 返回 `200`**
首次启动需要完成三件事：① 提取并生成只读覆盖文件；② 加载 48 个 safetensors 权重分片；③ 捕获 Target 与 DSpark 的 CUDA Graph。用 `docker logs -f ds-v41-1214-sm80` 观察日志即可，不要中途强制重启。

**`build_patches.py` 报错 `Patch anchor ... not found`**
这说明本地拉取的 `lazymio/vllm-backport:latest-sm80` 镜像上游代码发生了较大变更导致锚点行不匹配。
- 请检查当前镜像 digest：`docker inspect --format='{{index .RepoDigests 0}}' lazymio/vllm-backport:latest-sm80`，并核对 `scripts/build_patches.py` 中报错对应的锚点名称。

**启动时在 `nvidia-smi -ac` / `-lgc` 锁频处无效果**
部分容器权限、云主机虚拟化或 CMP 170HX 固件不允许软件锁频。脚本已对此做容错处理不会中断启动，如不想尝试锁频可传 `TUNE_HOST=0`。

---

## 二、CMP 170HX / PCIe 无 NVLink 机器

**容器启动后卡在多卡初始化或报 NCCL / P2P / CUDA illegal memory access**
确认是否忘记切到 PCIe 互联模式：
```bash
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214 --interconnect pcie --tp 4 --yes
```
`--interconnect pcie` 会自动关闭依赖 NVSwitch P2P 的 Lamport AllReduce、列切分与 `ShardedMarkovSampling`，改走标准 NCCL。

**4× 64GB 卡上启动后 KV 容量偏小或 OOM**
- 检查是否有其他程序占了某张卡几 GB 显存；
- 如需更高安全余量，可先用 `--profile text` 验证，或确保 `--kv nvfp4_ds_mla` 与 `MAX_NUM_SEQS=4`。

---

## 三、运行时与长上下文

**超长请求或高并发时出现 OOM**
- 确认没有把 `DECODE_CG_SIZES` 或 `MAX_BATCHED_TOKENS` 调得过大（40GB 卡推荐保持 `MAX_BATCHED_TOKENS=1536`、`DECODE_CG_SIZES=[1,2,4]`、`MAX_NUM_SEQS=4`）；
- 如果切到了 `fp8_ds_mla`，请把 `--context` 设为 `131072`（40GB 卡上 FP8 KV 池约 170–190K，不足以撑起 256K）。

**长文本冷预填突然比基准慢很多**
检查是否误设了 `LONG_PREFILL_THRESHOLD=512` —— 384 专家 MoE 下 512 切块会慢 2.8 倍，请保持 `LONG_PREFILL_THRESHOLD=0`。

---

## 四、Claude Code 与跨网段访问

**Claude Code 返回 `401 Unauthorized`**
- 确认环境变量 `ANTHROPIC_API_KEY`（或 `~/.claude/settings.json` 中的 `ANTHROPIC_AUTH_TOKEN`）与启动时的 `API_KEY` 完全一致；
- 本服务同时支持 `x-api-key` 和 `Authorization: Bearer`。

**通过 Nginx 反代访问时，流式输出卡成一大段才蹦出来，或贴图报 `413 Request Entity Too Large`**
请核对 Nginx 配置是否包含：
- `proxy_buffering off;` 与 `proxy_request_buffering off;`（防止缓冲 SSE 流）
- `client_max_body_size 256m;`（放行高清 base64 截图与 256K 长提示词）
- `proxy_read_timeout 1800s;`（防止超长预填或深度思考断连）
可直接套用 [`deploy/nginx-reverse-proxy.conf.example`](../deploy/nginx-reverse-proxy.conf.example)。

---

<br/>

## English Quick Troubleshooting

- **GPU occupied abort:** stop running GPU jobs (`bash scripts/stop.sh`) or target spare GPUs via `GPU_DEVICES='device=...'`.
- **CMP 170HX / PCIe hang at collective init:** launch with `--interconnect pcie` (disables NVSwitch-only P2P paths and uses standard NCCL).
- **OOM with `fp8_ds_mla` on 40GB cards:** pair `--kv fp8_ds_mla` with `--context 131072` (256K requires `nvfp4_ds_mla` on 40GB cards).
- **Buffered SSE or HTTP 413 behind Nginx:** ensure `proxy_buffering off`, `proxy_request_buffering off`, `client_max_body_size 256m`, and `proxy_read_timeout 1800s` (see `deploy/nginx-reverse-proxy.conf.example`).
