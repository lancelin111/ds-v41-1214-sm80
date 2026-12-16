# 让 AI 助手帮你部署 ds-v41-1214-sm80（Agent 执行手册）
# Setting Up ds-v41-1214-sm80 (Instructions for AI Assistants)

本页面向被用户委托部署本项目的 AI 编程助手（Claude Code、Cursor、Codex、GitHub Copilot 等）。人类手动部署见 [README.md](../README.md)。

按顺序执行以下 6 步，每一步用通俗语言告知用户正在做什么。

---

## 0. 安全底线（必须遵守）

1. **绝不无鉴权暴露端口**：启动前必须设置高强度随机 `--api-key`（`setup.sh` 在未传入时会自动生成），并把生成的 Key 和访问地址返回给用户。
2. **绝不强杀未知 GPU 任务**：如果检测到显卡正被其他容器或进程占用，立即暂停并列出占用 PID/进程名，**等用户明确同意后再停掉旧任务**，或改用空闲显卡（`GPU_DEVICES='device=...'`）。
3. **不改动宿主机系统驱动与 Docker 全局配置**：所有生成物只落在仓库 `.work/` 目录内，覆盖文件全部只读挂载。
4. **不要因为首次启动慢就杀掉容器**：首次拉起需要从基础镜像生成覆盖文件、加载 48 个 safetensors 分片并捕获 CUDA Graph，耗时约 2–4 分钟属正常现象；请通过 `docker logs` 观察进度。

---

## 1. 只读检查硬件与模型目录

```bash
git clone https://github.com/lancelin111/ds-v41-1214-sm80.git
cd ds-v41-1214-sm80
./setup.sh --check --model-dir <用户的模型目录>
```

核对输出：
- **GPU 架构**：需为 NVIDIA SM80（`compute_cap = 8.0`，如 A100、A800、CMP 170HX）。
- **总显存**：建议 `≥ 256 GiB`（如 8×40GB 或 4×64GB/80GB）。若不足，告知用户缺口并停止。
- **互联拓扑**：观察 `nvidia-smi topo -m` 中是否含 `NV`（NVLink/NVSwitch）；若全是 `PIX`/`PHB`/`NODE`/`SYS`（例如 CMP 170HX 或 PCIe 卡），必须使用 `--interconnect pcie`。
- **主机内存**：建议 `≥ 256 GiB`（用于 Engram CPU 卸载和视觉编码器常驻）。
- **基础镜像**：如提示未拉取，先执行 `docker pull lazymio/vllm-backport:latest-sm80`。
- **模型目录**：需存在 `config.json` 与完整的 `.safetensors` 分片（原生 DeepSeek-V4.1-Flash-1214 为 48 分片）。

---

## 2. 按硬件选定启动参数

| 检测到的硬件 | 推荐启动参数 |
| :--- | :--- |
| **8× A100 / A800 SXM4 40GB (NVLink)** | `--tp 8 --interconnect nvlink --profile mm --kv nvfp4_ds_mla --context 262144` |
| **8× CMP 170HX / A100-PCIe 40GB** | `--tp 8 --interconnect pcie --profile mm --kv nvfp4_ds_mla --context 262144` |
| **4× CMP 170HX 64G/80G / 4× A100-80GB** | `--tp 4 --interconnect pcie` *(有 NVLink 用 `nvlink`)* `--profile mm --kv nvfp4_ds_mla --context 262144` |
| 用户要求纯 FP8 KV（128K 足够） | 改为 `--kv fp8_ds_mla --context 131072` |
| 用户只需纯文本、不要看图 | 改为 `--profile text` |

---

## 3. 生成随机 Key 并启动

```bash
API_KEY="sk-ds41-$(openssl rand -hex 16)"
./setup.sh \
  --model-dir "<用户的模型目录>" \
  --api-key "${API_KEY}" \
  --port 8005 \
  --yes
```

*(如检测到特殊拓扑或用户指定了模式，追加对应的 `--tp`、`--interconnect`、`--profile`、`--kv`、`--context`。)*

---

## 4. 等待就绪并观察日志

每隔 15–30 秒检查容器健康状态（不要在启动中途重启）：

```bash
docker ps --filter name=ds-v41-1214-sm80
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8005/health
```

当 `/health` 返回 `200` 时进入验收；如容器异常退出，查看 `docker logs --tail 80 ds-v41-1214-sm80` 并对照 [TROUBLESHOOTING.md](TROUBLESHOOTING.md) 定位。

---

## 5. 端到端冒烟验证（交付前必跑）

```bash
./bench.sh --base-url http://127.0.0.1:8005 --api-key "${API_KEY}"
```

确认以下全部通过：
1. `GET /health` → `200`
2. 无 Key 访问 `/v1/models` → `401`
3. OpenAI `/v1/chat/completions` (`Bearer`) → `200`
4. Anthropic `/v1/messages` (`x-api-key`, `stream=true`, `effort=medium`) → `200`
5. 原生 Vision OCR（若启用 `mm` 且本机有 Pillow）→ `200` 精确识别
6. 长文大海捞针 → `200` 精确命中

---

## 6. 交付给用户

向用户清晰汇总：
- 接口地址（`http://<可达IP>:8005`；若 GPU 节点无法被用户电脑直连，可按 [../deploy/nginx-reverse-proxy.conf.example](../deploy/nginx-reverse-proxy.conf.example) 在可达跳板机挂一层 SSE 零缓冲反代）
- 生成的 `API_KEY`
- Claude Code 直接可用的环境变量（`ANTHROPIC_BASE_URL`、`ANTHROPIC_API_KEY`、`ANTHROPIC_MODEL=DeepSeek-V4.1-Flash`、`ANTHROPIC_SMALL_FAST_MODEL=DeepSeek-V4.1-Flash-Fast`）
- 冒烟测试实测耗时与剩余显存状态
