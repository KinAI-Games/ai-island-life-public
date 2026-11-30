# 本地模型部署参考（华硕 Ascent GX10 实测配置）

以下为参赛期间在 **华硕 Ascent GX10（NVIDIA GB10，128GB 统一内存）** 上的实际部署参数，供复现参考。任何 OpenAI 兼容后端（vLLM / llama.cpp / Ollama / SGLang）都可以接入生成服务。

## 主对话模型
- 引擎：`vLLM`
- 模型：`Qwen3.6-35B-A3B-NVFP4`
- 关键参数：`--enable-prefix-caching`、MTP 投机解码 `num_speculative_tokens=3`、`--enable-auto-tool-choice --tool-call-parser qwen3_xml`、`--max-num-seqs 4`，请求中关闭思考模式（`enable_thinking: false`）
- 显存占用：约 55.3 GiB

## 意图快通道模型
- 引擎：`llama-server`（llama.cpp）
- 模型：`Qwen3-4B-Instruct-2507-Q4_K_M`
- 关键参数：`--cache-reuse 256`
- 显存占用：约 3.23 GiB
- 实测（47 条中文口语样本，2026-11-28）：准确率 95.7%，P50 延迟 256 ms

## 接入生成服务

在仓库根 `.env` 中配置（变量含义见 `services/agent/island_agent/core/settings.py`）：

```ini
# 主对话：本地节点
ISLAND_LOCAL_AI_ENDPOINT=http://<your-node>:8000/v1
ISLAND_LOCAL_AI_MODEL=<served-model-name>
# 意图快通道：本地小模型
ISLAND_INTENT_LOCAL_ENDPOINT=http://<your-node>:8080/v1
ISLAND_INTENT_LOCAL_MODEL=<served-model-name>
# 可选：云端兜底（受每日额度保护）
ISLAND_AI_ENDPOINT=https://<provider>/v1/chat/completions
ISLAND_AI_MODEL=<model>
ISLAND_AI_KEY=<your-key>
```

裸地址会自动补全 `/v1`，并向 `/v1/models` 探测可用模型 ID。密钥只驻留服务进程内存，不写入日志。
