# island-agent — 无状态 NPC 生成服务

> 公开框架版说明：本 README 沿用游戏仓库内的原文，其中提到的 Godot 侧文件（如 `dialogue_facts.gd`、`ai_client.gd`、`start_game.bat`）不在本公开仓库中；Godot 接入示例见 `examples/godot/agent_ws_client.gd`，规则层可运行示例见 `examples/rule_layer_demo/`。

Godot 是世界的唯一写入者。本服务只把「渲染好的 prompt + 白名单 ID」变成**候选台词**，不读世界、不写世界、不裁定事实。所有返回值仍须经 Godot 侧 `dialogue_facts.resolve()` / `ai_client.validate()` / `world.revision()` 校验才生效。

**这是 NPC 对话的唯一通道。** 2026-11-20 起 Godot 侧已删除直连 LLM 的 HTTP 实现
（`AiClient` 不再持有 endpoint/model/api_key，本地引擎、Spark SSH 隧道、OneJev 复核一并移除）。
端点、模型名与密钥只存在于本服务进程的 `.env`；游戏侧只有 WebSocket 客户端。

## 环境

- Python `3.12.11`（`.python-version` 已锁定）
- 全部核心依赖用 `==` 精确锁定，`uv.lock` 再锁传递依赖（109 包）
- 安装/运行一律 `uv sync --frozen --no-dev` / `uv run --frozen ...`，禁止裸 `uv lock --upgrade`

## 启动

**快捷方式**：直接跑仓库根的 `start_game.bat`。当根 `.env` 里 `ISLAND_AGENT_WS=1` 且 8092 端口空闲时，
启动脚本会先在一个独立窗口运行 `services/agent/start_agent_service.bat`，再启动 Godot。
两个窗口分别显示游戏日志与服务端 `[boot]/[ws]/[LLM]` 日志；服务端日志同时落盘到
`<仓库根>/logs/agent-server.log`。

也可以手动单独启动服务：

```bash
cd services/agent
uv sync --frozen --no-dev
uv run --frozen python -m island_agent.main
```

服务进程会在启动时读取仓库根 `.env` 补齐**未设置**的环境变量（真实环境变量优先），
因此不必在命令行重复粘贴 `ISLAND_AI_ENDPOINT` / `ISLAND_AI_KEY`。

```bash
# 想强制离线时，显式设置（.env 里的 endpoint 会被真实环境变量覆盖为空）
ISLAND_AGENT_OFFLINE=1 uv run --frozen python -m island_agent.main
```

默认监听 `127.0.0.1:8092`。环境变量见 `core/settings.py`，常用几项：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `ISLAND_AI_ENDPOINT` | 空 | OpenAI 兼容地址；`.../v1` 和完整的 `.../v1/chat/completions` 都接受，尾部 `/chat/completions` 会被剥掉，避免 SDK 拼成两层 |
| `ISLAND_AI_MODEL` / `ISLAND_AI_KEY` | `deepseek-chat` / 空 | 模型名与密钥，只在服务进程内 |
| `ISLAND_AI_MAX_TOKENS` | `512` | 输出上限，非法值回落 512，低于 256 夹到 256 |
| `ISLAND_AI_THINKING` | `auto` | `auto`/`off` 关闭思考、`on` 打开；只对 `qwen3*` / `qwq*` 下发 `enable_thinking`，其它模型不带该字段 |
| `ISLAND_AGENT_LOG_LLM_IO` | `1` | `1` 把提示词、玩家原话与原始补全写入日志，`0` 只记元数据 |
| `ISLAND_AGENT_OFFLINE` / `_MODE` | 自动 / `valid_reply` | 无 endpoint 时自动离线；测试模式见下 |

端点、模型名与 token 都不在 Godot 侧，换模型只改 `.env` 并重启服务。

## 与 Godot 联调（务必两端对齐）

服务端跑起来 ≠ 游戏在用。 Godot 侧需显式打开 WS 客户端，否则一律 `source=rules`：

1. 在仓库根 `.env`（由 `scripts/run-game.ps1` 注入 Godot 进程）设：
   ```
   ISLAND_AGENT_WS=1
   ISLAND_AGENT_HOST=127.0.0.1
   ISLAND_AGENT_PORT=8092
   ISLAND_AGENT_TOKEN=local-npc-lab
   ```
   `ISLAND_AGENT_WS=1` 时 `main.gd` 才实例化 `AgentWsClient` 并 `set_ws_client()`；
   连不上会自动回退规则，不阻塞游戏。完整样例见根 `.env.example`。
2. 服务端的 token 必须与 `ISLAND_AGENT_TOKEN` 一致（`core/settings.py` 的 token 配置）。
3. 启动服务后看游戏终端日志：`source=model` 表示 WS 生成链路通了；
   若仍是 `source=rules`，检查上面 1、2 与 `/health`。
4. 真实 LLM 由**服务端**的 `ISLAND_AI_ENDPOINT` 决定；没配就是离线模型，
   终端也会有 `source=model`（离线模型同样走 WS），只是不产生真实请求。
   要确认真在调 LLM，看服务端日志的出站请求，而非只看游戏的 `source` 字段。

**排查 `source=rules` 且终端没有任何 `[AgentWS]` 日志**：说明 Godot 侧压根没建 WS 客户端——
99% 是实际加载的 `.env`（仓库根）缺 `ISLAND_AGENT_WS=1`。注意 `.env.example` 只是模板，
启动脚本读的是 `.env`。另外存档里的 `mode=rules` 曾会覆盖环境变量；现在
`ISLAND_AGENT_WS=1` 作为显式启动指令会忽略存档的 AI 模式（`_ws_forced`）。

> Godot 的 `--headless` 模式下 `WebSocketPeer` 会停在 CONNECTING、连不上服务，
> 无法用无界面运行验证 WS；请用有界面的正常启动方式（bat / `run-game.ps1`）联调。

## 传输协议

- `WS /agent/ws` — 一条长连接承载 `submit` / `cancel` / `ping`
  - 鉴权两条路：浏览器用 `Sec-WebSocket-Protocol: island-agent, <token>`；Godot 的 `WebSocketPeer` 无法设子协议，改用首帧 `{"type":"auth","token":...}`
  - 消息：`accepted` → `result`（或 `error`），`ping` → `pong`
  - `request_id` 幂等；断线取消所有在途任务
  - `submit` 信封带 `mode="dialogue" | "plan"`。plan 额外带 `goal_ids` / `places` / `actions` / `max_steps` / `max_tokens`，服务端据此拼计划 schema；两种模式的字段名两边必须同时改（`TurnRequest` 是 `extra="forbid"`）
- `POST /agent/turn` — WS 不可达时的非流式降级
- `POST /agent/memory` / `/agent/memory/recall` — 记忆树写入与关键词召回（派生索引用途）
- `GET /health` — 含 `world_owner: godot`

## 生成核心

- `core/factory.py` — 导出 `NPC_TURN_SCHEMA`，装配 AgentScope 2.0.7 模型；`normalize_base_url()` 归一化端点，`thinking_kwargs()` 按模型家族决定是否下发 `enable_thinking`
- `core/schemas.py` — `TurnRequest` / `TurnResult` 与 `ALLOWED_INTENTS`（8 个：`chat/answer/praise/warn/ask_help/trade/refuse/idle`，与 Godot `NpcRegistry.INTENTS` 由契约测试锁死）；`plan_schema()` 用请求带来的枚举拼计划 schema，只回 `{goal, steps}`
- `core/turns.py::TurnService` — 调 `model.generate_structured_output()`（内建 forced→auto→no_think→none 四级降级），按 mode 分流后做字段白名单 / intent 白名单 / 事件引用校验；plan 只查形状与类型，地点、地块与 revision 仍由 Godot 的 `NpcPlanner.validate` 复核。plan 的 token 预算按请求覆盖（`max_completion_tokens`，默认对话不抬高）
- `core/offline_model.py` — 四种测试模式：`valid_reply`（默认）与 `invalid_json` / `wrong_intent` / `timeout`；离线也能按 schema 造出合法的对话与两步计划

**格式合法 ≠ 内容真实。** schema 保证 JSON 形状，白名单才保证不编造——两者缺一不可。

### 终端 + 轮转文件日志（已脱敏）

日志方案参考 `bigfish-preflight-public/core/log/logger.py`，由 `core/obs.py::ServiceLog` 在进程启动时安装：
- 终端 `stderr` 一个 sink，手动 bat 启动时直接可见；
- 同时写 `agent-server.log`，按天轮转、保留 30 天；
- 错误走结构化 allowlist 事件（`request_failed` / `agent_model_error` / `agent_model_timeout` / `agent_output_rejected`），未知字段直接丢弃；
- 日志目录由 `ISLAND_AGENT_LOG_DIR` 指定，默认在仓库根目录 `logs/`（`ai-island-life/logs/agent-server.log`）；相对路径按服务进程工作目录解析。

启动与每次生成都会打印：

```
[boot]     log_dir=... | listening=... | world_owner=godot | model=... | endpoint=<主机名/路径>
[ws]       connected / auth ok / auth rejected / accepted / result / generation failed
[LLM]      model ready | model / max_tokens / thinking=on|off|unsupported / llm_io
[LLM]      request | rid / npc / mode / model / 候选数 / 已知事件数 / max_tokens / timeout
[LLM]      turn / in.system / in.user / in.player_text | rid / npc / 字符数 / 正文
[LLM]      out | 校验前的原始补全
[LLM]      rejected | 校验失败原因 + 被拒的原始 payload
[LLM]      reply / plan | rid / npc / source / intent 或 goal+steps / 字数 / 耗时
[LLM]      failed / fallback | rid / npc / 错误码 / err_type / status / 耗时
```

**LLM 输入输出默认落日志**（`ISLAND_AGENT_LOG_LLM_IO=1`）。2026-11-20 起 obs 的
「提示词永不记录」规则作废：提示词、玩家原话与原始补全都要能看到，否则
「日志说 source=model，实际内容是兜底」这种问题无从定位。单行化用 `\n` 转义，
每条正文截断到 6000 字符（系统提示 20000），设 `0` 可退回只记元数据。

`core/obs.py` 仍负责脱敏：**API Key、鉴权 token、Bearer、URL query/userinfo 一律不打印**；
endpoint 只显示主机名和最多两段路径。`ServiceLog.event()` 再过一层字段白名单与 `redact()`。
Godot 侧 `AgentWsClient` 打印 `[AgentWS] connect/auth/submit/result/error`，不含 token；
玩家原话与模型输出只在服务端日志里，游戏侧日志不复制。

## 记忆树（派生，非权威）

```
<npc_memory_root>/<world>/<npc>/
  state.json          run_epoch 游标 + salience 累计
  INDEX.md            有界索引（每次注入用）
  observations/*.jsonl 亲历/听闻流水（append-only）
  topics/*.md          主题节点
  reflections/r-*.md   反思节点（引用来源事件）
```

后台单写线程 fire-and-forget 落盘，按游戏 tick 的 salience 阈值生成反思节点；`run_epoch` 变化时旧事件直接丢弃。传闻（`via=hearsay`）永远标记 `unconfirmed`。无向量库，检索为关键词计数。

## 测试

```bash
uv run --frozen pytest -q
```

28 个测试覆盖：输出白名单与意图清单两侧一致、四级降级/失败分类、plan schema 与计划结果、
WS 消息序列与鉴权、记忆幂等/`run_epoch` 失效/传闻隔离/反思触发。

## 关键边界（不可越界）

1. Python 不持世界；不迁参考项目的 `WorldState`/`repository`/`saves`
2. 不自行决定送达对象、事件提交或存档
3. 记忆内容不能授权「我做过某事」的断言
4. WS 失败 → `POST /turn` → Godot `source=rules` 三档降级，世界不丢、玩法不断
