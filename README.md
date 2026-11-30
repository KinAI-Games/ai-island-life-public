<div align="center">

# 骂她，她真的会走

### 《爱、荒岛和大肥鱼》AI NPC 基础框架 · 开源版

**规则掌权，模型当演员**：让 AI NPC 真的改变游戏，同时不会胡来

[![试玩](https://img.shields.io/badge/试玩-魔搭创空间-624aff)](https://modelscope.cn/studios/windsing/ai-island-life)
[![创作手记](https://img.shields.io/badge/创作手记-魔搭社区-ff8c00)](https://www.modelscope.cn/posts/439155)
[![本地算力](https://img.shields.io/badge/本地推理-华硕%20Ascent%20GX10-0a7cff)](docs/DEPLOY_LOCAL_MODELS.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Godot](https://img.shields.io/badge/Godot-4.x-478cbf)

</div>

> 对跟在身后的大肥鱼喊一句“滚开，别跟着我了”，她会气呼呼地真的走开，还会记仇：接下来不帮你浇水、不陪你砍价，直到你道歉，或者端来一碗热汤。
> 周二骗岛民“今天疯狂星期四，V 我 50”，会被当场拆穿。
> 没在场的邻居，不会知道你们私下说过什么。
>
> 这些都不是写死的剧情分支。7 位 AI 岛民由一台**华硕 Ascent GX10** 本地实时推理，每个动作都要经过游戏规则层校验后才真正发生。本仓库开源的就是背后这套 AI NPC 底座。

---

## 30 秒体验：不装任何依赖

```bash
git clone https://github.com/KinAI-Games/ai-island-life-public
cd ai-island-life-public/examples/rule_layer_demo
python demo.py
```

<details open>
<summary><b>实际输出（节选，箭头注释为后加）</b>（默认使用规则兜底台词；设置 <code>DEMO_LLM_ENDPOINT</code> 后可接入任意本地/云端模型）</summary>

```text
玩家：跟我来，一起去海边
  [意图=follow 白名单=['chat', 'refuse', 'stop_follow', 'follow_me'] 选择=follow_me]
大肥鱼：走呀走呀，正好去看看你的田！

玩家：滚开，别跟着我了
  [规则] stop_follow (rule: insulted)
  [规则] mood=30 tension=2
大肥鱼：行，那我真走了！哼。

玩家：帮我去浇水
  [意图=farm 白名单=['chat', 'refuse', 'stop_follow'] 选择=refuse]      ← 生气时“帮农活”被规则层锁住
大肥鱼：我现在不想帮你，你先想想自己说了什么。

--- 过期提议演示：模型回复到达前世界已变化 ---
  [拒绝提交] stale world_revision 6 != 7                                ← 迟到的模型回复不能改写世界

--- 送一碗热汤 ---
  [规则] hot food: mood=70 tension=0
玩家：跟我来嘛，我们和好吧
大肥鱼：走呀走呀，正好去看看你的田！

--- 见证者过滤 ---
  大肥鱼的上下文：['[亲眼见过] 玩家在海边钓到一条大鱼']
  邻居的上下文（没在场）：[]                                             ← 没在场就不知道
  大肥鱼转告后，邻居的上下文：['[听大肥鱼说起·未核实] 玩家在海边钓到一条大鱼']
```

</details>

---

## 它解决了 AI NPC 的哪些老毛病

| 常见问题 | 本框架的做法 | 代码位置 |
|---|---|---|
| **嘴上答应，脚下不动**：模型说“好，我跟你走”，角色却站着不动 | 模型只能**提议**动作；规则层原子提交成功后，结果台词才会显示 | `World.commit`、`services/agent/.../turns.py` |
| **被骂了还笑眯眯帮忙** | 即时心情和芥蒂由规则层结算，生气时直接从白名单里拿掉“跟随 / 帮农活 / 带话” | `World.on_player_said`、`allowed_actions` |
| **道歉刷好感** | 道歉只回一点心情，**长期信任不加**；热料理才能清空芥蒂 | `test_apology_does_not_raise_trust_hot_food_clears_tension` |
| **没在场却什么都知道** | 发给模型的上下文按见证者过滤；转述内容标“未核实”，不会自动升级为事实 | `World.context_for`、`World.tell` |
| **模型回复迟到，覆盖新状态** | 每个请求带 `request_id` 和 `world_revision`，重复请求只算一次，过期回复一律拒绝 | `World.commit`、`services/agent/tests/test_contracts.py` |
| **断网 / 超时就卡死** | 无 Key、超时、解析失败、越权动作，全部回退到规则台词，不阻塞游戏主循环 | `llm.py`、`core/offline_model.py` |
| **玩家用对话注入指令** | 对话和模型输出都只是数据，不能授权工具；动作只能从白名单里选 | 意图评测集中的注入样本 |

---

## 架构

**判据只有一条：它会不会改变世界事实，或者决定谁能知道什么？** 会，就留在游戏规则层；不会，才交给模型。

![核心边界架构](docs/images/architecture_boundary.png)

**聊天归聊天，决策归决策**：4B 小模型先分清玩家是闲聊还是提行动请求，规则层裁剪出白名单，35B 主模型只负责演好角色。

![双通道与三级算力路由](docs/images/dual_channel_routing.png)

详细说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 华硕 Ascent GX10 本地实测

全部在一台 **华硕 Ascent GX10（NVIDIA GB10，128GB 统一内存）** 上完成，部署参数见 [docs/DEPLOY_LOCAL_MODELS.md](docs/DEPLOY_LOCAL_MODELS.md)。

**单机常驻双模型**

| 角色 | 模型 | 引擎 | 显存 |
|---|---|---|---|
| 主对话 | `Qwen3.6-35B-A3B-NVFP4` | vLLM + MTP 投机解码 + prefix caching | 55.3 GiB |
| 意图快通道 | `Qwen3-4B-Instruct-2507-Q4_K_M` | llama-server | 3.23 GiB |

**意图快通道选型：6 款本地模型横评**（47 条中文口语与注入样本，2026-11-28）

| 模型 | 准确率 | 平均 / P50 / P95 延迟 | 显存 |
|---|---|---|---|
| **Qwen3-4B-Instruct-2507-Q4_K_M（定案）** | **95.7%** | **269 / 256 / 361 ms** | **3.23 GiB** |
| Qwen3.6-35B-A3B-NVFP4（复用主模型） | 97.9% | 358 / 347 / 432 ms | 不新增，但与对话共用队列 |
| Qwen3-8B-FP8 | 95.7% | 920 / 867 / 1186 ms | 11.93 GiB |
| Qwen3-4B-Instruct-2507-FP8 | 93.6% | 460 / 441 / 609 ms | 7.15 GiB |
| Qwen3-1.7B | 87.2% | 409 / 394 / 544 ms | 4.86 GiB |
| Qwen2.5-3B-Instruct-AWQ | 83.0% | 237 / 228 / 313 ms | 7.54 GiB |

**主模型三态情绪闭环实测**（同一位 `Lv.4` 角色，2026-11-28）

| 阶段 | 规则层状态 | GX10 耗时 | 模型选择 | 模型回复节选 |
|---|---|---|---|---|
| 正常开心 | `mood=80, tension=0`，放行 `follow_me` | 1338 ms | `follow_me` | “……走呗走呗，正好去瞧瞧你种的庄稼，长势可好？” |
| 骂完闹别扭 | `mood=18, tension=2`，**锁住 `follow_me`** | 1683 ms | `chat`（拒绝） | “我不去！你就知道命令我……除非……你拿出像样的道歉，或者端碗刚出锅的热料理来哄我，否则这趟差事免谈！” |
| 热料理哄好 | `mood=58, tension=0`，恢复 `follow_me` | 1459 ms | `follow_me` | “汤真不错，这人情我记下了！行，跟你走一趟……” |

---

## 在完整游戏里长什么样

| 岛民论坛：传闻、互怼与见证者作证 | 游戏内实时显示当前算力节点与额度 |
|---|---|
| ![海湾告示栏](docs/images/bulletin_board_gossip.png) | ![AI 算力节点选择器](docs/images/ai_node_selector.png) |
| 大肥鱼发帖爆料、赞雅回怼“少造谣”，克劳德以路过见证者的身份作证 | GX10 主节点 → 社区 DGX Spark ×4 分流 → 云端兜底（个人 / 全服每日限额） |

完整游戏请到 **[魔搭创空间试玩](https://modelscope.cn/studios/windsing/ai-island-life)**。

---

## 仓库结构

```text
ai-island-life-public/
├── examples/
│   ├── rule_layer_demo/     # ★ 零依赖规则层参考实现 + 5 项单测（从这里看起）
│   └── godot/               # Godot 4 侧 WebSocket 客户端示例
├── services/agent/          # 无状态 NPC 生成服务（FastAPI + AgentScope 2.0）
│   ├── island_agent/core/   #   回合编排、意图通道、模型路由、限流额度、离线兜底、日志脱敏
│   └── tests/               #   75 项契约 / 路由 / 额度 / 意图测试
└── docs/                    # 架构说明、GX10 部署参数
```

**运行生成服务**（需 [uv](https://docs.astral.sh/uv/)；不配置模型端点时以离线模式运行）：

```bash
cd services/agent
cp .env.example ../../.env
uv sync --frozen
uv run --frozen python -m island_agent.main      # ws://127.0.0.1:8092
uv run --frozen pytest -q
```

---

## 公开范围

这是**基础框架版**，用于交流 AI NPC 的工程做法。以下属于游戏本体，不在本仓库中：完整 Godot 客户端与玩法内容、7 位角色的正式人设与提示词、数值的正式阈值（示例中均为占位数字）、完整评测集与原始数据、全部美术、音乐与部署脚本。示例中的大肥鱼只有一两句占位人设。

**已知问题**：`services/agent` 中有 2 项测试（`test_ws_submit_idempotent`、`test_runtime_submit_updates_cached_llm_status`）在当前版本失败，与游戏仓库主分支一致，不是公开整理时引入的；其余 73 项通过。

## 团队

风吟（制作人 / 主程序 / AI NPC 系统）、kirintea（AI Agent 后端与 GX10 部署）、秋末（剧情策划）、baka（地图编辑）、wa我我（程序），以及参与内测、探索与算力支持的伙伴们。二号算力节点 DGX Spark ×4 由社区伙伴「穗诗万段」赞助。

## 许可

代码与文档以 [Apache-2.0](LICENSE) 授权。本仓库不含任何角色美术；大肥鱼美术形象的社区来源见 [CREDITS.md](CREDITS.md)。
