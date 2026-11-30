# -*- coding: utf-8 -*-

"""Wire contract shared by the WS endpoint and the generation core.

The Godot side owns the world. Everything returned here is a *candidate*:
no field may mutate world state, and ``basis_refs`` are references only.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# Godot's NpcRegistry.INTENTS verbatim. The service enforces the shape and
# Godot re-validates against the same list before committing, so the two sets
# must stay identical: a value only one side accepts turns a perfectly good
# line into a "bad_intent" rejection and a canned fallback.
#   chat    玩家只是闲聊寒暄
#   answer  回答玩家的提问
#   praise / warn / ask_help / trade / refuse / idle  既有动作意图
ALLOWED_INTENTS = frozenset(
    {
        "chat",
        "answer",
        "praise",
        "warn",
        "ask_help",
        "trade",
        "refuse",
        "idle",
    }
)

# 独立轻量意图分类快通道（POST /agent/intent & WS type="intent"）允许输出的大类白名单。
INTENT_CATEGORIES = frozenset(
    {
        "chat",
        "follow",
        "stop_follow",
        "go_home",
        "move",
        "farm",
        "trade",
        "craft",
        "cook",
        "negotiate",
        "relay",
        "v50",
        "opinion",
    }
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TurnRequest(StrictModel):
    request_id: str = Field(min_length=1, max_length=128)
    turn_id: str = Field(min_length=1, max_length=128)
    npc_id: str = Field(min_length=1, max_length=64)
    rendered_system_prompt: str = Field(min_length=1, max_length=20000)
    player_text: str = Field(default="", max_length=2000)
    visible_context: str = Field(default="", max_length=12000)
    known_event_ids: list[int] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list)
    run_epoch: str = Field(default="", max_length=128)
    world_revision: int = 0
    allow_fallback: bool = True
    timeout_sec: float = Field(default=16.0, ge=1.0, le=120.0)
    # --- plan mode ---------------------------------------------------------
    # dialogue: one NPC line. plan: pick one goal and order whitelisted steps.
    # Godot renders the plan prompt and ships the same whitelists it will
    # validate against, so the service never has to guess world vocabulary.
    mode: Literal["dialogue", "plan", "summary"] = "dialogue"
    goal_ids: list[str] = Field(default_factory=list)
    places: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    max_steps: int = Field(default=8, ge=1, le=16)
    max_tokens: int | None = Field(default=None, ge=256, le=4096)
    # --- dynamic story options ---------------------------------------------
    # Optional whitelisted story actions [{"id": "v4_food_eat", "meaning": "..."}].
    # When provided, the model generates 1-3 contextual player button labels
    # bound strictly to these rule-backed action IDs.
    option_actions: list[dict[str, str]] = Field(default_factory=list)
    # --- dynamic suggested player replies (#83) ----------------------------
    include_suggested_replies: bool = False
    # --- per-request model channel selector (api | local | auto) -----------
    model_channel: Literal["auto", "api", "local", "local2"] = "auto"
    # --- streaming say deltas for pure-chat turns (Issue #284) -------------
    stream: bool = False


class TurnResult(StrictModel):
    request_id: str
    npc_id: str
    status: str  # succeeded | fallback | rejected | cancelled
    say: str = ""
    intent: str = "idle"
    choice_id: str | None = None
    target_event: int = 0
    basis_refs: list[str] = Field(default_factory=list)
    options: list[dict[str, str]] = Field(default_factory=list)
    suggested_replies: list[dict[str, str]] = Field(default_factory=list)
    knowledge_query: dict[str, str] | None = None
    source: str = "model"  # model | offline | fallback
    error_code: str | None = None
    latency_ms: int = 0
    # plan mode only: the goal the model picked and the steps it ordered.
    # Godot re-validates every step (places, plots, revision) before running.
    goal: str = ""
    steps: list[dict[str, Any]] = Field(default_factory=list)


class IntentRequest(StrictModel):
    """Lightweight fast-channel intent classification request (no persona/dialogue envelope)."""

    request_id: str = Field(min_length=1, max_length=128)
    npc_id: str = Field(min_length=1, max_length=64)
    npc_name: str = Field(default="", max_length=64)
    player_text: str = Field(min_length=1, max_length=600)
    recent_dialogue: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    context_flags: dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float = Field(default=3.0, ge=0.5, le=15.0)
    model_channel: Literal["auto", "api", "local", "local2"] = "auto"


class IntentResult(StrictModel):
    """Structured intent classification output. Never mutates world state."""

    request_id: str
    npc_id: str
    status: str  # succeeded | fallback | cancelled
    intent: str = "chat"
    slots: dict[str, str] = Field(default_factory=dict)
    confidence: float = 0.0
    source: str = "model"  # model | offline | fallback
    model: str = ""
    error_code: str | None = None
    latency_ms: int = 0


MAX_STORY_OPTIONS = 3
MAX_STORY_OPTION_TEXT = 28
MAX_SUMMARY_CHARS = 150
MAX_SUGGESTED_REPLIES = 6
MAX_SUGGESTED_REPLY_TEXT = 18


# Schema handed to AgentScope.generate_structured_output(). Three enums are
# described in natural language; strict rejection of unknown intents happens
# in _validate_output() because GGUF/Spark endpoints may ignore enum.
NPC_TURN_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "say": {
            "type": "string",
            "description": "NPC 自己说的一句话，不超过 90 字，必须是中文，不要输出其他角色台词。",
            "maxLength": 90,
        },
        "intent": {
            "type": "string",
            "description": "本次发言的意图，必须从白名单中选一个。",
            "enum": sorted(ALLOWED_INTENTS),
        },
        "choice_id": {
            "type": ["string", "null"],
            "description": "若候选列表非空，必须从中选一个 id；否则为 null。",
        },
        "target_event": {
            "type": "integer",
            "description": "引用的已知事件 id；没有引用则为 0。必须是 known_event_ids 中的值。",
            "minimum": 0,
        },
        "basis_refs": {
            "type": "array",
            "items": {"type": "string"},
            "description": "依据的事件 id 字符串列表，只能是 known_event_ids 中出现过的 id。",
        },
    },
    "required": ["say", "intent", "target_event"],
}


def summary_schema() -> dict:
    """Structured output schema for rolling context compaction turns."""
    return {
        "type": "object",
        "properties": {
            "say": {
                "type": "string",
                "description": "不超过 150 字的中文增量对话摘要，只保留已发生的约定、观点与关键细节。",
                "maxLength": MAX_SUMMARY_CHARS,
            },
            "intent": {
                "type": "string",
                "enum": ["idle"],
            },
            "target_event": {
                "type": "integer",
                "enum": [0],
            },
        },
        "required": ["say", "intent", "target_event"],
    }


def dialogue_schema(request: "TurnRequest") -> dict:
    """Return the structured output schema for dialogue turns.

    Always constrains ``target_event`` to ``[0] + request.known_event_ids`` so
    structured-output models cannot accidentally hallucinate an out-of-range
    event ID and trigger an unnecessary ``unknown_event`` fallback.
    When ``request.option_actions`` is supplied, also attaches an ``options``
    array whose ``id`` enum is strictly restricted to the Godot whitelist.
    """
    props: dict[str, Any] = {k: dict(v) if isinstance(v, dict) else v for k, v in NPC_TURN_SCHEMA["properties"].items()}
    allowed_events = [0] + sorted({int(i) for i in request.known_event_ids if int(i) > 0})
    props["target_event"] = {
        "type": "integer",
        "description": "引用的已知事件 id；没有引用则为 0。只能从给定列表中选择。",
        "enum": allowed_events,
    }
    required = ["say", "intent", "target_event"]
    action_ids = [
        str(item.get("id", "")).strip()
        for item in request.option_actions
        if isinstance(item, dict) and str(item.get("id", "")).strip()
    ]
    if action_ids:
        props["options"] = {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_STORY_OPTIONS,
            "description": (
                "紧贴玩家刚才发言与你本句回应生成的 2~3 个玩家选项按钮；"
                "每个选项必须绑定到给定可选剧情动作 id 之一，text 为玩家视角的自然短句（<=24字）。"
            ),
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "enum": action_ids},
                    "text": {"type": "string", "maxLength": MAX_STORY_OPTION_TEXT},
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        }
        required.append("options")
    if request.include_suggested_replies:
        props["suggested_replies"] = {
            "type": "array",
            "minItems": 3,
            "maxItems": MAX_SUGGESTED_REPLIES,
            "description": (
                "3~6 条紧扣当前对话的「玩家嘴替」短推荐语（每条 <=16 字）；"
                "每 3 条按 2 条正经 normal + 1 条抽象玩梗 abstract 配比。"
            ),
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "maxLength": MAX_SUGGESTED_REPLY_TEXT},
                    "style": {"type": "string", "enum": ["normal", "abstract"]},
                },
                "required": ["text", "style"],
                "additionalProperties": False,
            },
        }
    props["knowledge_query"] = {
        "type": ["object", "null"],
        "description": "可选：仅当玩家询问具体游戏规则/数值（作物天数、价格、配方、鱼种、名望）且上下文未给定时填写，触发只读游戏知识库查询；普通闲聊为 null。",
        "properties": {
            "query": {"type": "string", "maxLength": 80},
            "topic": {"type": "string", "enum": ["all", "crops", "recipes", "craft", "shop", "fishing", "reputation", "rules"]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": props,
        "required": required,
    }


# --- plan mode --------------------------------------------------------------
# Mirrors NpcPlanner in game/systems/ai/npc_planner.gd. Keep the numbers
# identical: a step Python accepts but Godot rejects turns a good plan into a
# silent rules fallback, which is exactly the failure mode this mode exists to
# remove.
PLAN_DEFAULT_ACTIONS = ("move", "face", "tag", "say", "wait", "rest")
PLAN_DIRECTIONS = ("left", "right", "up", "down")
PLAN_TAGS = ("working", "resting")
MAX_PLAN_STEPS = 8
MAX_PLAN_TEXT = 40
MAX_PLAN_STAGE = 12
MAX_PLAN_WAIT = 120


def plan_schema(request: "TurnRequest") -> dict:
    """Build the step schema from the whitelists Godot sent with the request.

    Every enum here is a value Godot will re-check, so the model can only
    propose something the world layer already accepts.
    """
    actions = list(request.actions) or list(PLAN_DEFAULT_ACTIONS)
    props: dict[str, Any] = {
        "stage": {
            "type": "string",
            "maxLength": MAX_PLAN_STAGE,
            "description": "给玩家看的小标题，如 准备 / 去田里 / 浇水 / 收尾。",
        },
        "action": {"type": "string", "enum": actions},
        "text": {
            "type": "string",
            "maxLength": MAX_PLAN_TEXT,
            "description": "仅 action=say 时使用的一句话台词。",
        },
        "minutes": {"type": "integer", "minimum": 1, "maximum": MAX_PLAN_WAIT},
        "direction": {"type": "string", "enum": list(PLAN_DIRECTIONS)},
        "tag": {"type": "string", "enum": list(PLAN_TAGS)},
        "plot": {"type": "integer", "minimum": 0},
    }
    if request.places:
        props["place"] = {
            "type": "string",
            "enum": list(request.places),
            "description": "仅 action=move 时使用；只能取给定地点 id，不要自己编坐标。",
        }
    goal_prop: dict[str, Any] = {"type": "string", "description": "从可选 goal 中选一个。"}
    if request.goal_ids:
        goal_prop["enum"] = list(request.goal_ids)
    return {
        "type": "object",
        "properties": {
            "goal": goal_prop,
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": min(request.max_steps, MAX_PLAN_STEPS),
                "items": {
                    "type": "object",
                    "properties": props,
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["goal", "steps"],
        "additionalProperties": False,
    }
