@tool
class_name AgentWsClient
extends Node

## WebSocket transport to the stateless Python generation service.
## Mirrors the mature WebSocketPeer state machine in addons/godot_ai/connection.gd
## but drops the editor handshake: one protocol token, submit/result/cancel.
##
## Godot remains the world authority. This client only carries rendered prompt
## text and whitelist IDs; every returned value is a CANDIDATE that the caller
## must still pass through ai_client.validate() / dialogue_facts / revision.

signal result_received(request_id: String, payload: Dictionary)
signal delta_received(request_id: String, delta: String)
signal intent_result_received(request_id: String, payload: Dictionary)
signal request_accepted(request_id: String)
signal request_failed(request_id: String, code: String)
signal connection_changed(is_open: bool)
signal ready_changed(is_ready: bool)
signal llm_status_changed(state: String, detail: String)

const RECONNECT_DELAYS: Array[float] = [1.0, 1.5, 2.0, 3.0]
const PACKET_DRAIN_CAP_PER_TICK := 32
const PROTOCOL := "island-agent"
const DEFAULT_PORT := 8092
## 魔搭创空间/FC 网关空闲约 60s 会静默断连；每 15s 主动 ping 保活，8s 无 pong 立即判定僵尸连接并重连。
const PING_INTERVAL_MS := 15000
const PONG_TIMEOUT_MS := 8000
## submit 正常 <100ms 就会收到服务端 accepted；超过 3.5s 无 accepted 说明连接已半开死掉，快失败并重连。
const ACCEPT_TIMEOUT_MS := 3500
const PROBE_TIMEOUT_MS := 12000

var host: String = "127.0.0.1"
var port: int = DEFAULT_PORT
var custom_url: String = ""
var token: String = ""
var auto_reconnect := true

var _peer := WebSocketPeer.new()
var _connected := false
var _authenticated := false
var _ever_connected := false
var last_llm_state: String = ""
var last_llm_detail: String = ""
var last_llm_info: Dictionary = {}
var _reconnect_attempt := 0
var _reconnect_timer := 0.0
## request_id -> pending deadline in msec. used to fail a submit that never
## returns so the game can fall back to rules instead of hanging forever.
var _pending: Dictionary = {}
var _pending_accept: Dictionary = {}
var _last_rx_msec: int = 0
var _last_ping_msec: int = 0
var _awaiting_pong_deadline: int = 0
var _probe_deadline: int = 0
var _deadline_ms := 22000

func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	if OS.has_feature("web"):
		_apply_web_config()
	if token == "":
		token = OS.get_environment("ISLAND_AGENT_TOKEN")
	if token == "":
		token = "ms-demo-token" if OS.has_feature("web") else "local-npc-lab"
	var env_host := OS.get_environment("ISLAND_AGENT_HOST")
	if env_host != "":
		host = env_host
	var env_port := OS.get_environment("ISLAND_AGENT_PORT")
	if env_port != "" and env_port.is_valid_int():
		port = env_port.to_int()
	connect_server()

func _apply_web_config() -> void:
	var raw_url: Variant = JavaScriptBridge.eval(
		"(function(){ if (window.IslandAgentConfig && window.IslandAgentConfig.wsUrl) return String(window.IslandAgentConfig.wsUrl); var p = location.protocol === 'https:' ? 'wss:' : 'ws:'; var base = location.pathname.replace(/\\/game(?:_[^\\/]*)?\\/.*$/, ''); return p + '//' + location.host + base + '/agent/ws'; })()"
	)
	if raw_url != null and String(raw_url).strip_edges() != "":
		custom_url = String(raw_url).strip_edges()
	var raw_tok: Variant = JavaScriptBridge.eval(
		"(function(){ return (window.IslandAgentConfig && window.IslandAgentConfig.token) ? String(window.IslandAgentConfig.token) : ''; })()"
	)
	if raw_tok != null and String(raw_tok).strip_edges() != "":
		token = String(raw_tok).strip_edges()

func is_ready() -> bool:
	return _connected and _authenticated and _peer.get_ready_state() == WebSocketPeer.STATE_OPEN

func connect_server() -> void:
	if _peer.get_ready_state() != WebSocketPeer.STATE_CLOSED:
		return
	## Godot 4.7 WebSocketPeer exposes only connect_to_url(url); auth is sent
	## as the first application frame instead of a handshake subprotocol.
	var url := custom_url if custom_url != "" else ("ws://%s:%d/agent/ws" % [host, port])
	var err := _peer.connect_to_url(url)
	if err != OK:
		_schedule_reconnect()

func disconnect_server() -> void:
	auto_reconnect = false
	if _peer.get_ready_state() != WebSocketPeer.STATE_CLOSED:
		_peer.close()
	_set_connected(false)
	for rid in _pending.keys():
		request_failed.emit(String(rid), "disconnected")
	_pending.clear()
	_pending_accept.clear()

func _process(_delta: float) -> void:
	_peer.poll()
	var state := _peer.get_ready_state()
	match state:
		WebSocketPeer.STATE_OPEN:
			if not _connected:
				_reconnect_attempt = 0
				_set_connected(true)
				print("[AgentWS] connected -> %s (auth pending)" % (custom_url if custom_url != "" else ("%s:%d" % [host, port])))
				## Authenticate as the first frame (Godot cannot set subprotocols).
				_peer.send_text(JSON.stringify({"type": "auth", "token": token}))
			_drain_packets()
			_check_heartbeat()
			_check_timeouts()
		WebSocketPeer.STATE_CLOSED:
			if _connected:
				print("[AgentWS] disconnected")
				_set_connected(false)
				for rid in _pending.keys():
					request_failed.emit(String(rid), "connection_lost")
				_pending.clear()
				_pending_accept.clear()
			if auto_reconnect:
				_schedule_reconnect()

func reconnect_now() -> void:
	auto_reconnect = true
	_reconnect_attempt = 0
	_reconnect_timer = 0.0
	if _peer.get_ready_state() != WebSocketPeer.STATE_CLOSED:
		_peer.close()
	_set_connected(false)
	_peer = WebSocketPeer.new()
	connect_server()

func _reset_liveness_timers() -> void:
	_pending_accept.clear()
	_last_rx_msec = 0
	_last_ping_msec = 0
	_awaiting_pong_deadline = 0
	_probe_deadline = 0

func _trigger_zombie_reconnect(reason_code: String, detail_text: String) -> void:
	print("[AgentWS] zombie/unresponsive connection detected (reason=%s), forcing reconnect" % reason_code)
	last_llm_state = "offline"
	last_llm_detail = detail_text
	llm_status_changed.emit("offline", detail_text)
	var stale_rids: Array = _pending.keys()
	_pending.clear()
	_pending_accept.clear()
	for rid in stale_rids:
		request_failed.emit(String(rid), reason_code)
	reconnect_now()

func _set_connected(value: bool) -> void:
	if _connected == value:
		return
	var was_ready := _connected and _authenticated
	_connected = value
	if not value:
		_authenticated = false
		last_llm_state = ""
		last_llm_detail = ""
		last_llm_info.clear()
		_reset_liveness_timers()
		if was_ready:
			ready_changed.emit(false)
	connection_changed.emit(value)

func _schedule_reconnect() -> void:
	if not auto_reconnect:
		return
	if _reconnect_timer > 0.0:
		return
	var delay: float = RECONNECT_DELAYS[mini(_reconnect_attempt, RECONNECT_DELAYS.size() - 1)]
	_reconnect_attempt += 1
	_reconnect_timer = Time.get_ticks_msec() / 1000.0 + delay
	await get_tree().create_timer(delay).timeout
	_reconnect_timer = 0.0
	if auto_reconnect and _peer.get_ready_state() == WebSocketPeer.STATE_CLOSED:
		_peer = WebSocketPeer.new()
		connect_server()

func _drain_packets() -> void:
	var drained := 0
	while _peer.get_ready_state() == WebSocketPeer.STATE_OPEN and drained < PACKET_DRAIN_CAP_PER_TICK:
		var packet := _peer.get_packet()
		if packet.is_empty():
			break
		drained += 1
		var text := packet.get_string_from_utf8()
		var parsed: Variant = JSON.parse_string(text)
		if not (parsed is Dictionary):
			continue
		_handle_message(parsed)

func _handle_message(msg: Dictionary) -> void:
	var now := Time.get_ticks_msec()
	_last_rx_msec = now
	_awaiting_pong_deadline = 0
	var kind := String(msg.get("type", ""))
	var rid := String(msg.get("request_id", ""))
	match kind:
		"auth_ok":
			var was_ready := _authenticated
			_authenticated = true
			_ever_connected = true
			_last_ping_msec = now
			print("[AgentWS] auth ok (token never logged)")
			if not was_ready:
				ready_changed.emit(true)
			request_probe(false)
		"auth_required":
			var was_ready := _authenticated
			_authenticated = false
			last_llm_state = ""
			last_llm_detail = ""
			last_llm_info.clear()
			_reset_liveness_timers()
			if was_ready:
				ready_changed.emit(false)
		"llm_status":
			_probe_deadline = 0
			var st := String(msg.get("status", "offline"))
			var reason := String(msg.get("reason", ""))
			var model_name := String(msg.get("model", ""))
			var latency_ms := int(msg.get("latency_ms", 0))
			var node_label := String(msg.get("node_label", ""))
			var local_sponsor := String(msg.get("local_sponsor", ""))
			var local2_node_label := String(msg.get("local2_node_label", ""))
			var local2_sponsor := String(msg.get("local2_sponsor", ""))
			var local_model := String(msg.get("local_model", ""))
			var local2_model := String(msg.get("local2_model", ""))
			var api_model := String(msg.get("api_model", ""))
			var intent_model := String(msg.get("intent_model", ""))
			var intent_channel := String(msg.get("intent_channel", ""))
			var active_channel := String(msg.get("active_channel", ""))
			var fallback_active := bool(msg.get("fallback_active", false))
			var raw_channels: Variant = msg.get("channels", {})
			var channels: Dictionary = raw_channels.duplicate(true) if raw_channels is Dictionary else {}
			var raw_quota: Variant = msg.get("api_quota", {})
			var api_quota: Dictionary = raw_quota.duplicate(true) if raw_quota is Dictionary else {}
			last_llm_info = {
				"status": st,
				"reason": reason,
				"model": model_name,
				"latency_ms": latency_ms,
				"node_label": node_label,
				"local_sponsor": local_sponsor,
				"local2_node_label": local2_node_label,
				"local2_sponsor": local2_sponsor,
				"local_model": local_model,
				"local2_model": local2_model,
				"api_model": api_model,
				"intent_model": intent_model,
				"intent_channel": intent_channel,
				"active_channel": active_channel,
				"fallback_active": fallback_active,
				"channels": channels,
				"api_quota": api_quota,
			}
			var detail := reason
			if st == "online":
				if fallback_active and detail != "":
					detail = "%s（%s，%dms）" % [detail, model_name, latency_ms] if latency_ms > 0 else detail
				elif model_name != "" and latency_ms > 0:
					detail = "AI 模型已连通（%s，%dms），点击可重新检测" % [model_name, latency_ms]
				elif model_name != "":
					detail = "AI 模型已连通（%s），点击可重新检测" % model_name
				else:
					detail = "AI 模型已连通，点击可重新检测"
			elif detail == "":
				detail = "上游 AI 模型暂不可用（当前走规则兜底）"
			last_llm_state = st
			last_llm_detail = detail
			print("[AgentWS] llm_status state=%s active=%s model=%s local=%s intent=%s fallback=%s latency=%dms reason=%s" % [
				st, active_channel, model_name, local_model, intent_model, str(fallback_active), latency_ms, reason])
			llm_status_changed.emit(st, detail)
		"accepted":
			_pending_accept.erase(rid)
			request_accepted.emit(rid)
		"delta":
			_pending_accept.erase(rid)
			var raw_delta: Variant = msg.get("delta", "")
			var delta_text := "" if raw_delta == null else str(raw_delta)
			if delta_text != "":
				delta_received.emit(rid, delta_text)
		"result":
			_pending.erase(rid)
			_pending_accept.erase(rid)
			var raw_src: Variant = msg.get("source", "?")
			var src := "?" if raw_src == null else str(raw_src)
			var raw_err: Variant = msg.get("error_code", "")
			var err_code := "" if raw_err == null else str(raw_err)
			print("[AgentWS] result rid=%s status=%s source=%s intent=%s" % [
				rid.substr(0, 24), str(msg.get("status", "?")),
				src, str(msg.get("intent", "?"))])
			if src == "model":
				if last_llm_state != "online":
					last_llm_state = "online"
					last_llm_detail = "AI 模型已连通，点击可重新检测"
					llm_status_changed.emit("online", last_llm_detail)
			elif src == "fallback" and err_code != "invalid_model_output":
				var reason_text := _reason_for_error_code(err_code)
				last_llm_state = "degraded"
				last_llm_detail = reason_text
				llm_status_changed.emit("degraded", reason_text)
			elif src == "offline":
				if last_llm_state != "offline":
					last_llm_state = "offline"
					last_llm_detail = "服务端当前为离线兜底模式（ISLAND_AGENT_OFFLINE=1）"
					llm_status_changed.emit("offline", last_llm_detail)
			result_received.emit(rid, msg)
		"intent_result":
			_pending.erase(rid)
			_pending_accept.erase(rid)
			print("[AgentWS] intent_result rid=%s status=%s intent=%s conf=%s model=%s" % [
				rid.substr(0, 24), String(msg.get("status", "?")),
				String(msg.get("intent", "chat")), str(msg.get("confidence", 0.0)),
				String(msg.get("model", ""))])
			intent_result_received.emit(rid, msg)
		"error":
			_pending.erase(rid)
			_pending_accept.erase(rid)
			var err_code := String(msg.get("error_code", "generation_failed"))
			print("[AgentWS] error rid=%s code=%s" % [rid.substr(0, 24), err_code])
			if err_code == "unauthorized":
				last_llm_state = "offline"
				last_llm_detail = "AI 服务鉴权失败（token 不匹配）"
				llm_status_changed.emit("offline", last_llm_detail)
			elif err_code != "cancelled" and err_code != "invalid_request":
				var err_detail := _reason_for_error_code(err_code)
				last_llm_state = "degraded"
				last_llm_detail = err_detail
				llm_status_changed.emit("degraded", err_detail)
			request_failed.emit(rid, err_code)
		"pong":
			pass
		_:
			pass

func _check_heartbeat() -> void:
	if not is_ready():
		return
	var now := Time.get_ticks_msec()
	if _awaiting_pong_deadline > 0:
		if now >= _awaiting_pong_deadline:
			_trigger_zombie_reconnect("connection_lost", "AI 连接心跳超时，正在自动重连…")
		return
	if _last_rx_msec > 0 and now - _last_rx_msec >= PING_INTERVAL_MS and now - _last_ping_msec >= PING_INTERVAL_MS:
		ping()
		_last_ping_msec = now
		_awaiting_pong_deadline = now + PONG_TIMEOUT_MS

func _check_timeouts() -> void:
	var now := Time.get_ticks_msec()
	if _probe_deadline > 0 and now >= _probe_deadline:
		_probe_deadline = 0
		_trigger_zombie_reconnect("probe_timeout", "AI 连通性探测超时，正在自动重连…")
		return
	for rid in _pending_accept.keys():
		if int(_pending_accept[rid]) <= now:
			_trigger_zombie_reconnect("ws_unaccepted", "AI 服务连接无响应，正在自动重连…")
			return
	for rid in _pending.keys():
		if int(_pending[rid]) <= now:
			_pending.erase(rid)
			_pending_accept.erase(rid)
			var reason_text := _reason_for_error_code("model_timeout")
			last_llm_state = "degraded"
			last_llm_detail = reason_text
			llm_status_changed.emit("degraded", reason_text)
			request_failed.emit(String(rid), "timeout")

## Build the WS submit envelope. The rendered prompt is produced by Godot's
## NpcPrompt (persona + rules stay on the authoritative side).
## `extra` carries mode-specific fields (plan whitelists, token budget); the
## service validates them with extra="forbid", so only known keys may appear.
func submit(request_id: String, turn_id: String, npc_id: String,
		rendered_prompt: String, player_text: String,
		visible_context: String, known_event_ids: Array,
		candidates: Array, run_epoch: String, timeout_sec: float = 16.0,
		extra: Dictionary = {}) -> bool:
	if not is_ready():
		return false
	var msg := {
		"type": "submit",
		"request_id": request_id,
		"turn_id": turn_id,
		"npc_id": npc_id,
		"rendered_system_prompt": rendered_prompt,
		"player_text": player_text,
		"visible_context": visible_context,
		"known_event_ids": known_event_ids,
		"candidates": candidates,
		"run_epoch": run_epoch,
		"timeout_sec": timeout_sec,
	}
	for key in extra:
		msg[key] = extra[key]
	var err := _peer.send_text(JSON.stringify(msg))
	if err != OK:
		return false
	var now := Time.get_ticks_msec()
	_pending[request_id] = now + int(timeout_sec * 1000.0)
	_pending_accept[request_id] = now + ACCEPT_TIMEOUT_MS
	print("[AgentWS] submit rid=%s npc=%s mode=%s prompt_chars=%d candidates=%d" % [
		request_id.substr(0, 24), npc_id, String(msg.get("mode", "dialogue")),
		rendered_prompt.length(), candidates.size()])
	return true

## Send a lightweight intent classification frame on the dedicated fast channel.
func submit_intent(request_id: String, npc_id: String, npc_name: String,
		player_text: String, recent_dialogue: Array, capabilities: Array,
		context_flags: Dictionary, timeout_sec: float = 3.0,
		model_channel: String = "auto") -> bool:
	if not is_ready():
		return false
	var msg := {
		"type": "intent",
		"request_id": request_id,
		"npc_id": npc_id,
		"npc_name": npc_name,
		"player_text": player_text,
		"recent_dialogue": recent_dialogue,
		"capabilities": capabilities,
		"context_flags": context_flags,
		"timeout_sec": timeout_sec,
		"model_channel": model_channel,
	}
	var err := _peer.send_text(JSON.stringify(msg))
	if err != OK:
		return false
	_pending[request_id] = Time.get_ticks_msec() + int(timeout_sec * 1000.0)
	print("[AgentWS] intent rid=%s npc=%s recent=%d caps=%d" % [
		request_id.substr(0, 24), npc_id, recent_dialogue.size(), capabilities.size()])
	return true

func cancel(request_id: String) -> void:
	if not is_ready():
		return
	_peer.send_text(JSON.stringify({"type": "cancel", "request_id": request_id}))
	_pending.erase(request_id)
	_pending_accept.erase(request_id)

func ping() -> void:
	if is_ready():
		_peer.send_text(JSON.stringify({"type": "ping"}))

func request_probe(force: bool = false) -> bool:
	if not is_ready():
		return false
	var ok := _peer.send_text(JSON.stringify({"type": "probe", "force": force})) == OK
	if ok:
		_probe_deadline = Time.get_ticks_msec() + PROBE_TIMEOUT_MS
	return ok

func has_ever_connected() -> bool:
	return _ever_connected

func http_base_url() -> String:
	var raw := custom_url.strip_edges()
	if raw == "":
		if host.strip_edges() == "":
			return ""
		raw = "http://%s:%d/agent/ws" % [host.strip_edges(), port]
	if raw.begins_with("wss://"):
		raw = "https://" + raw.substr(6)
	elif raw.begins_with("ws://"):
		raw = "http://" + raw.substr(5)
	if raw.ends_with("/agent/ws"):
		raw = raw.substr(0, raw.length() - 9)
	while raw.ends_with("/"):
		raw = raw.substr(0, raw.length() - 1)
	return raw

func http_turn_url() -> String:
	var base := http_base_url()
	return (base + "/agent/turn") if base != "" else ""

func http_intent_url() -> String:
	var base := http_base_url()
	return (base + "/agent/intent") if base != "" else ""

## Web 端（魔搭/GX10）天然同源托管 HTTP /agent/turn；桌面端仅在曾连上过本机服务时启用 HTTP 兜底。
func has_http_fallback() -> bool:
	if http_base_url() == "":
		return false
	return OS.has_feature("web") or _ever_connected or is_ready()

func notify_http_turn_result(payload: Dictionary) -> void:
	var raw_src: Variant = payload.get("source", "")
	var src := "" if raw_src == null else str(raw_src)
	var raw_err: Variant = payload.get("error_code", "")
	var err_code := "" if raw_err == null else str(raw_err)
	if src == "model":
		if last_llm_state != "online":
			last_llm_state = "online"
			last_llm_detail = "AI 模型已连通（HTTP 短连接兜底生效），点击可重新检测"
			llm_status_changed.emit("online", last_llm_detail)
		if auto_reconnect and _peer.get_ready_state() == WebSocketPeer.STATE_CLOSED:
			reconnect_now()
	elif src == "fallback" and err_code != "invalid_model_output":
		var reason_text := _reason_for_error_code(err_code)
		last_llm_state = "degraded"
		last_llm_detail = reason_text
		llm_status_changed.emit("degraded", reason_text)
	elif src == "offline":
		if last_llm_state != "offline":
			last_llm_state = "offline"
			last_llm_detail = "服务端当前为离线兜底模式（ISLAND_AGENT_OFFLINE=1）"
			llm_status_changed.emit("offline", last_llm_detail)

static func _reason_for_error_code(code: String) -> String:
	match code:
		"model_timeout":
			return "上游 AI 模型响应超时（已切规则兜底），点击可重新探测"
		"model_unreachable":
			return "无法连接上游 AI 模型（已切规则兜底），请检查网络或配置"
		"model_bad_endpoint":
			return "上游 AI 模型接口地址异常（已切规则兜底），请检查 ISLAND_AI_ENDPOINT"
		_:
			return "上游 AI 模型调用失败（%s，已切规则兜底），点击可重新探测" % (code if code != "" else "generation_failed")
