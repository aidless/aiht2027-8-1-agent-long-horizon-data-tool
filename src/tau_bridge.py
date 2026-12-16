"""τ²-bench mock 域真实接入桥（Python 3.13 venv 内真 import tau2）。

与 src/tau_adapter.py（上一轮的「形状适配 ≠ 真实接入」降级层）不同：本模块
在装好依赖的 3.13 venv 里真 import tau2 官方代码（registry → mock
get_environment/get_tasks、Environment.get_response、EvaluatorEnv 官方
终态判定器），把真实一轮录成本仓 trajectory schema，并支持在重置后的
真实 τ 环境回放比对。

⚠️ 导入纪律：模块顶层只用标准库，不 import tau2——tau2 的导入全部懒加载
在函数内。这样系统 Python 3.14（无 tau2 依赖、且 pyproject 要求
>=3.12,<3.14）下本模块仍可 import，桥接纯函数（digest/handle/快照形状）
可单测；真路径只在 venv 的 3.13 里走通。不调用任何外部 LLM API。

state_digest 定义（本桥口径）：
    snapshot = {"agent_db": <MockDB.model_dump(mode="json")>,
                "user_db":  <MockUserDB.model_dump(mode="json")>}
    state_digest = sha256(json.dumps(snapshot, sort_keys=True,
                                     ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8"))
即 agent+user 两库的完整规范序列化（键序无关、无空白、UTF-8）后 sha256。
与官方 DB.get_hash()（get_pydantic_hash）是两条独立口径：官方 hash 只含
单个库的 pydantic 序列化；本仓 digest 含双库全量。二者都在结果里留痕、
互不冒充；回放一致性比对用本仓 digest，终态判定用官方判定器（含官方
DB hash 比对），两边都过才算接入成功。

reset_handle 定义：``tau-real://v1/<base64url(json)>``，payload =
{kind, version, seed, task_id, agent_db, user_db}，其中 agent_db/user_db
为初始状态应用**前**的基库快照（mock 域默认 db.json/user_db.json 的
model_dump）。reset 时以该快照新建真环境，再对任务 initial_state 调
官方 Environment.set_state（initialization_data/actions/message_history）。
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from typing import Any, Callable

from trajectory import Action as RepoAction
from trajectory import Task as RepoTask

REAL_INTEGRATION_LABEL = "τ²-bench mock 域真实接入（2026-12-16 目标轮次 3）"
TAU2_REPO = "https://github.com/sierra-research/tau2-bench"
_HANDLE_PREFIX = "tau-real://v1/"

DIGEST_DEFINITION = (
    'state_digest = sha256(utf8(json.dumps({"agent_db": MockDB.model_dump(mode="json"), '
    '"user_db": MockUserDB.model_dump(mode="json")}, sort_keys=True, '
    'ensure_ascii=False, separators=(",", ":")))).hexdigest()'
)


# ---------------------------------------------------------------------------
# 纯函数：规范 digest / reset_handle（不依赖 tau2，可单测）
# ---------------------------------------------------------------------------
def canonical_state_digest(snapshot: dict[str, Any]) -> str:
    """双库快照 → 本仓 state_digest（定义见模块头）。snapshot 形状先验后算。"""
    if not isinstance(snapshot, dict):
        raise ValueError(f"snapshot 必须是对象，实际: {type(snapshot).__name__}")
    for key in ("agent_db", "user_db"):
        if not isinstance(snapshot.get(key), dict):
            raise ValueError(f"snapshot.{key} 必须是对象，实际: {snapshot.get(key)!r}")
    canonical = json.dumps(snapshot, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_reset_handle(seed: int, task_id: str, agent_db: dict[str, Any],
                      user_db: dict[str, Any]) -> str:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed 必须是整数，实际: {seed!r}")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"task_id 必须是非空字符串，实际: {task_id!r}")
    payload = json.dumps(
        {"kind": "tau-real", "version": 1, "seed": seed, "task_id": task_id,
         "agent_db": agent_db, "user_db": user_db},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return _HANDLE_PREFIX + base64.urlsafe_b64encode(payload).decode("ascii")


def parse_reset_handle(handle: str) -> dict[str, Any]:
    if not isinstance(handle, str) or not handle.strip():
        raise ValueError("reset_handle 缺失：真 τ 环境不可重置、不可回放")
    if not handle.startswith(_HANDLE_PREFIX):
        raise ValueError(
            f"不支持的 reset_handle 前缀（期望 {_HANDLE_PREFIX!r}）: {handle[:40]!r}")
    try:
        payload = json.loads(base64.urlsafe_b64decode(
            handle[len(_HANDLE_PREFIX):].encode("ascii")).decode("utf-8"))
    except Exception as error:
        raise ValueError(f"reset_handle 解码失败: {error}") from error
    if not isinstance(payload, dict) or payload.get("kind") != "tau-real":
        raise ValueError("reset_handle 内容不是 tau-real 句柄")
    seed = payload.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("reset_handle 中 seed 必须是整数")
    if not isinstance(payload.get("agent_db"), dict) or not isinstance(payload.get("user_db"), dict):
        raise ValueError("reset_handle 中 agent_db/user_db 必须是对象")
    payload["agent_db"] = copy.deepcopy(payload["agent_db"])
    payload["user_db"] = copy.deepcopy(payload["user_db"])
    return payload


def snapshot_env(env: Any) -> dict[str, Any]:
    """真 Environment → 双库规范快照（model_dump(mode='json')，全量字段）。"""
    agent_db = env.tools.db.model_dump(mode="json")
    user_db = env.user_tools.db.model_dump(mode="json") if env.user_tools is not None else {}
    return {"agent_db": agent_db, "user_db": user_db}


def official_hashes(env: Any) -> dict[str, Any]:
    """官方口径 hash（DB.get_hash() → get_pydantic_hash），与本仓 digest 并存留痕。"""
    return {
        "agent_db_hash_official": env.get_db_hash(),
        "user_db_hash_official": env.get_user_db_hash(),
    }


# ---------------------------------------------------------------------------
# 真 tau2 懒加载入口
# ---------------------------------------------------------------------------
def _mock_ctor() -> Callable[..., Any]:
    """registry 里注册的 mock 域环境构造器（官方注册方式）。"""
    from tau2.registry import registry

    return registry.get_env_constructor("mock")


def load_mock_tasks() -> list[Any]:
    """registry.get_tasks_loader('mock')() → 官方 mock 任务集（Task 对象列表）。"""
    from tau2.registry import registry

    return registry.get_tasks_loader("mock")()


def _fresh_env_from_snapshot(snapshot: dict[str, Any], ctor: Callable[..., Any] | None = None) -> Any:
    from tau2.domains.mock.data_model import MockDB
    from tau2.domains.mock.user_data_model import MockUserDB

    ctor = ctor or _mock_ctor()
    return ctor(
        db=MockDB.model_validate(copy.deepcopy(snapshot["agent_db"])),
        user_db=MockUserDB.model_validate(copy.deepcopy(snapshot["user_db"])),
    )


def _apply_initial_state(env: Any, task: Any) -> None:
    """按官方 Environment.set_state 应用任务 initial_state（data/actions/history）。"""
    init = getattr(task, "initial_state", None)
    if init is None:
        env.set_state(None, None, [])
        return
    env.set_state(
        initialization_data=init.initialization_data,
        initialization_actions=init.initialization_actions,
        message_history=list(init.message_history or []),
    )


def scripted_actions(task: Any) -> list[RepoAction]:
    """脚本化 oracle：任务 gold actions 转本仓 tool_call 动作（无 LLM）。"""
    criteria = task.evaluation_criteria
    gold = list(criteria.actions or []) if criteria is not None else []
    return [RepoAction(type="tool_call", name=a.name, args=dict(a.arguments)) for a in gold]


def gold_official_hashes(task: Any, ctor: Callable[..., Any] | None = None) -> dict[str, Any]:
    """官方终态口径：全新真环境 set_state 后回放 gold actions 的官方双库 hash。"""
    ctor = ctor or _mock_ctor()
    env = ctor()
    _apply_initial_state(env, task)
    criteria = task.evaluation_criteria
    for action in (list(criteria.actions or []) if criteria is not None else []):
        env.make_tool_call(action.name, requestor=action.requestor, **dict(action.arguments))
    return official_hashes(env)


def repo_task_from_tau(task: Any, seed: int = 0, max_steps: int = 20,
                       ctor: Callable[..., Any] | None = None) -> RepoTask:
    """真 tau Task → 本仓 Task：handle 编基库快照，goal_state_ref 钉官方目标 hash。"""
    ctor = ctor or _mock_ctor()
    base_env = ctor()
    base_snapshot = snapshot_env(base_env)
    gold = gold_official_hashes(task, ctor)
    instructions = ""
    if getattr(task, "user_scenario", None) is not None:
        instructions = task.user_scenario.instructions or ""
    instruction = (task.ticket or instructions or "").strip()
    if not instruction:
        raise ValueError(f"任务 {task.id} 无 ticket/instructions，无法构成 repo instruction")
    return RepoTask(
        task_id=task.id,
        domain="mock",
        instruction=instruction,
        goal_state_ref=f"tau2-official-db-hash:{gold['agent_db_hash_official']}",
        reset_handle=make_reset_handle(seed, task.id, base_snapshot["agent_db"],
                                       base_snapshot["user_db"]),
        max_steps=max_steps,
    )


# ---------------------------------------------------------------------------
# recorder 协议环境：包装真 tau2 Environment
# ---------------------------------------------------------------------------
class TauRealEnv:
    """满足 recorder 的 reset(handle)/apply(action)/state_digest()/seed。

    apply 走官方 Environment.get_response(ToolCall)（含 sync_tools 与
    ToolMessage 序列化），并把 AssistantMessage/ToolMessage 追加进
    self.messages——官方终态判定器 EnvironmentEvaluator.calculate_reward
    需 full_trajectory 消息序列，本对象的消息即录制时的真实序列。
    工具执行报错（ToolMessage.error=True）在录制路径上升为异常，不静默。
    """

    def __init__(self, task: Any = None, seed: int = 0,
                 ctor: Callable[..., Any] | None = None) -> None:
        self._task = task
        self.seed = seed
        self._ctor = ctor
        self._env: Any = None
        self.messages: list[Any] = []
        self._counter = 0

    # -- 环境生命周期 ---------------------------------------------------
    def _new_env(self, handle_payload: dict[str, Any] | None) -> Any:
        if handle_payload is None:
            return (self._ctor or _mock_ctor())()
        return _fresh_env_from_snapshot(
            {"agent_db": handle_payload["agent_db"],
             "user_db": handle_payload["user_db"]},
            ctor=self._ctor)

    def reset(self, reset_handle: str) -> str:
        payload = parse_reset_handle(reset_handle)
        self.seed = payload["seed"]
        self._env = self._new_env(payload)
        if self._task is not None:
            _apply_initial_state(self._env, self._task)
        else:
            self._env.set_state(None, None, [])
        self.messages = []
        self._counter = 0
        return self.state_digest()

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("TauRealEnv 未 reset：先按 reset_handle 重置到初始状态")
        return self._env

    # -- recorder 协议 ----------------------------------------------------
    def state_digest(self) -> str:
        return canonical_state_digest(snapshot_env(self._require_env()))

    def snapshot(self) -> dict[str, Any]:
        return snapshot_env(self._require_env())

    def official_hashes(self) -> dict[str, Any]:
        return official_hashes(self._require_env())

    def _requestor_for(self, name: str) -> str:
        env = self._require_env()
        assistant_names = {t.name for t in env.get_tools()}
        if name in assistant_names:
            return "assistant"
        user_names = {t.name for t in env.get_user_tools()}
        if name in user_names:
            return "user"
        raise ValueError(
            f"工具 {name!r} 不在 mock 注册表（assistant={sorted(assistant_names)}, "
            f"user={sorted(user_names)}）")

    def apply(self, action: Any) -> str:
        """执行一步 RepoAction（tool_call），返回官方 ToolMessage.content 原文。"""
        env = self._require_env()  # 先守卫：未 reset 时不触发 tau2 导入错误掩盖真因
        from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
        if isinstance(action, dict):
            name = action.get("name")
            args = dict(action.get("args") or action.get("arguments") or {})
            req_override = action.get("requestor")
            if action.get("type") not in (None, "tool_call"):
                raise ValueError(f"TauRealEnv 只执行 tool_call 动作，实际: {action.get('type')!r}")
        else:
            name, args, req_override = action.name, dict(action.args or {}), None
            if action.type != "tool_call":
                raise ValueError(f"TauRealEnv 只执行 tool_call 动作，实际: {action.type!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"工具动作必须有 name，实际: {name!r}")
        requestor = req_override or self._requestor_for(name)
        self._counter += 1
        tool_call = ToolCall(id=f"call_{self._counter}", name=name,
                             arguments=args, requestor=requestor)
        response = env.get_response(tool_call)
        if requestor == "user":
            try:
                message: Any = UserMessage(role="user", tool_calls=[tool_call])
            except Exception:
                message = AssistantMessage(role="assistant", tool_calls=[tool_call])
        else:
            message = AssistantMessage(role="assistant", tool_calls=[tool_call])
        self.messages.append(message)
        self.messages.append(response)
        if response.error:
            raise RuntimeError(f"tau 工具调用失败 {name}({args}): {response.content}")
        return response.content


# ---------------------------------------------------------------------------
# 官方终态判定
# ---------------------------------------------------------------------------
def evaluate_official(task: Any, full_trajectory: list[Any],
                      ctor: Callable[..., Any] | None = None) -> dict[str, Any]:
    """官方 EnvironmentEvaluator.calculate_reward 判定（DB+ENV_ASSERTION 基）。

    该判定器内部另开 predicted/gold 两套真环境回放比对官方 DB hash 并跑
    env_assertions，与录制进程分离。NL_ASSERTION/COMMUNICATE/ACTION 基需
    另一路 evaluator（本任务 reward_basis 不含它们；含则在此显式标注未评）。
    """
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    ctor = ctor or _mock_ctor()
    info = EnvironmentEvaluator.calculate_reward(
        environment_constructor=ctor,
        task=task,
        full_trajectory=copy.deepcopy(full_trajectory),
    )
    breakdown: dict[str, Any] = {}
    for key, value in (info.reward_breakdown or {}).items():
        breakdown[getattr(key, "value", str(key))] = value
    basis = [getattr(b, "value", str(b)) for b in (info.reward_basis or [])]
    return {
        "verifier": "tau2-official-EnvironmentEvaluator",
        "reward": float(info.reward),
        "success": float(info.reward) == 1.0,
        "reward_basis": basis,
        "reward_breakdown": breakdown,
        "db_match": bool(info.db_check.db_match) if info.db_check else None,
        "db_reward": float(info.db_check.db_reward) if info.db_check else None,
        "env_assertions": [
            {"func_name": c.env_assertion.func_name, "met": bool(c.met),
             "reward": float(c.reward)}
            for c in (info.env_assertions or [])
        ],
        "unevaluated_basis_note": (
            "EnvironmentEvaluator 只评 DB/ENV_ASSERTION；本任务 basis 不含 "
            "NL_ASSERTION/COMMUNICATE/ACTION，故无未评项（若 basis 含之须另路评）"
            if set(basis) <= {"DB", "ENV_ASSERTION"} else
            "⚠️ basis 含 DB/ENV_ASSERTION 之外部未评项，本结果不完整"
        ),
    }
