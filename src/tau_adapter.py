"""τ²-bench mock 域「形状适配层」（降级路径，仅标准库）。

⚠️ 明确标注：形状适配 ≠ 真实接入（SHAPE_ADAPTER_NOT_REAL_INTEGRATION）。
本模块不 import tau2、不调用任何外部 LLM API、不需要密钥；它按在
sierra-research/tau2-bench commit ac0d50e 实测到的 mock 域形状重新实现：

- 域与工具：domains/mock/{environment,tools,user_tools,data_model}.py
  assistant 工具 create_task(WRITE)/get_users(READ)/update_task_status(WRITE)/
  transfer_to_human_agents(GENERIC)；user 工具 check_notifications(READ)/
  dismiss_notification(WRITE)；assert_* / add_notification 不是工具
  （无 @is_tool），只能经 run_env_function_call 调用（EnvAssertion）。
- 任务：data_model/tasks.py 的 Task{id, description, user_scenario{ticket},
  initial_state{initialization_data, initialization_actions, message_history},
  evaluation_criteria{actions, env_assertions, communicate_info,
  nl_assertions, reward_basis 默认 [DB, COMMUNICATE]}}、
  Action{action_id, requestor, name, arguments, info, compare_args}、
  EnvFunctionCall{env_type, func_name, arguments}、
  EnvAssertion(+assert_value=True, message)。
- 终态判定（evaluator_env.py 的 DB 基）：在新环境回放 gold actions 得到
  目标 DB hash，与被评环境 DB hash 比对；reward_basis 各分量相乘。
  本模块 evaluate_task() 与录制进程分离（内部另开新环境），不回写传入环境。

与真实 τ² 的对齐/缺口见 CONSISTENCY 与 consistency_report()。
真实接入（pip 装 pyproject 全依赖 + Python 3.12–3.13 + 冻结集）的前置清单
见 scripts/run_tau_adapter_demo.py 的 attempt_record 与 RESEARCH.md。
适配层包装本仓 MemoryWorkspace（DB 以 db.json 文件存于 memfs），故可被
recorder.record/replay 消费：reset(handle)/apply(action)/state_digest()/seed。
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from trajectory import Action as RepoAction
from trajectory import Task as RepoTask
from workspace_env import MemoryWorkspace

SHAPE_ADAPTER_NOT_REAL_INTEGRATION = "形状适配 ≠ 真实接入"
TAU2_REPO = "https://github.com/sierra-research/tau2-bench"
TAU2_PROBED_COMMIT = "ac0d50e8897c12788a52b16cf57cc1d148715637"

_HANDLE_PREFIX = "tau-adapter://v1/"
_DB_FILE = "db.json"


# ---------------------------------------------------------------------------
# τ² 形状：reward_basis / 动作 / 环境函数调用 / 断言 / 评测标准 / 初始状态
# ---------------------------------------------------------------------------
class RewardType(str, Enum):
    DB = "DB"
    ENV_ASSERTION = "ENV_ASSERTION"
    NL_ASSERTION = "NL_ASSERTION"
    ACTION = "ACTION"
    COMMUNICATE = "COMMUNICATE"


DEFAULT_REWARD_BASIS = [RewardType.DB, RewardType.COMMUNICATE]


def _require_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 必须是非空字符串，实际: {value!r}")
    return value


@dataclass
class TauAction:
    """对应 tau2.data_model.tasks.Action（gold 参考轨迹的一步工具调用）。"""

    action_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    requestor: str = "assistant"  # tau2 ToolRequestor: "assistant" | "user"
    info: str | None = None
    compare_args: list[str] | None = None

    def validate(self) -> None:
        _require_str(self.action_id, "action.action_id")
        _require_str(self.name, "action.name")
        if self.requestor not in ("assistant", "user"):
            raise ValueError(f"action.requestor 必须是 assistant|user，实际: {self.requestor!r}")
        if not isinstance(self.arguments, dict):
            raise ValueError("action.arguments 必须是对象")
        if self.compare_args is not None and not isinstance(self.compare_args, list):
            raise ValueError("action.compare_args 必须是列表或 None")

    def compare_with_tool_call(self, name: str, arguments: dict[str, Any]) -> bool:
        """对应真 Action.compare_with_tool_call：名同且 compare_args 子集相等。"""
        self.validate()
        if self.name != name:
            return False
        keys = list(arguments.keys()) if self.compare_args is None else self.compare_args
        if len(keys) == 0:
            return True
        return {k: arguments.get(k) for k in keys if k in arguments} == {
            k: v for k, v in self.arguments.items() if k in keys
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "requestor": self.requestor,
            "name": self.name,
            "arguments": dict(self.arguments),
            "info": self.info,
            "compare_args": list(self.compare_args) if self.compare_args is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TauAction":
        if not isinstance(data, dict):
            raise ValueError(f"TauAction 必须是对象，实际: {type(data).__name__}")
        action = cls(
            action_id=data["action_id"],
            name=data["name"],
            arguments=dict(data.get("arguments") or {}),
            requestor=data.get("requestor") or "assistant",
            info=data.get("info"),
            compare_args=data.get("compare_args"),
        )
        action.validate()
        return action

    def to_repo_action(self) -> RepoAction:
        return RepoAction(type="tool_call", name=self.name, args=dict(self.arguments))


@dataclass
class EnvFunctionCall:
    """对应 tau2 EnvFunctionCall：对 assistant/user 工具包函数的调用。"""

    env_type: str  # "assistant" | "user"
    func_name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.env_type not in ("assistant", "user"):
            raise ValueError(f"env_type 必须是 assistant|user，实际: {self.env_type!r}")
        _require_str(self.func_name, "func_name")
        if not isinstance(self.arguments, dict):
            raise ValueError("arguments 必须是对象")

    def to_dict(self) -> dict[str, Any]:
        return {"env_type": self.env_type, "func_name": self.func_name,
                "arguments": dict(self.arguments)}

    @classmethod
    def from_dict(cls, data: Any) -> "EnvFunctionCall":
        call = cls(env_type=data["env_type"], func_name=data["func_name"],
                   arguments=dict(data.get("arguments") or {}))
        call.validate()
        return call


@dataclass
class EnvAssertion(EnvFunctionCall):
    """对应 tau2 EnvAssertion（+assert_value=True, message=None）。"""

    assert_value: bool = True
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({"assert_value": self.assert_value, "message": self.message})
        return data

    @classmethod
    def from_dict(cls, data: Any) -> "EnvAssertion":
        call = cls(env_type=data["env_type"], func_name=data["func_name"],
                   arguments=dict(data.get("arguments") or {}),
                   assert_value=data.get("assert_value", True),
                   message=data.get("message"))
        call.validate()
        return call


@dataclass
class EvaluationCriteria:
    actions: list[TauAction] | None = None
    env_assertions: list[EnvAssertion] | None = None
    communicate_info: list[str] | None = None
    nl_assertions: list[str] | None = None
    reward_basis: list[RewardType] = field(default_factory=lambda: list(DEFAULT_REWARD_BASIS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [a.to_dict() for a in self.actions] if self.actions is not None else None,
            "env_assertions": [a.to_dict() for a in self.env_assertions] if self.env_assertions is not None else None,
            "communicate_info": list(self.communicate_info) if self.communicate_info is not None else None,
            "nl_assertions": list(self.nl_assertions) if self.nl_assertions is not None else None,
            "reward_basis": [r.value for r in self.reward_basis],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "EvaluationCriteria":
        if data is None:
            return cls()
        return cls(
            actions=[TauAction.from_dict(a) for a in data["actions"]] if data.get("actions") is not None else None,
            env_assertions=[EnvAssertion.from_dict(a) for a in data["env_assertions"]] if data.get("env_assertions") is not None else None,
            communicate_info=list(data["communicate_info"]) if data.get("communicate_info") is not None else None,
            nl_assertions=list(data["nl_assertions"]) if data.get("nl_assertions") is not None else None,
            reward_basis=[RewardType(v) for v in data["reward_basis"]] if data.get("reward_basis") is not None else list(DEFAULT_REWARD_BASIS),
        )


@dataclass
class InitializationData:
    """对应 tau2 InitializationData：agent/user 环境的初始数据更新（整表替换语义）。"""

    agent_data: dict[str, Any] | None = None
    user_data: dict[str, Any] | None = None


@dataclass
class InitialState:
    initialization_data: InitializationData | None = None
    initialization_actions: list[EnvFunctionCall] | None = None
    # message_history 在真实 τ² 里参与环境/编排状态恢复；适配层不支持（见缺口）。
    message_history: list[Any] | None = None


@dataclass
class TauTask:
    """对应 tau2.data_model.tasks.Task 的子集（去掉 issues/required_documents 等）。"""

    id: str
    ticket: str  # solo 模式的任务描述（真实字段名 ticket）
    user_instructions: str = ""
    initial_state: InitialState | None = None
    evaluation_criteria: EvaluationCriteria | None = None

    def criteria(self) -> EvaluationCriteria:
        return self.evaluation_criteria or EvaluationCriteria()

    def to_dict(self) -> dict[str, Any]:
        init = None
        if self.initial_state is not None:
            init = {
                "initialization_data": (
                    {"agent_data": self.initial_state.initialization_data.agent_data,
                     "user_data": self.initial_state.initialization_data.user_data}
                    if self.initial_state.initialization_data else None
                ),
                "initialization_actions": (
                    [a.to_dict() for a in self.initial_state.initialization_actions]
                    if self.initial_state.initialization_actions is not None else None
                ),
                "message_history": self.initial_state.message_history,
            }
        return {
            "id": self.id,
            "ticket": self.ticket,
            "user_scenario": {"instructions": self.user_instructions},
            "initial_state": init,
            "evaluation_criteria": self.criteria().to_dict(),
            "shape_adapter_not_real_integration": SHAPE_ADAPTER_NOT_REAL_INTEGRATION,
        }


# ---------------------------------------------------------------------------
# 域规格（DomainSpec）：工具注册表，对 τ² @is_tool(ToolType) 注册表
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSpec:
    name: str
    tool_type: str  # READ | WRITE | GENERIC（tau2 ToolType）
    mutates_state: bool
    owner: str = "assistant"  # assistant | user


MOCK_ASSISTANT_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("create_task", "WRITE", True),
    ToolSpec("get_users", "READ", False),
    ToolSpec("update_task_status", "WRITE", True),
    ToolSpec("transfer_to_human_agents", "GENERIC", False),
)
MOCK_USER_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("check_notifications", "READ", False, owner="user"),
    ToolSpec("dismiss_notification", "WRITE", True, owner="user"),
)
# 非工具函数（无 @is_tool），仅供 initialization_actions / env_assertions
MOCK_ENV_FUNCTIONS: tuple[str, ...] = (
    "assert_number_of_tasks", "assert_task_status",  # assistant 包
    "add_notification", "assert_notification_status",  # user 包
)


@dataclass(frozen=True)
class DomainSpec:
    domain_name: str
    tools: tuple[ToolSpec, ...]
    user_tools: tuple[ToolSpec, ...]
    env_functions: tuple[str, ...]
    policy_ref: str = ""


def mock_domain_spec() -> DomainSpec:
    return DomainSpec(
        domain_name="mock",
        tools=MOCK_ASSISTANT_TOOLS,
        user_tools=MOCK_USER_TOOLS,
        env_functions=MOCK_ENV_FUNCTIONS,
        policy_ref="data/tau2/domains/mock/policy.md（真实仓内文件，适配层不读取）",
    )


def default_mock_db() -> dict[str, Any]:
    """与克隆仓 data/tau2/domains/mock/db.json 逐字同形的初始 agent DB。"""
    return {
        "tasks": {"task_1": {"task_id": "task_1", "title": "Test task",
                             "description": "A test task", "status": "pending"}},
        "users": {"user_1": {"user_id": "user_1", "name": "Test User", "tasks": ["task_1"]}},
    }


def default_mock_user_db() -> dict[str, Any]:
    """与克隆仓 user_db.json 逐字同形的初始 user DB。"""
    return {"notifications": {"notif_1": {
        "notification_id": "notif_1",
        "message": "Task 'Test task' has been assigned to you.",
        "status": "unread", "task_id": "task_1"}}}


# ---------------------------------------------------------------------------
# 适配环境：包装 MemoryWorkspace，DB 存为 memfs 里的 db.json
# ---------------------------------------------------------------------------
def make_adapter_handle(seed: int, agent_db: dict[str, Any], user_db: dict[str, Any]) -> str:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed 必须是整数，实际: {seed!r}")
    payload = json.dumps(
        {"kind": "tau-adapter", "version": 1, "seed": seed,
         "agent_db": agent_db, "user_db": user_db},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return _HANDLE_PREFIX + base64.urlsafe_b64encode(payload).decode("ascii")


def parse_adapter_handle(handle: str) -> tuple[int, dict[str, Any], dict[str, Any]]:
    if not isinstance(handle, str) or not handle.strip():
        raise ValueError("reset_handle 缺失：适配环境不可重置、不可回放")
    if not handle.startswith(_HANDLE_PREFIX):
        raise ValueError(f"不支持的 reset_handle 前缀（期望 {_HANDLE_PREFIX!r}）: {handle[:40]!r}")
    try:
        payload = json.loads(base64.urlsafe_b64decode(
            handle[len(_HANDLE_PREFIX):].encode("ascii")).decode("utf-8"))
    except Exception as error:
        raise ValueError(f"reset_handle 解码失败: {error}") from error
    if not isinstance(payload, dict) or payload.get("kind") != "tau-adapter":
        raise ValueError("reset_handle 内容不是 tau-adapter 句柄")
    seed, agent_db, user_db = payload.get("seed"), payload.get("agent_db"), payload.get("user_db")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("reset_handle 中 seed 必须是整数")
    if not isinstance(agent_db, dict) or not isinstance(user_db, dict):
        raise ValueError("reset_handle 中 agent_db/user_db 必须是对象")
    return seed, copy.deepcopy(agent_db), copy.deepcopy(user_db)


def initial_env_for_task(task: TauTask, seed: int = 0,
                         base_agent_db: dict[str, Any] | None = None,
                         base_user_db: dict[str, Any] | None = None) -> "AdapterEnv":
    """按 tau 初始状态建环境：默认 DB ← initialization_data ← initialization_actions。

    这是真实 Environment.set_state(initialization_data, initialization_actions, ...)
    的形状子集；message_history 不支持（非空则显式报错，不静默忽略）。
    """
    if task.initial_state and task.initial_state.message_history:
        raise ValueError("message_history 恢复未实现（形状缺口）：适配层拒绝静默吞掉初始对话史")
    agent_db = copy.deepcopy(base_agent_db or default_mock_db())
    user_db = copy.deepcopy(base_user_db or default_mock_user_db())
    init = task.initial_state
    if init and init.initialization_data:
        if init.initialization_data.agent_data:
            for key, value in init.initialization_data.agent_data.items():
                agent_db[key] = copy.deepcopy(value)
        if init.initialization_data.user_data:
            for key, value in init.initialization_data.user_data.items():
                user_db[key] = copy.deepcopy(value)
    env = AdapterEnv(agent_db=agent_db, user_db=user_db, seed=seed)
    if init and init.initialization_actions:
        for call in init.initialization_actions:
            env.run_env_function_call(call)
    return env


class AdapterEnv:
    """τ² mock 形状环境；同时满足 recorder 协议（reset/apply/state_digest/seed）。

    工具语义逐条对齐真实 MockTools/MockUserTools 的实现（含 task_id 按
    len(tasks)+1 生成的原样行为），但状态不是 pydantic DB 对象而是字典，
    参数校验为手写检查（真实仓由 pydantic 模型校验）——见缺口清单。
    """

    domain_name = "mock"

    def __init__(self, agent_db: dict[str, Any] | None = None,
                 user_db: dict[str, Any] | None = None, seed: int = 0) -> None:
        self.seed = seed
        self._spec = mock_domain_spec()
        self._ws = MemoryWorkspace(seed=seed)
        self._store({"agent_db": copy.deepcopy(agent_db or default_mock_db()),
                     "user_db": copy.deepcopy(user_db or default_mock_user_db())})
        self._initial_handle = make_adapter_handle(
            seed, self._load()["agent_db"], self._load()["user_db"])

    # -- memfs 底层 -------------------------------------------------------
    def _store(self, state: dict[str, Any]) -> None:
        self._ws.files[_DB_FILE] = json.dumps(state, sort_keys=True,
                                              ensure_ascii=False, separators=(",", ":"))
        self._ws.seed = self.seed

    def _load(self) -> dict[str, Any]:
        return json.loads(self._ws.files[_DB_FILE])

    def agent_db(self) -> dict[str, Any]:
        return copy.deepcopy(self._load()["agent_db"])

    def user_db(self) -> dict[str, Any]:
        return copy.deepcopy(self._load()["user_db"])

    def get_db_hash(self) -> str:
        """τ 形状的 DB hash：agent DB 规范序列化 sha256（真仓为 pydantic hash，值不可互比）。"""
        canonical = json.dumps(self.agent_db(), sort_keys=True,
                               ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get_user_db_hash(self) -> str:
        canonical = json.dumps(self.user_db(), sort_keys=True,
                               ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def state_digest(self) -> str:
        return self._ws.state_digest()

    def digest(self) -> str:
        return self.state_digest()

    def reset(self, reset_handle: str) -> str:
        seed, agent_db, user_db = parse_adapter_handle(reset_handle)
        self.seed = seed
        self._store({"agent_db": agent_db, "user_db": user_db})
        return self.state_digest()

    def initial_handle(self) -> str:
        return make_adapter_handle(self.seed, self._load()["agent_db"], self._load()["user_db"])

    # -- τ 工具面 ----------------------------------------------------------
    def get_tools(self) -> list[ToolSpec]:
        return list(self._spec.tools)

    def get_user_tools(self) -> list[ToolSpec]:
        return list(self._spec.user_tools)

    def use_tool(self, name: str, **kwargs: Any) -> Any:
        return self._call_tool("assistant", name, kwargs)

    def use_user_tool(self, name: str, **kwargs: Any) -> Any:
        return self._call_tool("user", name, kwargs)

    def make_tool_call(self, name: str, requestor: str = "assistant", **kwargs: Any) -> Any:
        if requestor not in ("assistant", "user"):
            raise ValueError(f"Invalid requestor: {requestor!r}")
        return self._call_tool(requestor, name, kwargs)

    def run_env_function_call(self, call: EnvFunctionCall) -> Any:
        call.validate() if isinstance(call, EnvFunctionCall) else None
        if isinstance(call, dict):
            call = EnvFunctionCall.from_dict(call)
        return self._env_function(call.env_type, call.func_name, dict(call.arguments))

    def run_env_assertion(self, assertion: EnvAssertion) -> bool:
        if isinstance(assertion, dict):
            assertion = EnvAssertion.from_dict(assertion)
        result = self.run_env_function_call(assertion)
        if not isinstance(result, bool):
            raise ValueError(f"{assertion.func_name} 返回 {type(result).__name__} 而非 bool")
        passed = result == assertion.assert_value
        if not passed:
            raise AssertionError(assertion.message or f"Assertion failed: {assertion.func_name}")
        return passed

    def _env_function(self, env_type: str, func_name: str, args: dict[str, Any]) -> Any:
        state = self._load()
        agent_db, user_db = state["agent_db"], state["user_db"]
        if env_type == "assistant" and func_name == "assert_number_of_tasks":
            user_id, expected = args.get("user_id"), args.get("expected_number")
            if user_id not in agent_db.get("users", {}):
                raise ValueError(f"User {user_id} not found")
            return len(agent_db["users"][user_id]["tasks"]) == expected
        if env_type == "assistant" and func_name == "assert_task_status":
            task_id = args.get("task_id")
            if task_id not in agent_db.get("tasks", {}):
                raise ValueError(f"Task {task_id} not found")
            return agent_db["tasks"][task_id]["status"] == args.get("expected_status")
        if env_type == "user" and func_name == "add_notification":
            notif = {"notification_id": args.get("notification_id"),
                     "message": args.get("message"), "status": "unread",
                     "task_id": args.get("task_id")}
            user_db.setdefault("notifications", {})[notif["notification_id"]] = notif
            self._store(state)
            return copy.deepcopy(notif)
        if env_type == "user" and func_name == "assert_notification_status":
            nid = args.get("notification_id")
            if nid not in user_db.get("notifications", {}):
                raise ValueError(f"Notification {nid} not found")
            return user_db["notifications"][nid]["status"] == args.get("expected_status")
        raise ValueError(f"未知环境函数: {env_type}.{func_name}（工具请走 use_tool）")

    def _call_tool(self, owner: str, name: str, args: dict[str, Any]) -> Any:
        registry = self._spec.tools if owner == "assistant" else self._spec.user_tools
        if name not in {t.name for t in registry}:
            raise ValueError(f"{owner} 工具不存在: {name!r}（注册表: {sorted(t.name for t in registry)}）")
        state = self._load()
        agent_db, user_db = state["agent_db"], state["user_db"]
        result: Any
        if name == "create_task":
            user_id, title = args.get("user_id"), args.get("title")
            if user_id not in agent_db.get("users", {}):
                raise ValueError(f"User {user_id} not found")
            task_id = f"task_{len(agent_db['tasks']) + 1}"  # 与真 MockTools 原样一致（含潜在覆写行为）
            task = {"task_id": task_id, "title": title,
                    "description": args.get("description"), "status": "pending"}
            agent_db["tasks"][task_id] = task
            agent_db["users"][user_id]["tasks"].append(task_id)
            result = copy.deepcopy(task)
        elif name == "get_users":
            result = copy.deepcopy(list(agent_db.get("users", {}).values()))
        elif name == "update_task_status":
            task_id = args.get("task_id")
            if task_id not in agent_db.get("tasks", {}):
                raise ValueError(f"Task {task_id} not found")
            if args.get("status") not in ("pending", "completed"):
                raise ValueError(f"status 必须是 pending|completed，实际: {args.get('status')!r}")
            agent_db["tasks"][task_id]["status"] = args["status"]
            result = copy.deepcopy(agent_db["tasks"][task_id])
        elif name == "transfer_to_human_agents":
            result = "Transfer successful"
        elif name == "check_notifications":
            result = copy.deepcopy(list(user_db.get("notifications", {}).values()))
        elif name == "dismiss_notification":
            nid = args.get("notification_id")
            if nid not in user_db.get("notifications", {}):
                raise ValueError(f"Notification {nid} not found")
            user_db["notifications"][nid]["status"] = "read"
            result = f"Notification {nid} dismissed"
        else:  # registry 已挡，理论不可达
            raise ValueError(f"未实现工具: {name!r}")
        self._store(state)
        return result

    # -- recorder 协议 ------------------------------------------------------
    def apply(self, action: Any) -> str:
        """执行 RepoAction（tool_call），返回观察原文（JSON 序列化结果）。"""
        if isinstance(action, dict):
            name, args = action.get("name"), dict(action.get("args") or action.get("arguments") or {})
            requestor = action.get("requestor") or "assistant"
            if action.get("type") not in (None, "tool_call"):
                raise ValueError(f"适配环境只执行 tool_call 动作，实际: {action.get('type')!r}")
        else:
            if getattr(action, "type", None) not in ("tool_call", "noop"):
                raise ValueError(f"适配环境只执行 tool_call/noop，实际: {getattr(action, 'type', None)!r}")
            name, args, requestor = action.name, dict(action.args or {}), "assistant"
        if not isinstance(name, str) or not name:
            raise ValueError(f"工具动作必须有 name，实际: {name!r}")
        # 本仓 Action 无 requestor 字段：按真 Environment solo 模式回退——
        # assistant 工具查不到时允许走 user 工具包（make_tool_call 本体仍严格分包）。
        if requestor == "assistant" and name not in {t.name for t in self._spec.tools} \
                and name in {t.name for t in self._spec.user_tools}:
            requestor = "user"
        result = self.make_tool_call(name, requestor=requestor, **args)
        return json.dumps(result, ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# 任务转换（tau Task → 本仓 Task）与独立终态判定
# ---------------------------------------------------------------------------
def target_db_hash(task: TauTask, seed: int = 0,
                   base_agent_db: dict[str, Any] | None = None,
                   base_user_db: dict[str, Any] | None = None) -> str:
    """在全新环境回放 gold actions 得到目标 DB hash（evaluator_env 的 gold 路径）。"""
    env = initial_env_for_task(task, seed=seed, base_agent_db=base_agent_db, base_user_db=base_user_db)
    for action in task.criteria().actions or []:
        env.make_tool_call(action.name, requestor=action.requestor, **dict(action.arguments))
    return env.get_db_hash()


def to_repo_task(task: TauTask, seed: int = 0, max_steps: int = 20,
                 base_agent_db: dict[str, Any] | None = None,
                 base_user_db: dict[str, Any] | None = None) -> RepoTask:
    """tau Task → 本仓轨迹 Task。reset_handle 编码初始 DB，goal_state_ref 为目标 hash。"""
    env = initial_env_for_task(task, seed=seed, base_agent_db=base_agent_db, base_user_db=base_user_db)
    instruction = task.ticket or task.user_instructions
    _require_str(instruction, "task.ticket/user_instructions")
    return RepoTask(
        task_id=task.id,
        domain="mock",
        instruction=instruction,
        goal_state_ref=f"tau-db-hash:{target_db_hash(task, seed=seed, base_agent_db=base_agent_db, base_user_db=base_user_db)}",
        reset_handle=env.initial_handle(),
        max_steps=max_steps,
    )


def evaluate_task(task: TauTask, agent_calls: list[tuple[str, dict[str, Any]]],
                  agent_messages: list[str] | None = None, seed: int = 0,
                  base_agent_db: dict[str, Any] | None = None,
                  base_user_db: dict[str, Any] | None = None,
                  predicted_env: AdapterEnv | None = None) -> dict[str, Any]:
    """独立终态判定（与录制分离）：新建 gold/predicted 环境算 reward_basis 各分量之积。

    agent_calls 为 [(工具名, 参数)] 的被评轨迹（requestor 默认 assistant，
    元组可为 (requestor, 名, 参数) 三元）。predicted_env 传入时表示被评环境
    已执行完毕，直接用其 DB（判定过程不改动传入环境的状态）。
    NL_ASSERTION 需要 LLM judge，本环境无密钥不评：basis 含它则该分量记
    null 且整体不可通过（显式失败，不冒充）。
    """
    criteria = task.criteria()
    gold_hash = target_db_hash(task, seed=seed, base_agent_db=base_agent_db, base_user_db=base_user_db)
    if predicted_env is not None:
        predicted_hash = predicted_env.get_db_hash()
        predicted_calls = list(agent_calls)
    else:
        env = initial_env_for_task(task, seed=seed, base_agent_db=base_agent_db, base_user_db=base_user_db)
        predicted_calls = list(agent_calls)
        for entry in predicted_calls:
            if len(entry) == 3:
                requestor, name, args = entry
            else:
                requestor, name, args = "assistant", entry[0], entry[1]
            env.make_tool_call(name, requestor=requestor, **dict(args))
        predicted_hash = env.get_db_hash()
        predicted_env = env
    components: dict[str, Any] = {}
    for basis in criteria.reward_basis:
        if basis is RewardType.DB:
            components["DB"] = predicted_hash == gold_hash
        elif basis is RewardType.ENV_ASSERTION:
            ok = True
            for assertion in criteria.env_assertions or []:
                try:
                    if not predicted_env.run_env_assertion(assertion):
                        ok = False
                except AssertionError:
                    ok = False
            components["ENV_ASSERTION"] = ok
        elif basis is RewardType.COMMUNICATE:
            text = "\n".join(agent_messages or [])
            components["COMMUNICATE"] = all(s in text for s in (criteria.communicate_info or []))
        elif basis is RewardType.ACTION:
            ok = True
            for gold in criteria.actions or []:
                matched = False
                for entry in predicted_calls:
                    name, args = (entry[1], entry[2]) if len(entry) == 3 else (entry[0], entry[1])
                    if gold.compare_with_tool_call(name, dict(args)):
                        matched = True
                        break
                ok = ok and matched
            components["ACTION"] = ok
        elif basis is RewardType.NL_ASSERTION:
            components["NL_ASSERTION"] = None  # 无 LLM judge：显式不可评
    values = list(components.values())
    success = all(v is True for v in values) and len(values) > 0
    return {
        "reward": 1.0 if success else 0.0,
        "success": success,
        "verifier": "tau-shape-db-hash-v1",
        "components": components,
        "gold_db_hash": gold_hash,
        "predicted_db_hash": predicted_hash,
        "reward_basis": [b.value for b in criteria.reward_basis],
        "note": SHAPE_ADAPTER_NOT_REAL_INTEGRATION,
    }


# ---------------------------------------------------------------------------
# 一致性结论（哪些与 τ² 对齐、哪些缺口）
# ---------------------------------------------------------------------------
CONSISTENCY: dict[str, Any] = {
    "probed_commit": TAU2_PROBED_COMMIT,
    "label": SHAPE_ADAPTER_NOT_REAL_INTEGRATION,
    "aligned": [
        "域 mock：assistant 工具 create_task/get_users/update_task_status/transfer_to_human_agents 与 user 工具 check_notifications/dismiss_notification 的名称与 READ/WRITE/GENERIC 分类（domains/mock/tools.py、user_tools.py 的 @is_tool 注册）",
        "Task 形状：id/ticket/user_scenario.instructions/initial_state/evaluation_criteria（data_model/tasks.py Task）",
        "Action 形状：action_id/requestor/name/arguments/info/compare_args，compare_with_tool_call 的子集比对语义",
        "EvaluationCriteria 形状与 reward_basis 默认 [DB, COMMUNICATE]；EnvFunctionCall/EnvAssertion(env_type/func_name/arguments/assert_value/message) 形状",
        "终态判定形状：新环境回放 gold actions 得目标 DB hash 再比对（evaluator_env.py DB 基）；assert_* 不是工具、只能经 EnvAssertion 调用",
        "初始 DB 逐字对齐克隆仓 data/tau2/domains/mock/db.json 与 user_db.json；create_task 按 len(tasks)+1 生成 task_id 的原样行为",
        "重置语义形状：全新环境 + 初始状态 + 同动作序列 ⇒ 同 DB hash（/tmp 桩探针实测：create_task 后 hash 确定性复现）",
    ],
    "gaps": [
        "无真实 DB 状态机：状态是字典而非 pydantic MockDB/MockUserDB，无模型校验/序列化器（参数错只在手写检查处报错，错误消息与真仓不同）",
        "DB hash 值不可与真仓互比：真仓 get_pydantic_hash 基于 pydantic 模型序列化，本层为字典规范 JSON sha256（只保证层内自洽）",
        "无冻结集：克隆仓 mock 域仅 10 个任务（tasks.json，split base 全含）；档案 §4 的 text-v1 每域 50 题指 airline/retail/telecom，mock 不在其中；适配层只注册与真任务同形的 2 个自建任务，不冒充冻结集",
        "无真实接入：官方 import 需 pyproject 全依赖（litellm/pandas/loguru/docstring_parser/deepdiff/addict/toml/typer 等）且 requires-python >=3.12,<3.14，本机 Python 3.14.4 且 8 件缺失，未 pip 大装",
        "message_history 不支持（InitialState 非空则显式报错）；initialization_data 为整表替换赋值而非真仓的深层校验更新",
        "无对话编排：无 user simulator/orchestrator/transcript，communicate_info 只能对传入文本子串匹配，NL_ASSERTION 无 LLM judge（记 null 显式失败）",
        "工具返回为 JSON 原文字符串（recorder observation），真仓 Tool 对象含 openai_schema/docstring 解析签名，本层 ToolSpec 只有名/类型/是否改状态",
    ],
}


def consistency_report() -> dict[str, Any]:
    return copy.deepcopy(CONSISTENCY)
