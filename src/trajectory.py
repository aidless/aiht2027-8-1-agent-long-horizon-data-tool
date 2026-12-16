"""轨迹 schema（dataclass 实现，仅标准库）。

字段与交换格式按深挖档案 agent-data-eval-cluster.md §2：
trajectory_id / schema_version / task{task_id, domain, instruction,
goal_state_ref, reset_handle, max_steps} /
steps[]{step_id, actor, action, observation, state_digest_before,
state_digest_after, timestamp} / outcome / annotations / provenance。

硬门（档案 §2/§3.1）：reset_handle 必填——无重置句柄的轨迹不得进入
评测集（不可回放、不可注入故障，等同无数据）。校验在 validate() /
from_dict() / write_jsonl() 处统一执行，缺句柄一律拒绝。

导出格式为 JSONL（一行一轨迹，步为数组），字段增删只走
schema_version 递增，旧字段不静默改义。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

ACTORS = frozenset({"user", "agent", "env", "judge"})
ACTION_TYPES = frozenset({"tool_call", "utterance", "answer", "noop"})
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


class TrajectoryValidationError(ValueError):
    """轨迹 schema 校验失败（缺字段 / reset_handle 缺失 / digest 格式错等）。"""


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and bool(_DIGEST_RE.match(value))


@dataclass
class Action:
    """单步动作：type 为 tool_call|utterance|answer|noop，name 为工具名（可选）。"""

    type: str
    name: str | None = None
    args: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.type, str) or self.type not in ACTION_TYPES:
            raise TrajectoryValidationError(
                f"action.type 必须是 {sorted(ACTION_TYPES)} 之一，实际: {self.type!r}"
            )
        if self.name is not None and not isinstance(self.name, str):
            raise TrajectoryValidationError(f"action.name 必须是字符串或 None，实际: {self.name!r}")
        if not isinstance(self.args, dict):
            raise TrajectoryValidationError(f"action.args 必须是对象，实际: {type(self.args).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "name": self.name, "args": dict(self.args)}

    @classmethod
    def from_dict(cls, data: Any) -> "Action":
        if not isinstance(data, dict):
            raise TrajectoryValidationError(f"action 必须是对象，实际: {type(data).__name__}")
        if "type" not in data:
            raise TrajectoryValidationError("action 缺字段 type")
        action = cls(
            type=data["type"],
            name=data.get("name"),
            args=dict(data.get("args") or {}),
        )
        action.validate()
        return action


@dataclass
class Step:
    """轨迹单步：动作 + 环境回显原文 + 前后状态指纹 + 时间戳。"""

    step_id: int
    actor: str
    action: Action
    observation: str
    state_digest_before: str
    state_digest_after: str
    timestamp: str

    def validate(self) -> None:
        if isinstance(self.step_id, bool) or not isinstance(self.step_id, int) or self.step_id < 0:
            raise TrajectoryValidationError(f"step.step_id 必须是非负整数，实际: {self.step_id!r}")
        if self.actor not in ACTORS:
            raise TrajectoryValidationError(f"step.actor 必须是 {sorted(ACTORS)} 之一，实际: {self.actor!r}")
        if not isinstance(self.action, Action):
            raise TrajectoryValidationError("step.action 必须是 Action 对象")
        self.action.validate()
        if not isinstance(self.observation, str):
            raise TrajectoryValidationError("step.observation 必须是字符串（存环境回显原文）")
        for label in ("state_digest_before", "state_digest_after"):
            if not _is_digest(getattr(self, label)):
                raise TrajectoryValidationError(
                    f"step.{label} 必须是 64 位小写十六进制 sha256，实际: {getattr(self, label)!r}"
                )
        if not isinstance(self.timestamp, str) or not self.timestamp.strip():
            raise TrajectoryValidationError("step.timestamp 必须是非空字符串")

    @property
    def is_complete(self) -> bool:
        """三元组完整：action 合法 + observation 非空 + 前后 digest 均为合法 sha256。"""
        try:
            self.action.validate()
        except TrajectoryValidationError:
            return False
        return (
            isinstance(self.observation, str)
            and self.observation != ""
            and _is_digest(self.state_digest_before)
            and _is_digest(self.state_digest_after)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "actor": self.actor,
            "action": self.action.to_dict(),
            "observation": self.observation,
            "state_digest_before": self.state_digest_before,
            "state_digest_after": self.state_digest_after,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Step":
        if not isinstance(data, dict):
            raise TrajectoryValidationError(f"step 必须是对象，实际: {type(data).__name__}")
        for required in ("step_id", "actor", "action", "observation",
                         "state_digest_before", "state_digest_after", "timestamp"):
            if required not in data:
                raise TrajectoryValidationError(f"step 缺字段 {required}")
        step = cls(
            step_id=data["step_id"],
            actor=data["actor"],
            action=Action.from_dict(data["action"]),
            observation=data["observation"],
            state_digest_before=data["state_digest_before"],
            state_digest_after=data["state_digest_after"],
            timestamp=data["timestamp"],
        )
        step.validate()
        return step


@dataclass
class Task:
    """任务定义。reset_handle 为可重置句柄（如 memfs://v1/<b64>、docker digest+seed）。"""

    task_id: str
    domain: str
    instruction: str
    goal_state_ref: str
    reset_handle: str | None
    max_steps: int

    def validate(self, *, require_reset_handle: bool = True) -> None:
        for label in ("task_id", "domain", "instruction", "goal_state_ref"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise TrajectoryValidationError(f"task.{label} 必须是非空字符串，实际: {value!r}")
        if require_reset_handle and (not isinstance(self.reset_handle, str) or not self.reset_handle.strip()):
            raise TrajectoryValidationError(
                "task.reset_handle 缺失：无重置句柄的轨迹不得进入评测集（不可回放、不可注入故障）"
            )
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 0:
            raise TrajectoryValidationError(f"task.max_steps 必须是非负整数，实际: {self.max_steps!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "instruction": self.instruction,
            "goal_state_ref": self.goal_state_ref,
            "reset_handle": self.reset_handle,
            "max_steps": self.max_steps,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Task":
        if not isinstance(data, dict):
            raise TrajectoryValidationError(f"task 必须是对象，实际: {type(data).__name__}")
        for required in ("task_id", "domain", "instruction", "goal_state_ref", "reset_handle", "max_steps"):
            if required not in data:
                raise TrajectoryValidationError(f"task 缺字段 {required}")
        task = cls(
            task_id=data["task_id"],
            domain=data["domain"],
            instruction=data["instruction"],
            goal_state_ref=data["goal_state_ref"],
            reset_handle=data["reset_handle"],
            max_steps=data["max_steps"],
        )
        task.validate()
        return task


@dataclass
class Outcome:
    """终态判定，与录制进程分离（verifier 独立于录制方）。"""

    reward: float | None = None
    verifier: str = ""
    success: bool | None = None

    def validate(self) -> None:
        if not isinstance(self.verifier, str):
            raise TrajectoryValidationError("outcome.verifier 必须是字符串")
        if self.reward is not None and not isinstance(self.reward, (int, float)):
            raise TrajectoryValidationError(f"outcome.reward 必须是数字或 null，实际: {self.reward!r}")
        if self.success is not None and not isinstance(self.success, bool):
            raise TrajectoryValidationError(f"outcome.success 必须是布尔或 null，实际: {self.success!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"reward": self.reward, "verifier": self.verifier, "success": self.success}

    @classmethod
    def from_dict(cls, data: Any) -> "Outcome":
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise TrajectoryValidationError(f"outcome 必须是对象，实际: {type(data).__name__}")
        outcome = cls(
            reward=data.get("reward"),
            verifier=data.get("verifier") or "",
            success=data.get("success"),
        )
        outcome.validate()
        return outcome


@dataclass
class Annotations:
    error_step: int | None = None
    error_type: str | None = None
    evidence_step_ids: list[int] = field(default_factory=list)
    annotator: str = "rule:unannotated"

    def validate(self) -> None:
        if not isinstance(self.evidence_step_ids, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) for x in self.evidence_step_ids
        ):
            raise TrajectoryValidationError("annotations.evidence_step_ids 必须是整数列表")
        if not isinstance(self.annotator, str) or not self.annotator.strip():
            raise TrajectoryValidationError("annotations.annotator 必须是非空字符串")

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_step": self.error_step,
            "error_type": self.error_type,
            "evidence_step_ids": list(self.evidence_step_ids),
            "annotator": self.annotator,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Annotations":
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise TrajectoryValidationError(f"annotations 必须是对象，实际: {type(data).__name__}")
        ann = cls(
            error_step=data.get("error_step"),
            error_type=data.get("error_type"),
            evidence_step_ids=list(data.get("evidence_step_ids") or []),
            annotator=data.get("annotator") or "rule:unannotated",
        )
        ann.validate()
        return ann


@dataclass
class Provenance:
    agent_model: str = "unknown"
    user_model: str = "rule:scripted"
    seed: int = 0
    env_image_digest: str = "local:memfs-v1"

    def validate(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TrajectoryValidationError(f"provenance.seed 必须是整数，实际: {self.seed!r}")
        for label in ("agent_model", "user_model", "env_image_digest"):
            if not isinstance(getattr(self, label), str) or not getattr(self, label).strip():
                raise TrajectoryValidationError(f"provenance.{label} 必须是非空字符串")

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_model": self.agent_model,
            "user_model": self.user_model,
            "seed": self.seed,
            "env_image_digest": self.env_image_digest,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Provenance":
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise TrajectoryValidationError(f"provenance 必须是对象，实际: {type(data).__name__}")
        prov = cls(
            agent_model=data.get("agent_model") or "unknown",
            user_model=data.get("user_model") or "rule:scripted",
            seed=data.get("seed") if data.get("seed") is not None else 0,
            env_image_digest=data.get("env_image_digest") or "local:memfs-v1",
        )
        prov.validate()
        return prov


@dataclass
class Trajectory:
    trajectory_id: str
    schema_version: str
    task: Task
    steps: list[Step]
    outcome: Outcome = field(default_factory=Outcome)
    annotations: Annotations = field(default_factory=Annotations)
    provenance: Provenance = field(default_factory=Provenance)

    def validate(self) -> None:
        if not isinstance(self.trajectory_id, str) or not self.trajectory_id.strip():
            raise TrajectoryValidationError("trajectory_id 必须是非空字符串")
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise TrajectoryValidationError("schema_version 必须是非空字符串")
        if not isinstance(self.task, Task):
            raise TrajectoryValidationError("task 必须是 Task 对象")
        self.task.validate()
        self.outcome.validate()
        self.annotations.validate()
        self.provenance.validate()
        if not isinstance(self.steps, list):
            raise TrajectoryValidationError("steps 必须是列表")
        if self.task.max_steps > 0 and len(self.steps) > self.task.max_steps:
            raise TrajectoryValidationError(
                f"步数 {len(self.steps)} 超过 task.max_steps={self.task.max_steps}"
            )
        seen: set[int] = set()
        for step in self.steps:
            step.validate()
            if step.step_id in seen:
                raise TrajectoryValidationError(f"step_id 重复: {step.step_id}")
            seen.add(step.step_id)
        if seen and seen != set(range(len(self.steps))):
            raise TrajectoryValidationError(
                f"step_id 必须从 0 连续编号，实际: {sorted(seen)}"
            )

    def completeness_rate(self) -> float:
        """完整度：每步 action/observation/digest 三元组齐全率（档案 §3.1 指标②）。"""
        if not self.steps:
            return 0.0
        complete = sum(1 for s in self.steps if s.is_complete)
        return complete / len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "schema_version": self.schema_version,
            "task": self.task.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "outcome": self.outcome.to_dict(),
            "annotations": self.annotations.to_dict(),
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Trajectory":
        if not isinstance(data, dict):
            raise TrajectoryValidationError(f"轨迹必须是对象，实际: {type(data).__name__}")
        for required in ("trajectory_id", "schema_version", "task", "steps"):
            if required not in data:
                raise TrajectoryValidationError(f"轨迹缺字段 {required}")
        traj = cls(
            trajectory_id=data["trajectory_id"],
            schema_version=data["schema_version"],
            task=Task.from_dict(data["task"]),
            steps=[Step.from_dict(s) for s in data["steps"]],
            outcome=Outcome.from_dict(data.get("outcome")),
            annotations=Annotations.from_dict(data.get("annotations")),
            provenance=Provenance.from_dict(data.get("provenance")),
        )
        traj.validate()
        return traj

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Trajectory":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise TrajectoryValidationError(f"轨迹 JSON 解析失败: {error}") from error
        return cls.from_dict(data)


def write_jsonl(path: str | Path, trajectories: list[Trajectory]) -> int:
    """把轨迹写成 JSONL（一行一轨迹）。写前逐条校验，缺 reset_handle 直接拒绝（不落盘）。"""
    for traj in trajectories:
        traj.validate()
    lines = [traj.to_json() for traj in trajectories]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return len(lines)


def read_jsonl(path: str | Path) -> list[Trajectory]:
    """读 JSONL 轨迹并逐条校验（缺 reset_handle 的行在此被拒，不进评测集）。"""
    text = Path(path).read_text(encoding="utf-8")
    trajectories: list[Trajectory] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            trajectories.append(Trajectory.from_json(line))
        except TrajectoryValidationError as error:
            raise TrajectoryValidationError(f"{path}:{lineno}: {error}") from error
    return trajectories
