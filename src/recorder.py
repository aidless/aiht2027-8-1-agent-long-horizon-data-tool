"""录制器 + 回放器（仅标准库）。

录制：先按 task.reset_handle 把环境重置到初始状态，再逐步执行动作，
每步记录 state_digest_before / state_digest_after 与回显原文。
时间戳为固定基时刻 + 步号秒数的确定性 ISO8601（不用真实墙钟，
保证重复运行逐字节一致）。

回放：重置后按记录步序重执行，逐步比对 state_digest_after，报告
一致率、首个不一致步骤与类别归因（时间依赖 / 随机源未固定 /
外部 IO / 状态发散）。判据硬门（档案 §3.1）：一致率 =100% 且
完整度 =100% 才算可回放，禁用「大体一致」放行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from trajectory import SCHEMA_VERSION, Action, Trajectory

_BASE_TIME = datetime(2026, 12, 16, 0, 0, 0, tzinfo=timezone.utc)

_TIME_KEYS = ("time", "date", "clock", "now", "timestamp", "today")
_RANDOM_KEYS = ("random", "rand", "shuffle", "choice", "sample", "seedless")
_EXTERNAL_KEYS = ("http", "fetch", "external", "network", "url", "download", "upload")

CATEGORY_TIME = "time_dependency"
CATEGORY_RANDOM = "random_source_unfixed"
CATEGORY_EXTERNAL = "external_io"
CATEGORY_STATE = "state_divergence"


def fixed_timestamp(step_id: int) -> str:
    """确定性时间戳：固定基时刻 + step_id 秒，ISO8601 带 Z 后缀。"""
    moment = _BASE_TIME + timedelta(seconds=int(step_id))
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def classify_mismatch(action: Action) -> str:
    """对不一致步骤做类别归因（档案 §3.1：记录是哪类步回炉）。

    按动作名/参数键命中关键词归类；命不中则归 state_divergence
    （状态本身发散，如参数被篡改、初始状态不一致）。
    """
    haystack = " ".join(
        [str(action.type), str(action.name or "")] + [str(k) for k in action.args.keys()]
    ).lower()
    if any(k in haystack for k in _TIME_KEYS):
        return CATEGORY_TIME
    if any(k in haystack for k in _RANDOM_KEYS):
        return CATEGORY_RANDOM
    if any(k in haystack for k in _EXTERNAL_KEYS):
        return CATEGORY_EXTERNAL
    return CATEGORY_STATE


def _as_action(raw: Any) -> Action:
    if isinstance(raw, Action):
        return Action(type=raw.type, name=raw.name, args=dict(raw.args))
    if isinstance(raw, dict):
        return Action.from_dict(raw)
    raise TypeError(f"动作必须是 Action 或 dict，实际: {type(raw).__name__}")


@dataclass
class ReplayMismatch:
    step_id: int
    recorded_digest_after: str
    replayed_digest_after: str
    category: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "recorded_digest_after": self.recorded_digest_after,
            "replayed_digest_after": self.replayed_digest_after,
            "category": self.category,
            "detail": self.detail,
        }


@dataclass
class ReplayReport:
    trajectory_id: str
    total_steps: int
    matched_steps: int
    consistency_rate: float
    completeness_rate: float
    first_mismatch_step_id: int | None = None
    mismatches: list[ReplayMismatch] = field(default_factory=list)

    @property
    def is_replayable(self) -> bool:
        """硬门：一致率与完整度双 100% 才算可回放（空轨迹不算）。"""
        return (
            self.total_steps > 0
            and self.consistency_rate == 1.0
            and self.completeness_rate == 1.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "total_steps": self.total_steps,
            "matched_steps": self.matched_steps,
            "consistency_rate": self.consistency_rate,
            "completeness_rate": self.completeness_rate,
            "first_mismatch_step_id": self.first_mismatch_step_id,
            "is_replayable": self.is_replayable,
            "mismatches": [m.to_dict() for m in self.mismatches],
        }


def record(env: Any, task: Any, actions: Iterable[Any], trajectory_id: str, *,
           actor: str = "agent", provenance: Any = None,
           outcome: Any = None, annotations: Any = None) -> Trajectory:
    """录制一条轨迹：重置环境后逐步执行，记录每步 digest 与观察原文。

    env 须提供 reset(handle)->digest、apply(action)->observation、
    state_digest()->str（见 MemoryWorkspace）。
    """
    from trajectory import Annotations, Outcome, Provenance, Step

    task.validate()
    env.reset(task.reset_handle)
    steps = []
    for step_id, raw in enumerate(actions):
        action = _as_action(raw)
        action.validate()
        before = env.state_digest()
        observation = env.apply(action)
        after = env.state_digest()
        steps.append(Step(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            state_digest_before=before,
            state_digest_after=after,
            timestamp=fixed_timestamp(step_id),
        ))
    traj = Trajectory(
        trajectory_id=trajectory_id,
        schema_version=SCHEMA_VERSION,
        task=task,
        steps=steps,
        outcome=outcome if outcome is not None else Outcome(),
        annotations=annotations if annotations is not None else Annotations(),
        provenance=provenance if provenance is not None else Provenance(seed=env.seed),
    )
    traj.validate()
    return traj


def replay(trajectory: Trajectory, env: Any) -> ReplayReport:
    """回放验证：按 reset_handle 重置后重执行，逐步比对 state_digest_after。"""
    trajectory.validate()
    env.reset(trajectory.task.reset_handle)
    mismatches: list[ReplayMismatch] = []
    matched = 0
    for step in trajectory.steps:
        try:
            env.apply(step.action)
            replayed = env.state_digest()
            detail = ""
        except Exception as error:  # 动作执行失败也是一种不一致，归类上报不中断
            replayed = env.state_digest()
            detail = f"{type(error).__name__}: {error}"
        if detail == "" and replayed == step.state_digest_after:
            matched += 1
        else:
            mismatches.append(ReplayMismatch(
                step_id=step.step_id,
                recorded_digest_after=step.state_digest_after,
                replayed_digest_after=replayed,
                category=classify_mismatch(step.action),
                detail=detail,
            ))
    total = len(trajectory.steps)
    return ReplayReport(
        trajectory_id=trajectory.trajectory_id,
        total_steps=total,
        matched_steps=matched,
        consistency_rate=(matched / total) if total else 0.0,
        completeness_rate=trajectory.completeness_rate(),
        first_mismatch_step_id=mismatches[0].step_id if mismatches else None,
        mismatches=mismatches,
    )
