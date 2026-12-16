"""τ²-bench mock 域真实接入 demo（Python 3.13 venv，真 import tau2，无 LLM）。

流程：官方 registry 加载 mock 任务 → 脚本化 oracle（任务 gold 动作序列）
驱动真 Environment 一轮 → recorder 录成本仓 trajectory → 全新 TauRealEnv
按 reset_handle 重置回放逐歩比对 state_digest → 官方
EnvironmentEvaluator 终态判定（DB 官方 hash + env_assertions）。
结果写 results/tau_real_demo.json + results/tau_real_trajectories.jsonl。

跑法（3.13 venv，仓根目录）：
  /tmp/opencode/tau-venv313/bin/python scripts/run_tau_real_demo.py
环境变量：TAU2_CLONE_DIR（默认 /tmp/opencode/tau2-bench，仅读 commit）、
TAU2_TASK_ID（默认 create_task_1_with_env_assertions——其 reward_basis
=[DB, ENV_ASSERTION]，官方 EnvironmentEvaluator 可全评；tasks[0]
create_task_1 的默认 basis 含 COMMUNICATE、另有 NL 断言任务，均不选）。
硬门：回放一致率与完整度双 100% 且官方 reward==1.0，否则退出码非零；
真环境不可复现时结果 JSON 记确切失败步与错误原文（不硬绕、不冒充）。
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

CLONE_DIR = os.environ.get("TAU2_CLONE_DIR", "/tmp/opencode/tau2-bench")
TASK_ID = os.environ.get("TAU2_TASK_ID", "create_task_1_with_env_assertions")
RESULTS = REPO_ROOT / "results"


def _clone_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", CLONE_DIR, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else f"unavailable: {out.stderr.strip()[:200]}"
    except Exception as error:  # noqa: BLE001 - 留痕用
        return f"unavailable: {type(error).__name__}: {error}"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001
        return "not-installed"


def _install_record(commit: str) -> dict:
    return {
        "venv_python": sys.executable,
        "python_version": sys.version.split()[0],
        "tau2_clone_dir": CLONE_DIR,
        "tau2_commit": commit,
        "tau2_package_version": _pkg_version("tau2"),
        "litellm_version": _pkg_version("litellm"),
        "audioop_lts_version": _pkg_version("audioop-lts"),
        "install_commands": [
            "python3.13 -m venv /tmp/opencode/tau-venv313",
            "UV_PROJECT_ENVIRONMENT=/tmp/opencode/tau-venv313 uv sync "
            "--project /tmp/opencode/tau2-bench --frozen "
            "--python /home/liuzewen/.local/bin/python3.13",
            "uv pip install --python /tmp/opencode/tau-venv313/bin/python audioop-lts"
            "  # Python 3.13 已移除标准库 audioop，tau2 包入口急切导入 voice 工具链需要它",
        ],
    }


def _write_failure(step: str, error: BaseException) -> dict:
    payload = {
        "mode": "real-integration-failed",
        "success": False,
        "failed_step": step,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback_tail": traceback.format_exc().splitlines()[-8:],
        "install_record": _install_record(_clone_commit()),
        "task_id_requested": TASK_ID,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "tau_real_demo.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    from recorder import record, replay
    from tau_bridge import (
        REAL_INTEGRATION_LABEL,
        TauRealEnv,
        evaluate_official,
        gold_official_hashes,
        load_mock_tasks,
        repo_task_from_tau,
        scripted_actions,
    )
    from trajectory import Outcome, Provenance, write_jsonl

    commit = _clone_commit()

    # 第 1 步：真导入 + 官方注册加载任务（失败即降级留痕）
    try:
        tasks = load_mock_tasks()
    except Exception as error:  # noqa: BLE001
        _write_failure("step1-import-and-load-mock-tasks", error)
        print(f"REAL INTEGRATION FAILED at step1: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    task = next((t for t in tasks if t.id == TASK_ID), None)
    if task is None:
        available = [t.id for t in tasks]
        payload = {
            "mode": "real-integration-failed", "success": False,
            "failed_step": "step1-task-selection",
            "error": f"mock 任务集中无 {TASK_ID!r}，可用: {available}",
            "install_record": _install_record(commit),
        }
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "tau_real_demo.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"REAL INTEGRATION FAILED at step1 task selection: {payload['error']}", file=sys.stderr)
        return 1

    ctor = None  # bridge 内懒取 registry mock ctor
    try:
        # 第 2 步：任务→本仓 Task（handle 钉基库快照，goal 钉官方目标 hash）
        repo_task = repo_task_from_tau(task, seed=0)
        gold_hashes = gold_official_hashes(task, ctor)
        actions = scripted_actions(task)

        # 第 3 步：真环境执行+录制
        env = TauRealEnv(task=task, seed=0)
        initial_digest = env.reset(repo_task.reset_handle)
        initial_official = env.official_hashes()
        traj_id = f"8.1/tau-real/{task.id}/run-0001"
        trajectory = record(
            env, repo_task, actions, traj_id,
            provenance=Provenance(
                agent_model="rule:scripted-oracle(gold-actions)",
                user_model="rule:scripted",
                seed=0,
                env_image_digest=f"tau2@{commit[:12]} py{sys.version.split()[0]}",
            ),
        )
        recorded_official = env.official_hashes()
        recorded_messages = list(env.messages)

        # 第 4 步：重置后回放（全新 TauRealEnv 实例）
        replay_env = TauRealEnv(task=task, seed=0)
        report = replay(trajectory, replay_env)
        replay_official = replay_env.official_hashes()

        # 第 5 步：官方终态判定器（对录制消息序列另开 predicted/gold 环境）
        terminal = evaluate_official(task, recorded_messages, ctor)
    except Exception as error:  # noqa: BLE001
        _write_failure("step2-5-execute-record-replay-evaluate", error)
        print(f"REAL INTEGRATION FAILED at step2-5: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    trajectory.outcome = Outcome(
        reward=terminal["reward"], verifier=terminal["verifier"],
        success=terminal["success"])
    trajectory.validate()

    RESULTS.mkdir(parents=True, exist_ok=True)
    write_jsonl(RESULTS / "tau_real_trajectories.jsonl", [trajectory])

    payload = {
        "label": REAL_INTEGRATION_LABEL,
        "mode": "real-integration",
        "success": bool(report.is_replayable and terminal["success"]),
        "install_record": _install_record(commit),
        "task": {
            "id": task.id,
            "ticket": task.ticket,
            "num_mock_tasks_total": len(tasks),
            "reward_basis": [getattr(b, "value", str(b))
                             for b in (task.evaluation_criteria.reward_basis or [])],
            "gold_actions": [
                {"name": a.name, "requestor": getattr(a.requestor, "value", a.requestor),
                 "arguments": dict(a.arguments)}
                for a in (task.evaluation_criteria.actions or [])
            ],
            "env_assertions": [
                {"env_type": e.env_type, "func_name": e.func_name,
                 "arguments": dict(e.arguments)}
                for e in (task.evaluation_criteria.env_assertions or [])
            ],
            "initial_state_present": task.initial_state is not None,
        },
        "repo_task": repo_task.to_dict(),
        "trajectory_id": traj_id,
        "step_count": len(actions),
        "steps": [s.to_dict() for s in trajectory.steps],
        "digests": {
            "definition": (
                "sha256(json.dumps({agent_db,user_db} model_dump(mode='json'), "
                "sort_keys, separators=(',',':')))"),
            "initial_state_digest": initial_digest,
            "final_state_digest": trajectory.steps[-1].state_digest_after if trajectory.steps else initial_digest,
        },
        "official_hashes": {
            "initial": initial_official,
            "recorded_final": recorded_official,
            "replay_final": replay_official,
            "gold_final": gold_hashes,
            "recorded_equals_gold_agent": recorded_official["agent_db_hash_official"] == gold_hashes["agent_db_hash_official"],
            "replay_equals_recorded_agent": replay_official["agent_db_hash_official"] == recorded_official["agent_db_hash_official"],
        },
        "replay": report.to_dict(),
        "terminal_evaluation_official": terminal,
        "trajectories_jsonl": "results/tau_real_trajectories.jsonl",
    }
    (RESULTS / "tau_real_demo.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"task={task.id} steps={len(actions)} "
          f"consistency={report.consistency_rate:.2f} completeness={report.completeness_rate:.2f} "
          f"replayable={report.is_replayable} official_reward={terminal['reward']}")
    if not payload["success"]:
        print("HARD GATE FAILED: replay 或官方终态判定未过", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
