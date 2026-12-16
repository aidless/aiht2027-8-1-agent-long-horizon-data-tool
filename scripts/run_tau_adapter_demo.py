"""τ²-bench mock 域接入尝试 demo（降级路径：形状适配，确定性，无 LLM 调用）。

做两件事：
1. 尝试真实接入并留痕：探测本机能否以现有依赖 import tau2 mock 域
   （子进程 import，不装包）；记录克隆 commit、Python 版本 vs pyproject
   的 requires-python、核心依赖缺件清单、官方 import 的首个错误。
2. 降级交付：用 src/tau_adapter.py 的形状适配层注册两个与真仓 mock 任务
   同形的任务（create_task_1 / update_task_with_user_tools 的结构复制），
   用脚本化 oracle 动作序列（不调 LLM）经 recorder 录制→回放比对
   state_digest→独立终态判定，导出 results/tau_adapter_demo.json。

⚠️ 形状适配 ≠ 真实接入：适配层不 import tau2。真实接入前置见 attempt_record。

跑法（仓库根目录）：python3 scripts/run_tau_adapter_demo.py
硬门：每任务回放一致率与完整度须双 100% 且终态判定 success，退出码非零即失败。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from recorder import record, replay  # noqa: E402
from tau_adapter import (  # noqa: E402
    SHAPE_ADAPTER_NOT_REAL_INTEGRATION,
    EnvAssertion,
    EvaluationCriteria,
    EnvFunctionCall,
    InitialState,
    RewardType,
    TauAction,
    TauTask,
    consistency_report,
    evaluate_task,
    initial_env_for_task,
    mock_domain_spec,
    target_db_hash,
    to_repo_task,
)
from trajectory import Action, Outcome, write_jsonl  # noqa: E402
from tau_adapter import AdapterEnv  # noqa: E402

TAU2_CLONE = Path("/tmp/opencode/tau2-bench")
MISSING_PROBE_MODULES = [
    "pydantic", "litellm", "loguru", "docstring_parser", "deepdiff",
    "addict", "toml", "typer", "pandas", "rich", "fastapi", "numpy",
]
SEED = 0


def probe_attempt() -> dict:
    """限时探测真实接入可行性（只 import，不执行任务、不装包、不用子方法桩）。"""
    record_data: dict = {
        "label": SHAPE_ADAPTER_NOT_REAL_INTEGRATION,
        "clone_path": str(TAU2_CLONE),
        "clone_exists": TAU2_CLONE.is_dir(),
        "clone_commit": None,
        "python_version": sys.version.split()[0],
        "requires_python_in_clone_pyproject": None,
        "core_deps_present": {},
        "missing_core_deps": [],
        "official_import": {"ok": False, "error": None},
        "stub_probe_note": (
            "另行以 /tmp 临时桩（loguru/docstring_parser/addict/toml/deepdiff）"
            "并绕过 tau2/__init__ 实测过真 mock 代码：get_environment() 成功，"
            "工具=[create_task,get_users,update_task_status,transfer_to_human_agents]，"
            "create_task 后 DB hash 由 107f83a7… 确定性变为 3b82583d…、全新环境回放同序列 hash 复现；"
            "该桩法不进本仓（桩是假实现冒充真依赖），仅作形状对齐证据。"
        ),
        "degrade_reason": (
            "官方 import tau2 需 pyproject 全依赖且 requires-python>=3.12,<3.14；"
            "本机 Python 3.14.4 与上限冲突且 litellm/pandas/loguru 等 8 件核心缺失。"
            "按任务约束（仅标准库+numpy、时间盒 5 分钟、不强行 pip 大装）降级为形状适配层。"
        ),
    }
    for module in MISSING_PROBE_MODULES:
        present = importlib.util.find_spec(module) is not None
        record_data["core_deps_present"][module] = present
        if not present:
            record_data["missing_core_deps"].append(module)
    if TAU2_CLONE.is_dir():
        try:
            out = subprocess.run(
                ["git", "-C", str(TAU2_CLONE), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10,
            )
            if out.returncode == 0:
                record_data["clone_commit"] = out.stdout.strip()
        except Exception:
            pass
        pyproject = TAU2_CLONE / "pyproject.toml"
        if pyproject.exists():
            for line in pyproject.read_text(encoding="utf-8").splitlines():
                if "requires-python" in line:
                    record_data["requires_python_in_clone_pyproject"] = line.split("=", 1)[-1].strip().strip('"')
                    break
        # 官方路径 import（PYTHONPATH=克隆 src），失败即留痕，不使用任何桩
        import os
        env = dict(os.environ)
        env["PYTHONPATH"] = str(TAU2_CLONE / "src")
        try:
            proc = subprocess.run(
                [sys.executable, "-c",
                 "from tau2.domains.mock.environment import get_environment; get_environment(); print('IMPORT_OK')"],
                capture_output=True, text=True, timeout=30, env=env,
            )
            tail = (proc.stderr.strip().splitlines() or [""])[-1]
            record_data["official_import"] = {
                "ok": proc.returncode == 0 and "IMPORT_OK" in proc.stdout,
                "error": None if proc.returncode == 0 else tail,
                "returncode": proc.returncode,
            }
        except Exception as error:  # 超时等也留痕
            record_data["official_import"] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    return record_data


def demo_tasks() -> list[tuple[TauTask, list[tuple[str, dict]]]]:
    """两个同真仓形状的任务 + 脚本化 oracle 调用序列（无 LLM）。"""
    task1 = TauTask(
        id="create_task_1",
        ticket="User needs to create a task for an upcoming meeting. "
               "Create a new task called 'Important Meeting' for user_1.",
        user_instructions="Create a new task called 'Important Meeting' for user_1.",
        evaluation_criteria=EvaluationCriteria(
            actions=[TauAction(action_id="create_1", name="create_task",
                               arguments={"user_id": "user_1", "title": "Important Meeting"},
                               info="Create a new task for the meeting")],
            env_assertions=[EnvAssertion(
                env_type="assistant", func_name="assert_task_status",
                arguments={"task_id": "task_2", "expected_status": "pending"})],
            reward_basis=[RewardType.DB, RewardType.ENV_ASSERTION],
        ),
    )
    task2 = TauTask(
        id="update_task_with_user_tools",
        ticket="Update task_1 to completed; the user dismisses notification notif_1.",
        user_instructions="Mark Test task completed and dismiss its notification.",
        initial_state=InitialState(initialization_actions=[
            EnvFunctionCall(env_type="user", func_name="add_notification",
                            arguments={"notification_id": "notif_2",
                                       "message": "Reminder for task_1", "task_id": "task_1"}),
        ]),
        evaluation_criteria=EvaluationCriteria(
            actions=[
                TauAction(action_id="upd_1", name="update_task_status",
                          arguments={"task_id": "task_1", "status": "completed"}),
                TauAction(action_id="dis_1", requestor="user", name="dismiss_notification",
                          arguments={"notification_id": "notif_1"}),
            ],
            env_assertions=[EnvAssertion(
                env_type="user", func_name="assert_notification_status",
                arguments={"notification_id": "notif_1", "expected_status": "read"})],
            reward_basis=[RewardType.DB, RewardType.ACTION, RewardType.ENV_ASSERTION],
        ),
    )
    oracle1 = [("get_users", {}),
               ("create_task", {"user_id": "user_1", "title": "Important Meeting"})]
    # 三元组=(requestor, 名, 参数)，二元组默认 assistant（evaluate_task 约定同形）
    oracle2 = [("update_task_status", {"task_id": "task_1", "status": "completed"}),
               ("user", "dismiss_notification", {"notification_id": "notif_1"})]
    return [(task1, oracle1), (task2, oracle2)]


def run_one(task: TauTask, oracle: list) -> dict:
    # repo_task 的 reset_handle 已由 initial_env_for_task 把 initialization_actions
    # 烧进初始 DB；recorder.record 先 reset 再执行动作，故录放双方初始状态一致。
    repo_task = to_repo_task(task, seed=SEED)
    actions = [
        Action(type="tool_call", name=(e[1] if len(e) == 3 else e[0]),
               args=dict(e[2] if len(e) == 3 else e[1]))
        for e in oracle
    ]
    # dismiss_notification 是 user 工具：repo Action 无 requestor，AdapterEnv.apply
    # 按真仓 solo 回退分发到 user 包（见 tau_adapter.apply 注释）。
    traj = record(AdapterEnv(seed=SEED), repo_task, actions,
                  f"8.1/tau-adapter/{task.id}/run-0001")
    report = replay(traj, AdapterEnv(seed=SEED))
    # 独立终态判定：在全新环境里重放被评调用（oracle），不碰上面录制的 env
    verdict = evaluate_task(task, oracle)
    traj.outcome = Outcome(reward=verdict["reward"], verifier=verdict["verifier"],
                           success=verdict["success"])
    traj.validate()
    return {
        "tau_task": task.to_dict(),
        "repo_task": repo_task.to_dict(),
        "trajectory_id": traj.trajectory_id,
        "step_count": len(traj.steps),
        "gold_db_hash": verdict["gold_db_hash"],
        "predicted_db_hash": verdict["predicted_db_hash"],
        "evaluate": verdict,
        "replay": report.to_dict(),
        "trajectory": traj,
    }


def main() -> int:
    attempt = probe_attempt()
    spec = mock_domain_spec()
    results = []
    trajs = []
    for task, oracle in demo_tasks():
        one = run_one(task, oracle)
        trajs.append(one.pop("trajectory"))
        results.append(one)

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(results_dir / "tau_adapter_trajectories.jsonl", trajs)

    all_replayable = all(r["replay"]["is_replayable"] for r in results)
    all_success = all(r["evaluate"]["success"] for r in results)
    summary = {
        "label": SHAPE_ADAPTER_NOT_REAL_INTEGRATION,
        "mode": "degraded-shape-adapter",
        "attempt_record": attempt,
        "domain_spec": {
            "domain": spec.domain_name,
            "tools": [{"name": t.name, "type": t.tool_type, "mutates_state": t.mutates_state}
                      for t in spec.tools],
            "user_tools": [{"name": t.name, "type": t.tool_type, "mutates_state": t.mutates_state}
                           for t in spec.user_tools],
            "env_functions_not_tools": list(spec.env_functions),
        },
        "consistency": consistency_report(),
        "num_tasks": len(results),
        "task_ids": [r["tau_task"]["id"] for r in results],
        "tasks": results,
        "overall_replayable_all": all_replayable,
        "overall_evaluate_success_all": all_success,
        "next_steps_for_real_integration": [
            "Python 3.12 或 3.13 环境（pyproject requires-python <3.14），或等上游放宽上限后在 3.14 复测",
            "pip 安装 pyproject 核心依赖：litellm>=1.80.15,<1.82.7、pandas、loguru、docstring-parser、deepdiff、addict、toml、typer 等（uv.lock 固定版本）",
            "以官方 tau2.domains.mock.environment.get_environment()/get_tasks() 注册真任务，用同 recorder 录放并比对 tau_db_hash（需把本仓 digest 映射到 DB.get_hash()）",
            "冻结集口径：airline/retail/telecom text-v1 每域 50 题（mock 域在克隆仓仅 10 题，不引用 50）；固定 commit ac0d50e 或届时 HEAD 并存原始输出",
            "若需 NL_ASSERTION/COMMUNICATE-LLM：需外部 LLM API 密钥（本轮按约束未验证、不发请求）",
        ],
    }
    out_path = results_dir / "tau_adapter_demo.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"模式: {summary['mode']}（{SHAPE_ADAPTER_NOT_REAL_INTEGRATION}）")
    print(f"克隆: exists={attempt['clone_exists']} commit={attempt['clone_commit']}")
    print(f"官方 import: ok={attempt['official_import']['ok']} error={attempt['official_import']['error']}")
    print(f"缺件核心依赖: {attempt['missing_core_deps']}")
    for r in results:
        rep = r["replay"]
        print(f"任务 {r['tau_task']['id']}: 步={r['step_count']} "
              f"回放 {rep['matched_steps']}/{rep['total_steps']} "
              f"一致率={rep['consistency_rate']:.0%} 完整度={rep['completeness_rate']:.0%} "
              f"终态 success={r['evaluate']['success']} reward={r['evaluate']['reward']}")
    print(f"导出: {out_path}")
    if not (all_replayable and all_success):
        print("硬门未过：须回放双 100% 且终态判定通过。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
