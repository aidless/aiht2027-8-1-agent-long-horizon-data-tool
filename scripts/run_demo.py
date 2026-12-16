"""最小可回放闭环 demo（课题 8.1，确定性，重复运行结果一致）。

场景：6 步内存文件操作任务——建 summary.txt、追加两行、读回 notes、
写临时草稿再删草稿。录制一条轨迹 → 在新环境回放验证 → 导出
results/demo_trajectories.jsonl 与 results/demo.json。
硬门：回放一致率与完整度须双 100%，不达标退出码非零。

跑法（仓库根目录）：python3 scripts/run_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from recorder import record, replay  # noqa: E402
from trajectory import Action, Outcome, Task, write_jsonl  # noqa: E402
from workspace_env import MemoryWorkspace, make_reset_handle  # noqa: E402

SEED = 42
INITIAL_FILES = {"notes.txt": "hello\n", "tmp.txt": "scratch\n"}
EXPECTED_FINAL = {
    "notes.txt": "hello\nworld\n",
    "summary.txt": "summary:\nhello\n",
    "tmp.txt": "scratch\n",
}
TRAJECTORY_ID = "8.1/custom/file-task-001/run-0001"


def build_task() -> Task:
    return Task(
        task_id="file-task-001",
        domain="custom",
        instruction="整理笔记：新建 summary.txt 并写入首行与 hello，"
                    "在 notes.txt 末尾追加 world，写一份临时草稿后删除草稿。",
        goal_state_ref="memfs-end-state-v1:notes.txt+summary.txt",
        reset_handle=make_reset_handle(SEED, INITIAL_FILES),
        max_steps=10,
    )


def build_actions() -> list[Action]:
    return [
        Action(type="tool_call", name="write",
               args={"path": "summary.txt", "content": "summary:\n"}),
        Action(type="tool_call", name="append",
               args={"path": "summary.txt", "content": "hello\n"}),
        Action(type="tool_call", name="read",
               args={"path": "notes.txt"}),
        Action(type="tool_call", name="append",
               args={"path": "notes.txt", "content": "world\n"}),
        Action(type="tool_call", name="write",
               args={"path": "draft.txt", "content": "temp\n"}),
        Action(type="tool_call", name="delete",
               args={"path": "draft.txt"}),
    ]


def main() -> int:
    task = build_task()
    env = MemoryWorkspace(initial_files=dict(INITIAL_FILES), seed=SEED)
    traj = record(env, task, build_actions(), TRAJECTORY_ID)

    success = env.snapshot() == EXPECTED_FINAL
    traj.outcome = Outcome(
        reward=1.0 if success else 0.0,
        verifier="memfs-end-state-v1",
        success=success,
    )
    traj.validate()

    report = replay(traj, MemoryWorkspace())

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / "demo_trajectories.jsonl"
    write_jsonl(jsonl_path, [traj])

    summary = {
        "trajectory_id": traj.trajectory_id,
        "schema_version": traj.schema_version,
        "task": task.to_dict(),
        "step_count": len(traj.steps),
        "num_steps": len(traj.steps),
        "consistency_rate": report.consistency_rate,
        "matched_steps": report.matched_steps,
        "total_steps": report.total_steps,
        "completeness_rate": report.completeness_rate,
        "first_mismatch_step_id": report.first_mismatch_step_id,
        "mismatches": [m.to_dict() for m in report.mismatches],
        "outcome": traj.outcome.to_dict(),
        "initial_files": dict(sorted(INITIAL_FILES.items())),
        "final_files": dict(sorted(env.snapshot().items())),
        "replay_report": report.to_dict(),
    }
    demo_json_path = results_dir / "demo.json"
    demo_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"轨迹: {traj.trajectory_id}")
    print(f"步数: {len(traj.steps)}")
    print(f"回放一致率: {report.consistency_rate:.1%} "
          f"（{report.matched_steps}/{report.total_steps} 步）")
    print(f"完整度: {report.completeness_rate:.1%}")
    print(f"首个不一致步骤: {report.first_mismatch_step_id}")
    print(f"导出: {jsonl_path}")
    print(f"摘要: {demo_json_path}")

    if not report.is_replayable:
        print("硬门未过：一致率/完整度须双 100%，本轨迹不可回放。", file=sys.stderr)
        return 1
    if not success:
        print("终态与期望不一致。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
