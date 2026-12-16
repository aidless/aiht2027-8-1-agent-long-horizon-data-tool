"""轨迹 schema + 录放闭环的单元测试（仅标准库 unittest）。

覆盖：缺 reset_handle 拒绝、录放一致（硬门 100%）、人为篡改一步后
回放检出不一致并定位步号、JSONL 往返一致、环境按句柄重置。

跑法（仓库根目录）：python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from recorder import record, replay  # noqa: E402
from trajectory import (  # noqa: E402
    Action,
    Task,
    Trajectory,
    TrajectoryValidationError,
    read_jsonl,
    write_jsonl,
)
from workspace_env import MemoryWorkspace, make_reset_handle  # noqa: E402

SEED = 7
INITIAL_FILES = {"notes.txt": "hello\n"}


def build_task(reset_handle: str | None = None) -> Task:
    return Task(
        task_id="file-task-test",
        domain="custom",
        instruction="测试任务：写 summary 并追加 notes。",
        goal_state_ref="memfs-end-state-v1:test",
        reset_handle=make_reset_handle(SEED, INITIAL_FILES) if reset_handle is None else reset_handle,
        max_steps=10,
    )


def build_actions() -> list[Action]:
    return [
        Action(type="tool_call", name="write",
               args={"path": "summary.txt", "content": "sum:\n"}),
        Action(type="tool_call", name="append",
               args={"path": "summary.txt", "content": "hello\n"}),
        Action(type="tool_call", name="append",
               args={"path": "notes.txt", "content": "world\n"}),
        Action(type="tool_call", name="read", args={"path": "notes.txt"}),
    ]


def record_test_trajectory(trajectory_id: str = "8.1/custom/file-task-test/run-0001") -> Trajectory:
    env = MemoryWorkspace(initial_files=dict(INITIAL_FILES), seed=SEED)
    return record(env, build_task(), build_actions(), trajectory_id)


class TestSchemaValidation(unittest.TestCase):
    def test_missing_reset_handle_rejected(self) -> None:
        traj = record_test_trajectory()
        traj.task.reset_handle = ""
        with self.assertRaises(TrajectoryValidationError) as ctx:
            traj.validate()
        self.assertIn("reset_handle", str(ctx.exception))

    def test_missing_reset_handle_rejected_on_load(self) -> None:
        data = record_test_trajectory().to_dict()
        del data["task"]["reset_handle"]
        with self.assertRaises(TrajectoryValidationError):
            Trajectory.from_dict(data)
        data2 = copy.deepcopy(record_test_trajectory().to_dict())
        data2["task"]["reset_handle"] = None
        with self.assertRaises(TrajectoryValidationError):
            Trajectory.from_dict(data2)

    def test_missing_reset_handle_rejected_on_record(self) -> None:
        task = build_task(reset_handle="")
        env = MemoryWorkspace(initial_files=dict(INITIAL_FILES), seed=SEED)
        with self.assertRaises(TrajectoryValidationError):
            record(env, task, build_actions(), "8.1/custom/x/run-bad")

    def test_write_jsonl_rejects_missing_reset_handle(self) -> None:
        traj = record_test_trajectory()
        traj.task.reset_handle = None  # type: ignore[assignment]
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "bad.jsonl"
            with self.assertRaises(TrajectoryValidationError):
                write_jsonl(target, [traj])
            self.assertFalse(target.exists())


class TestRecordReplay(unittest.TestCase):
    def test_record_replay_full_consistency(self) -> None:
        traj = record_test_trajectory()
        report = replay(traj, MemoryWorkspace())
        self.assertEqual(report.total_steps, 4)
        self.assertEqual(report.matched_steps, 4)
        self.assertEqual(report.consistency_rate, 1.0)
        self.assertEqual(report.completeness_rate, 1.0)
        self.assertIsNone(report.first_mismatch_step_id)
        self.assertEqual(report.mismatches, [])
        self.assertTrue(report.is_replayable)

    def test_deterministic_repeated_recording(self) -> None:
        first = record_test_trajectory()
        second = record_test_trajectory()
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_tampered_step_detected_and_located(self) -> None:
        data = record_test_trajectory().to_dict()
        # 篡改第 2 步（append notes.txt）的参数：world -> WORLD
        self.assertEqual(data["steps"][2]["action"]["args"]["content"], "world\n")
        data["steps"][2]["action"]["args"]["content"] = "WORLD\n"
        tampered = Trajectory.from_dict(data)
        report = replay(tampered, MemoryWorkspace())
        self.assertLess(report.consistency_rate, 1.0)
        self.assertEqual(report.first_mismatch_step_id, 2)
        self.assertTrue(report.mismatches)
        first = report.mismatches[0]
        self.assertEqual(first.step_id, 2)
        self.assertEqual(first.category, "state_divergence")
        self.assertNotEqual(first.recorded_digest_after, first.replayed_digest_after)
        self.assertFalse(report.is_replayable)

    def test_env_reset_via_handle_restores_initial_state(self) -> None:
        handle = make_reset_handle(SEED, INITIAL_FILES)
        env = MemoryWorkspace.from_reset_handle(handle)
        initial_digest = env.state_digest()
        env.apply(Action(type="tool_call", name="write",
                         args={"path": "x.txt", "content": "junk"}))
        self.assertNotEqual(env.state_digest(), initial_digest)
        env.reset(handle)
        self.assertEqual(env.state_digest(), initial_digest)
        self.assertEqual(env.snapshot(), INITIAL_FILES)
        self.assertEqual(env.seed, SEED)


class TestJsonlRoundTrip(unittest.TestCase):
    def test_jsonl_round_trip(self) -> None:
        traj1 = record_test_trajectory("8.1/custom/file-task-test/run-0001")
        traj2 = record_test_trajectory("8.1/custom/file-task-test/run-0002")
        # 第二条改一步内容，保证两条不相同、往返不串行
        traj2.steps[0].action.args["content"] = "other:\n"
        traj2.validate()
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "trajs.jsonl"
            self.assertEqual(write_jsonl(target, [traj1, traj2]), 2)
            loaded = read_jsonl(target)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].to_dict(), traj1.to_dict())
        self.assertEqual(loaded[1].to_dict(), traj2.to_dict())


if __name__ == "__main__":
    unittest.main()
