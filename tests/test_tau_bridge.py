"""tau_bridge 桥接测试。

两层：
1. 纯函数层（不依赖 tau2 导入，系统 3.14 也必须过）：canonical digest
   确定性/键序无关/形状校验、reset_handle 往返与非法句柄拒绝、
   snapshot_env 双库形状（鸭子类型 fake env，无真 tau2）、
   TauRealEnv 未 reset 的 apply/state_digest 显式失败。
2. 真导入冒烟（默认 skip）：仅当环境变量 TAU_BRIDGE_REAL_SMOKE=1 且
   tau2 可真导入（3.13 venv）时跑一例：官方 registry 加载 mock 任务 →
   repo_task_from_tau → recorder 录放 100% → 官方终态判定 reward=1.0。

跑法（仓库根目录）：
  python3 -m unittest discover -s tests -v                       # 纯函数层
  TAU_BRIDGE_REAL_SMOKE=1 /tmp/opencode/tau-venv313/bin/python \
      -m unittest tests.test_tau_bridge -v                        # 含真冒烟
"""

from __future__ import annotations

import copy
import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from tau_bridge import (  # noqa: E402
    TauRealEnv,
    canonical_state_digest,
    make_reset_handle,
    official_hashes,
    parse_reset_handle,
    snapshot_env,
)
from trajectory import Action  # noqa: E402

AGENT_DB = {
    "tasks": {"task_1": {"task_id": "task_1", "title": "Test task",
                         "description": "A test task", "status": "pending"}},
    "users": {"user_1": {"user_id": "user_1", "name": "Test User",
                         "tasks": ["task_1"]}},
}
USER_DB = {
    "notifications": {"notif_1": {
        "notification_id": "notif_1",
        "message": "Task 'Test task' has been assigned to you.",
        "status": "unread", "task_id": "task_1"}},
}


class _FakeDB:
    def __init__(self, data):
        self._data = data

    def model_dump(self, mode=None):
        assert mode == "json", f"snapshot_env 应以 mode='json' 导出，实际 mode={mode!r}"
        return copy.deepcopy(self._data)


class _FakeTools:
    def __init__(self, db):
        self.db = db


class _FakeEnv:
    """鸭子类型真 Environment 子集：tools.db / user_tools.db / get_*_hash。"""

    def __init__(self, agent_db, user_db):
        self.tools = _FakeTools(_FakeDB(agent_db))
        self.user_tools = _FakeTools(_FakeDB(user_db))

    def get_db_hash(self):
        return "official-agent-hash"

    def get_user_db_hash(self):
        return "official-user-hash"


class TestCanonicalDigest(unittest.TestCase):
    def test_digest_deterministic_and_key_order_independent(self):
        snap = {"agent_db": copy.deepcopy(AGENT_DB), "user_db": copy.deepcopy(USER_DB)}
        reordered = {
            "user_db": {"notifications": {"notif_1": dict(
                reversed(list(USER_DB["notifications"]["notif_1"].items())))}},
            "agent_db": copy.deepcopy(AGENT_DB),
        }
        self.assertEqual(canonical_state_digest(snap), canonical_state_digest(reordered))
        self.assertEqual(canonical_state_digest(snap), canonical_state_digest(snap))
        self.assertRegex(canonical_state_digest(snap), r"^[0-9a-f]{64}$")

    def test_digest_changes_when_db_changes(self):
        before = canonical_state_digest({"agent_db": AGENT_DB, "user_db": USER_DB})
        changed_agent = copy.deepcopy(AGENT_DB)
        changed_agent["tasks"]["task_1"]["status"] = "completed"
        after = canonical_state_digest({"agent_db": changed_agent, "user_db": USER_DB})
        self.assertNotEqual(before, after)

    def test_digest_rejects_bad_shapes(self):
        for bad in (None, [], {"agent_db": {}}, {"user_db": {}},
                    {"agent_db": [], "user_db": {}}, {"agent_db": {}, "user_db": "x"}):
            with self.assertRaises(ValueError, msg=f"应拒绝 snapshot={bad!r}"):
                canonical_state_digest(bad)


class TestResetHandle(unittest.TestCase):
    def test_handle_roundtrip(self):
        handle = make_reset_handle(7, "create_task_1_with_env_assertions", AGENT_DB, USER_DB)
        payload = parse_reset_handle(handle)
        self.assertEqual(payload["kind"], "tau-real")
        self.assertEqual(payload["seed"], 7)
        self.assertEqual(payload["task_id"], "create_task_1_with_env_assertions")
        self.assertEqual(payload["agent_db"], AGENT_DB)
        self.assertEqual(payload["user_db"], USER_DB)

    def test_handle_rejects_bad_input(self):
        for bad in (None, "", "   ", "tau-adapter://v1/whatever", "tau-real://v1/not-base64!!"):
            with self.assertRaises(ValueError, msg=f"应拒绝 handle={bad!r}"):
                parse_reset_handle(bad)

    def test_make_handle_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            make_reset_handle(True, "t", AGENT_DB, USER_DB)  # bool 不是 seed
        with self.assertRaises(ValueError):
            make_reset_handle(0, "", AGENT_DB, USER_DB)


class TestSnapshotFromFakeEnv(unittest.TestCase):
    def test_snapshot_env_dual_db_shape(self):
        snap = snapshot_env(_FakeEnv(AGENT_DB, USER_DB))
        self.assertEqual(snap, {"agent_db": AGENT_DB, "user_db": USER_DB})
        # 快照必须能直接喂 canonical digest（真路径同口径）
        self.assertRegex(canonical_state_digest(snap), r"^[0-9a-f]{64}$")

    def test_official_hashes_passthrough(self):
        hashes = official_hashes(_FakeEnv(AGENT_DB, USER_DB))
        self.assertEqual(hashes["agent_db_hash_official"], "official-agent-hash")
        self.assertEqual(hashes["user_db_hash_official"], "official-user-hash")


class TestTauRealEnvGuards(unittest.TestCase):
    def test_apply_before_reset_fails_loudly(self):
        env = TauRealEnv()
        with self.assertRaises(RuntimeError):
            env.apply(Action(type="tool_call", name="create_task", args={}))
        with self.assertRaises(RuntimeError):
            env.state_digest()

    def test_reset_rejects_foreign_handle(self):
        env = TauRealEnv()
        with self.assertRaises(ValueError):
            env.reset("memfs://v1/abc")


def _real_tau2_available():
    try:
        import tau2.registry  # noqa: F401
        return True, ""
    except Exception as error:  # noqa: BLE001
        return False, f"tau2 真导入不可用: {type(error).__name__}: {error}"


@unittest.skipUnless(os.environ.get("TAU_BRIDGE_REAL_SMOKE") == "1",
                     "真导入冒烟默认关：设 TAU_BRIDGE_REAL_SMOKE=1 并在 3.13 venv 内跑")
class TestRealTauSmoke(unittest.TestCase):
    """真环境一例：录放 100% + 官方终态判定 reward=1.0（无 LLM）。"""

    def test_real_mock_roundtrip_and_official_evaluation(self):
        available, reason = _real_tau2_available()
        if not available:
            self.skipTest(reason)
        from recorder import record, replay
        from tau_bridge import (
            evaluate_official,
            load_mock_tasks,
            repo_task_from_tau,
            scripted_actions,
        )
        from trajectory import Provenance

        tasks = load_mock_tasks()
        task = next(t for t in tasks
                    if t.id == "create_task_1_with_env_assertions")
        repo_task = repo_task_from_tau(task, seed=0)
        self.assertTrue(repo_task.reset_handle.startswith("tau-real://v1/"))
        actions = scripted_actions(task)
        self.assertGreaterEqual(len(actions), 1)

        env = TauRealEnv(task=task, seed=0)
        trajectory = record(
            env, repo_task, actions, "8.1/tau-real/test-smoke",
            provenance=Provenance(agent_model="rule:scripted-oracle(gold-actions)",
                                  seed=0))
        report = replay(trajectory, TauRealEnv(task=task, seed=0))
        self.assertTrue(report.is_replayable,
                        f"回放须双 100%: {report.to_dict()}")

        terminal = evaluate_official(task, list(env.messages))
        self.assertTrue(terminal["success"], f"官方判定须过: {terminal}")
        self.assertEqual(terminal["reward"], 1.0)


if __name__ == "__main__":
    unittest.main()
