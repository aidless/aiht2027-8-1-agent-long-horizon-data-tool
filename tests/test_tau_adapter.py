"""tau_adapter 形状适配层契约测试（仅标准库 unittest，不 import tau2）。

覆盖：与真仓 mock 对齐的工具注册表、Action.compare_with_tool_call 语义、
经 recorder 录放一致（硬门 100%）、终态判定独立于录制环境（新环境算分、
传入环境不被判定改动）、reward_basis 分量门控、篡改回放定位、
reset_handle 往返、repo Task 转换、缺口留痕常量。

跑法（仓库根目录）：python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from recorder import record, replay  # noqa: E402
from tau_adapter import (  # noqa: E402
    SHAPE_ADAPTER_NOT_REAL_INTEGRATION,
    AdapterEnv,
    EnvAssertion,
    EnvFunctionCall,
    EvaluationCriteria,
    InitializationData,
    InitialState,
    RewardType,
    TauAction,
    TauTask,
    consistency_report,
    default_mock_db,
    evaluate_task,
    initial_env_for_task,
    mock_domain_spec,
    parse_adapter_handle,
    target_db_hash,
    to_repo_task,
)
from trajectory import Action, Trajectory  # noqa: E402


def make_create_task() -> TauTask:
    return TauTask(
        id="create_task_1",
        ticket="Create a new task called 'Important Meeting' for user_1.",
        evaluation_criteria=EvaluationCriteria(
            actions=[TauAction(action_id="create_1", name="create_task",
                               arguments={"user_id": "user_1", "title": "Important Meeting"})],
            env_assertions=[EnvAssertion(
                env_type="assistant", func_name="assert_task_status",
                arguments={"task_id": "task_2", "expected_status": "pending"})],
            reward_basis=[RewardType.DB, RewardType.ENV_ASSERTION],
        ),
    )


def record_create() -> Trajectory:
    task = make_create_task()
    repo_task = to_repo_task(task, seed=0)
    actions = [
        Action(type="tool_call", name="get_users", args={}),
        Action(type="tool_call", name="create_task",
               args={"user_id": "user_1", "title": "Important Meeting"}),
    ]
    return record(AdapterEnv(seed=0), repo_task, actions, "8.1/tau-adapter/create_task_1/run-test")


class TestDomainSpecAgainstRealMock(unittest.TestCase):
    """注册表须与 tau2-bench ac0d50e 的 domains/mock 实测形状一致（非自创工具名）。"""

    def test_tool_registry_matches_probed_mock_tools(self) -> None:
        spec = mock_domain_spec()
        self.assertEqual(spec.domain_name, "mock")
        self.assertEqual(
            {t.name: (t.tool_type, t.mutates_state) for t in spec.tools},
            {"create_task": ("WRITE", True), "get_users": ("READ", False),
             "update_task_status": ("WRITE", True),
             "transfer_to_human_agents": ("GENERIC", False)},
        )
        self.assertEqual(
            {t.name: (t.tool_type, t.mutates_state) for t in spec.user_tools},
            {"check_notifications": ("READ", False),
             "dismiss_notification": ("WRITE", True)},
        )

    def test_assert_helpers_are_not_tools(self) -> None:
        spec = mock_domain_spec()
        tool_names = {t.name for t in spec.tools} | {t.name for t in spec.user_tools}
        for helper in spec.env_functions:
            self.assertNotIn(helper, tool_names)

    def test_default_db_matches_clone_shape(self) -> None:
        self.assertEqual(default_mock_db()["tasks"]["task_1"]["status"], "pending")
        self.assertEqual(default_mock_db()["users"]["user_1"]["tasks"], ["task_1"])


class TestTauActionCompare(unittest.TestCase):
    def test_compare_args_subset_semantics(self) -> None:
        gold = TauAction(action_id="a1", name="create_task",
                         arguments={"user_id": "user_1", "title": "X", "description": "d"},
                         compare_args=["user_id", "title"])
        self.assertTrue(gold.compare_with_tool_call(
            "create_task", {"user_id": "user_1", "title": "X", "description": "OTHER"}))
        self.assertFalse(gold.compare_with_tool_call(
            "create_task", {"user_id": "user_1", "title": "Y"}))
        self.assertFalse(gold.compare_with_tool_call(
            "get_users", {"user_id": "user_1", "title": "X"}))

    def test_compare_all_args_by_default(self) -> None:
        gold = TauAction(action_id="a1", name="update_task_status",
                         arguments={"task_id": "task_1", "status": "completed"})
        self.assertTrue(gold.compare_with_tool_call(
            "update_task_status", {"task_id": "task_1", "status": "completed"}))
        self.assertFalse(gold.compare_with_tool_call(
            "update_task_status", {"task_id": "task_1", "status": "pending"}))


class TestAdapterRecordReplay(unittest.TestCase):
    def test_record_replay_full_consistency(self) -> None:
        traj = record_create()
        report = replay(traj, AdapterEnv(seed=0))
        self.assertEqual(report.total_steps, 2)
        self.assertEqual(report.matched_steps, 2)
        self.assertEqual(report.consistency_rate, 1.0)
        self.assertEqual(report.completeness_rate, 1.0)
        self.assertTrue(report.is_replayable)

    def test_tampered_step_detected(self) -> None:
        data = record_create().to_dict()
        data["steps"][1]["action"]["args"]["title"] = "Forged Meeting"
        tampered = Trajectory.from_dict(data)
        report = replay(tampered, AdapterEnv(seed=0))
        self.assertLess(report.consistency_rate, 1.0)
        self.assertEqual(report.first_mismatch_step_id, 1)
        self.assertFalse(report.is_replayable)

    def test_reset_handle_roundtrip_restores_db(self) -> None:
        env = AdapterEnv(seed=3)
        handle = env.initial_handle()
        seed, agent_db, user_db = parse_adapter_handle(handle)
        self.assertEqual(seed, 3)
        self.assertEqual(agent_db, default_mock_db())
        digest0 = env.state_digest()
        env.use_tool("create_task", user_id="user_1", title="Noise")
        self.assertNotEqual(env.state_digest(), digest0)
        env.reset(handle)
        self.assertEqual(env.state_digest(), digest0)
        self.assertEqual(env.get_db_hash(), target_db_hash(TauTask(id="x", ticket="t")))

    def test_missing_handle_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AdapterEnv(seed=0).reset("")

    def test_unknown_tool_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AdapterEnv(seed=0).use_tool("delete_everything")

    def test_create_unknown_user_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AdapterEnv(seed=0).use_tool("create_task", user_id="ghost", title="X")


class TestEvaluateIndependent(unittest.TestCase):
    def test_equivalent_path_passes_db_basis(self) -> None:
        # gold 只有 create；被评多一步 read（不改状态）⇒ 终态等价仍过 DB 基
        task = make_create_task()
        verdict = evaluate_task(task, [
            ("get_users", {}),
            ("create_task", {"user_id": "user_1", "title": "Important Meeting"}),
        ])
        self.assertTrue(verdict["components"]["DB"])
        self.assertTrue(verdict["success"])
        self.assertEqual(verdict["reward"], 1.0)

    def test_wrong_end_state_fails_db_basis(self) -> None:
        task = make_create_task()
        verdict = evaluate_task(task, [
            ("create_task", {"user_id": "user_1", "title": "Wrong Meeting"}),
        ])
        self.assertFalse(verdict["components"]["DB"])
        self.assertFalse(verdict["success"])

    def test_env_assertion_gates_only_when_in_basis(self) -> None:
        # 同一被评：断言失败。basis 含 ENV_ASSERTION ⇒ 整体失败；不含 ⇒ DB 过即过。
        task = make_create_task()
        wrong_assert = TauTask(
            id=task.id, ticket=task.ticket,
            evaluation_criteria=EvaluationCriteria(
                actions=task.criteria().actions,
                env_assertions=[EnvAssertion(
                    env_type="assistant", func_name="assert_task_status",
                    arguments={"task_id": "task_2", "expected_status": "completed"})],
                reward_basis=[RewardType.DB, RewardType.ENV_ASSERTION]))
        calls = [("create_task", {"user_id": "user_1", "title": "Important Meeting"})]
        self.assertFalse(evaluate_task(wrong_assert, calls)["success"])
        db_only = TauTask(
            id=task.id, ticket=task.ticket,
            evaluation_criteria=EvaluationCriteria(
                actions=task.criteria().actions,
                env_assertions=wrong_assert.criteria().env_assertions,
                reward_basis=[RewardType.DB]))
        self.assertTrue(evaluate_task(db_only, calls)["success"])

    def test_evaluate_does_not_mutate_passed_env(self) -> None:
        env = AdapterEnv(seed=0)
        env.use_tool("create_task", user_id="user_1", title="Important Meeting")
        before = (env.state_digest(), env.get_db_hash())
        verdict = evaluate_task(make_create_task(), [], predicted_env=env)
        self.assertTrue(verdict["success"])
        self.assertEqual((env.state_digest(), env.get_db_hash()), before)

    def test_nl_assertion_basis_explicitly_unjudged(self) -> None:
        task = TauTask(
            id="nl", ticket="t",
            evaluation_criteria=EvaluationCriteria(
                nl_assertions=["agent confirmed"], reward_basis=[RewardType.NL_ASSERTION]))
        verdict = evaluate_task(task, [])
        self.assertIsNone(verdict["components"]["NL_ASSERTION"])
        self.assertFalse(verdict["success"])

    def test_action_basis_requires_gold_calls(self) -> None:
        task = TauTask(
            id="act", ticket="t",
            evaluation_criteria=EvaluationCriteria(
                actions=[TauAction(action_id="u1", name="update_task_status",
                                   arguments={"task_id": "task_1", "status": "completed"})],
                reward_basis=[RewardType.ACTION]))
        self.assertFalse(evaluate_task(task, [])["components"]["ACTION"])
        self.assertTrue(evaluate_task(
            task, [("update_task_status", {"task_id": "task_1", "status": "completed"})]
        )["components"]["ACTION"])


class TestRepoTaskConversionAndInitialState(unittest.TestCase):
    def test_to_repo_task_shape(self) -> None:
        task = make_create_task()
        repo_task = to_repo_task(task, seed=0)
        self.assertEqual(repo_task.task_id, "create_task_1")
        self.assertEqual(repo_task.domain, "mock")
        self.assertTrue(repo_task.reset_handle.startswith("tau-adapter://v1/"))
        self.assertTrue(repo_task.goal_state_ref.startswith("tau-db-hash:"))
        repo_task.validate()  # 含 reset_handle 必填硬门

    def test_initialization_actions_applied(self) -> None:
        task = TauTask(
            id="init-act", ticket="t",
            initial_state=InitialState(initialization_actions=[
                EnvFunctionCall(env_type="user", func_name="add_notification",
                                arguments={"notification_id": "notif_9",
                                           "message": "hi", "task_id": "task_1"})]))
        env = initial_env_for_task(task)
        notes = env.use_user_tool("check_notifications")
        self.assertIn("notif_9", {n["notification_id"] for n in notes})

    def test_initialization_data_applied(self) -> None:
        task = TauTask(
            id="init-data", ticket="t",
            initial_state=InitialState(initialization_data=InitializationData(
                agent_data={"tasks": {"task_9": {"task_id": "task_9", "title": "Seeded",
                                                  "description": None, "status": "pending"}}})))
        env = initial_env_for_task(task)
        self.assertIn("task_9", env.agent_db()["tasks"])

    def test_message_history_rejected_not_ignored(self) -> None:
        task = TauTask(id="hist", ticket="t",
                       initial_state=InitialState(message_history=[{"role": "user"}]))
        with self.assertRaises(ValueError):
            initial_env_for_task(task)

    def test_env_assertion_via_run_env_assertion(self) -> None:
        env = AdapterEnv(seed=0)
        ok = env.run_env_assertion(EnvAssertion(
            env_type="assistant", func_name="assert_task_status",
            arguments={"task_id": "task_1", "expected_status": "pending"}))
        self.assertTrue(ok)
        with self.assertRaises(AssertionError):
            env.run_env_assertion(EnvAssertion(
                env_type="assistant", func_name="assert_task_status",
                arguments={"task_id": "task_1", "expected_status": "completed"}))


class TestConsistencyHonesty(unittest.TestCase):
    def test_label_and_gaps_present(self) -> None:
        self.assertIn("≠", SHAPE_ADAPTER_NOT_REAL_INTEGRATION)
        report = consistency_report()
        self.assertEqual(report["label"], SHAPE_ADAPTER_NOT_REAL_INTEGRATION)
        self.assertTrue(report["aligned"])
        joined = " ".join(report["gaps"])
        self.assertIn("冻结", joined)  # 明说无冻结 50 题集冒充
        self.assertIn("message_history", joined)

    def test_tau_task_dict_roundtrip_shape(self) -> None:
        task = make_create_task()
        data = copy.deepcopy(task.to_dict())
        self.assertEqual(data["evaluation_criteria"]["reward_basis"], ["DB", "ENV_ASSERTION"])
        self.assertEqual(data["evaluation_criteria"]["actions"][0]["name"], "create_task")
        self.assertEqual(data["shape_adapter_not_real_integration"],
                         SHAPE_ADAPTER_NOT_REAL_INTEGRATION)


if __name__ == "__main__":
    unittest.main()
