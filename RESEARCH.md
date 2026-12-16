# 研究计划 · 课题 8.1 构建 Agent 长程推理数据的开源工具

立项日期：2026-12-15。本文只分已验证和未验证两类，不把计划写成结论。

## 要回答的问题

- RQ1：真实工作空间转成可重置任务的成本如何？
- RQ2：轨迹记录的完整度和可回放性如何验收？
- RQ3：导出数据对下游训练或评测的可用性如何？

## 已经验证的

- 官网课题信息：课题名、方向、Mentor 和摘要来自赛事主页 https://modelscope.cn/active/AIHT2027（2026-12-14 读取）。
- 本地管线：标准库环境探针和单元测试在本仓可跑，探针只报告缺件。
  本机具体缺哪些包、命令、数据和算力，以 `python3 src/env_probe.py --output results/env_probe.json` 的输出为准。

## 未验证的（不能引用为结论）

- 核心方法在本课题的真实数据、真实硬件和真实负载上是否成立：未知。
- 任何性能、准确率、收益数字：本仓目前没有实测数字，对外引用时不得编造。

第一步（先做什么）：

- 先选一个小场景，定任务重置与轨迹 schema
- 录制一条可回放轨迹并验证执行一致性
- 再扩展场景和导出格式，不先做大而全工具

## 数据需求

| 数据 | 用途 | 状态 |
| --- | --- | --- |
| 本地探针与配置 | 量清缺件，排开工顺序 | 已有（`src/env_probe.py`、`topic_config.json`） |
| 上游代码或公开数据 | 复现基线、做最小对照 | 待选型并固定版本，未确认前不写死名字之外的参数 |
| 赛事真实数据或算力环境 | 本课题要求的正式评测 | 待向 Mentor 确认获取方式 |

`topic_config.json` 里的 `required_paths` 是开工前要就位的本地路径，探针会逐项报缺。

## 算力需求

- 纯 CPU 可起步；具体科研或工业场景待选定

原则：没有确认的算力不写死型号和额度；本机资源只够标准库探针和小规模冒烟时，文档会明说，不外推正式结论。

## 里程碑与截止（官网：报名截止 2027-01-10，最终提交 2027 年 3 月上旬）

1. 2026-12：立项仓 + 环境探针 + 研究计划（本仓当前状态）。
2. 2027-01：确认真实数据、算力和硬件获取途径；拿到后先复现基线并存原始数字。
3. 2027-02：完成核心原型最小闭环，同口径对照并记录失败案例。
4. 2027-03 上旬：交付可运行、可复现的开源件（代码、文档、测试、复现脚本、结果），同步发魔搭社区与 GitHub，课题交付形态以官网该题详情为准。

## 放弃条件（预先写死，避免沉没成本）

- 若真实数据或算力在报名窗口内拿不到：结论只能停在本地冒烟级别，明确标注不可外推，不冒充完成课题。
- 若最小闭环的对照数字不成立：保留证伪记录并转次优方案，不换评测口径凑正结论。
- 若某项前置依赖（上游、硬件、授权）确认不可得：及时与 Mentor 沟通降级范围并写进仓库，不静默拖延。

## 风险

- 课题真实数据、算力或硬件可能只在赛事环境内可得，本地节奏会被报名审核和资源排队卡住。
- 上游版本变化会导致基线漂移，开工后必须固定 commit 和环境并存原始输出。
- 本机同时跑多项重任务时墙钟会明显变长，跑数时选空闲时段并记录机器状态。

## 深入研究结论（2026-12-16 回写）

- 分档：A 档（纯 CPU）。
- 最小切口：选小场景（首选 τ²/τ³-bench mock 或 airline 单域，备选自建文件任务）：任务定义→可重置环境→录一条轨迹→回放比对→导出 JSONL 只交付闭环+一致性验收报告；四题共用同一轨迹 schema，reset_handle 必填，无句柄轨迹不得进 G04/G05 评测集。
- 判据硬门：硬门预先写死：回放步级 state_digest_after 与录制时 100% 一致且三元组完整度 100% 才算可回放；任一步不一致记录类别（时间依赖/随机源/外部 IO）回炉，禁用大体一致放行。
- 当前阻塞/下一步：正式科研/工业场景待选定，公开域可绕过先行；需 pydantic/datasets（本机未装，属管线前置）。
- 依据：本地五簇深挖档案 `aiht2027-research/dossiers/agent-data-eval-cluster.md §3.1`（外部数字仅引用其中已核验标注者，未核实项不得引用）。本节是研究设计回写，不代表核心原型已完成。

## 本轮实测（2026-12-16 全做批次）

最小可回放闭环原型已落地并实测（Python 3.14，仅标准库，dataclass 实现 schema；pydantic/datasets 未装，不依赖）：

- 产物：`src/trajectory.py`（档案 §2 schema + JSONL 导出/读入 + 缺 `reset_handle` 拒绝进评测集的校验）、`src/workspace_env.py`（确定性内存文件系统 write/append/read/delete/list，状态=文件字典，digest=规范序列化后 sha256，按 `memfs://v1/` 句柄含 seed+初始状态重置）、`src/recorder.py`（录制器 + 回放器，逐步比对 `state_digest_after`，报告一致率、首个不一致步与类别归因 time_dependency/random_source_unfixed/external_io/state_divergence）、`scripts/run_demo.py`、`tests/test_trajectory.py`。
- 实测数字（`python3 scripts/run_demo.py`，6 步文件任务：建 summary.txt、追加、读回、写草稿、删草稿）：回放一致率 100%（6/6 步）、完整度 100%、首个不一致步骤为 null、`outcome.success=true`（reward 1.0，verifier `memfs-end-state-v1`）；终态文件 `notes.txt="hello\nworld\n"`、`summary.txt="summary:\nhello\n"`、`tmp.txt="scratch\n"`。导出 `results/demo_trajectories.jsonl` 与 `results/demo.json`；连跑两次两文件 sha256 一致（demo.json `c6b373c1…`、jsonl `bfc813bc…`），时间戳为固定基时刻+步号秒数，不用真实墙钟。
- 测试：`python3 -m unittest discover -s tests -v` 共 12 项全过（原探针 3 项 + 新增 9 项），覆盖缺 reset_handle 拒绝（校验/读入/录制/写出四入口）、录放一致 100% 硬门、篡改第 2 步参数后回放检出且 `first_mismatch_step_id=2`、JSONL 双轨迹往返一致、按句柄重置恢复初始 digest。
- 限制（不得外推）：仅迷你内存工作空间 + 脚本动作序列（agent_model=`unknown`，无真实 Agent/模型参与），单条轨迹；非 τ²-bench（τ³）真实环境，未接 airline/mock 域与真实 DB/工具，`goal_state_ref` 终态判定为自建字典比对。故本轮只证「schema+可重置+录放比对」闭环自洽；τ 域接入（mock/airline 本地环境、句柄映射到 DB snapshot、完整度/一致率同口径复测）与转换成本（人时/任务）为下一步，未测不写数字。

## τ²-bench 接入尝试（2026-12-16 目标轮次 2）

结果：**降级（形状适配 ≠ 真实接入）**。真实接入未达成，原因与证据如下，不冒充接入成功。

尝试过程（限时，每步留痕）：

1. 浅克隆成功：`git clone --depth 1 https://github.com/sierra-research/tau2-bench /tmp/opencode/tau2-bench`，HEAD=`ac0d50e8897c12788a52b16cf57cc1d148715637`（`ac0d50e Merge pull request #892 …`）。结构：`src/tau2/{domains/{mock,airline,retail,telecom,banking_knowledge,intake},environment,data_model,Evaluator…}`、`data/tau2/domains/mock/{db.json,user_db.json,tasks.json(10 题),policy.md}`。mock 域进程内 DB 属实（`MockDB` pydantic 模型 + `MockTools`），工具为 `create_task/get_users/update_task_status/transfer_to_human_agents`，user 工具 `check_notifications/dismiss_notification`，`assert_*` 非工具、经 `EnvAssertion` 调用。
2. 官方 import 失败（真实路径，非桩）：子进程 `PYTHONPATH=<克隆>/src python3 -c "from tau2.domains.mock.environment import get_environment; …"` ⇒ `ModuleNotFoundError: No module named 'loguru'`（`tau2/__init__` 先拉 runner/agent/orchestrator 全图）。缺件清单（`importlib.util.find_spec` 实测）：核心依赖缺 `litellm、loguru、docstring_parser、deepdiff、addict、toml、typer、pandas` 共 8 件（已有 pydantic/numpy/rich/fastapi 等）；且克隆 `pyproject.toml` 写 `requires-python = ">=3.12,<3.14"`，本机 Python 3.14.4 与上限冲突。按约束（仅标准库+numpy、5 分钟时间盒、不强行 pip 大装 litellm/pandas、不向外部 LLM API 发请求）停止追装，转降级。
3. 桩探针（仅 /tmp，不进本仓，仅作形状证据）：以 5 个临时桩模块（loguru/docstring_parser/addict/toml/deepdiff）并绕过 `tau2/__init__` 后，真 `get_environment()` 可运行：初始 DB hash `107f83a7…`，`create_task(user_1, Important Meeting)` 后确定性变为 `3b82583d…`，全新环境回放同序列 hash 复现，`assert_task_status(completed)` 断言路径通，mock 任务共 10 个（`create_task_1` 等，split base 全含）。结论：mock 核心逻辑本身轻量，但官方入口依赖图重——这是降级而非硬凑的依据；桩是假实现，不冒充真依赖、不入仓。

降级交付（仓内）：

- `src/tau_adapter.py`：按上述实测形状实现 `DomainSpec`（工具注册表）、`TauTask/TauAction/EnvFunctionCall/EnvAssertion/EvaluationCriteria/InitialState`、`AdapterEnv`（包装 `MemoryWorkspace`，DB 存 `db.json`，满足 recorder 的 `reset/apply/state_digest` 协议）、`to_repo_task()`（tau Task → 本仓 Task，`goal_state_ref=tau-db-hash:<目标hash>`）、`evaluate_task()`（独立终态判定：新环境回放 gold actions 得目标 hash 再比对，`reward_basis` 分量门控，与录制环境分离）。`CONSISTENCY` 写明对齐项（工具名/类型、Task/Action/Criteria 形状、DB 基终态、初始 DB 与克隆仓 `db.json/user_db.json` 逐字同形）与缺口（无 pydantic 真 DB 状态机故 hash 值不可与真仓互比、无冻结 50 题集——mock 仅 10 题且不在 text-v1 的 airline/retail/telecom 50/域之列、`message_history` 显式拒绝、`NL_ASSERTION` 无 judge 记 null、无对话编排）。模块头与常量 `SHAPE_ADAPTER_NOT_REAL_INTEGRATION` 明确标注「形状适配 ≠ 真实接入」。
- `scripts/run_tau_adapter_demo.py` + `results/tau_adapter_demo.json`（含完整尝试记录）+ `results/tau_adapter_trajectories.jsonl`：注册 2 个同真仓形状任务（`create_task_1`、`update_task_with_user_tools`），脚本化 oracle（无 LLM）经 recorder 录放：每任务 2 步、回放 2/2、一致率 100%、完整度 100%、终态独立判定 `success=true/reward=1.0`；gold hash 分别 `1301c58d…/e6af69c2…`（适配层字典 hash，与真仓 hash 不可互比）；连跑两次两文件 sha256 一致（不含墙钟）。
- `tests/test_tau_adapter.py`：新增 24 项（注册表与真 mock 对齐、防自创工具名、compare_args 子集语义、录放 100% 硬门、篡改第 2 步检出且定位、独立判定不改传入环境、basis 门控含 NL=null 显式失败、等价路径过 DB 基、错误终态必失败、`initialization_data/actions` 生效而 `message_history` 拒绝、缺口留痕）。全量 `python3 -m unittest discover -s tests` 共 36 项全过。

真实域接入的下一步前置（未满足前不得称真实接入）：① Python 3.12/3.13 环境（或上游放宽 `<3.14` 后在 3.14 复测）；② 按克隆仓 `uv.lock/pyproject` 装核心依赖（litellm 钉版 `>=1.80.15,<1.82.7`、pandas、loguru、docstring-parser、deepdiff、addict、toml、typer 等）；③ 以官方 `get_environment()/get_tasks()` 注册真任务，把本仓 `state_digest` 映射到真 `DB.get_hash()` 同口径复测一致率；④ 冻结集口径固定：airline/retail/telecom `text-v1` 每域 50 题，mock 域以克隆仓 10 题为准、固定 commit 并存原始输出；⑤ 若需 `NL_ASSERTION`/LLM 用户须备外部 LLM API 密钥（本轮按约束未验证、零请求）。
