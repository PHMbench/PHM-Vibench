/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-012-FRONTIER-E2E-DUMMY-PILOT

## Objective
执行并验证 frontier 2026 dummy 端到端 pilot：CFM、RF、DDPM、OT-NFM、Transition Flow、Euler Mean Flow 完成 train/sample/eval/paperpack。

## Why
这是本包的最终可运行目标，用于证明集成和证据链可用；它不是 benchmark-valid 论文结果。

## Scope
允许执行：
- frontier pack validation
- config preflight
- frontier pilot runner `--execute`
- paperpack and reviewer
允许写 `results/demo/frontier_2026_pilot/`。

## Out of scope
不运行真实六数据集；不把 smoke 结果写入论文主表；不升级 benchmark-valid；不执行 CoGenCast/physical field runtime。

## Required behavior
1. 验证 10 method cards 与 registry。
2. 对 6 个 runnable methods 做 preflight。
3. runner 顺序执行四阶段。
4. 每个成功方法必须有 stage ledger、sample manifest、eval evidence、metrics、paperpack。
5. OT-NFM/Transition/EMF 标记 exploratory。
6. W-Flow/Drifting 只验证 toy tests。
7. CoGenCast/physical field 只验证 docs。
8. 最后运行 reviewer 并输出 FINAL_SMOKE_STATUS.md。

## Deliverables
- `frontier_pilot_status.csv`
- per-method four-stage artifacts
- `FINAL_SMOKE_STATUS.md`
- reviewer report

## Acceptance criteria
- CFM/RF/DDPM 现有 baseline smoke 通过
- OT-NFM/Transition/EMF runtime smoke 通过
- toy tests 通过
- no placeholder paths
- no benchmark-valid claim
- `FINAL_SMOKE_STATUS.md` records reviewer decision, changed files, unresolved
  blockers, and next goal
- reviewer PASS 或 PASS_WITH_WARNINGS，无 runtime BLOCKING

## Validation commands
```bash
python -m scripts.validate_frontier_2026_pack
python -m pytest test/generative/test_frontier_method_registry.py
python -m pytest test/generative/test_one_step_map_interface.py
python -m pytest test/generative/test_ot_nfm_loss.py
python -m pytest test/generative/test_transition_flow.py
python -m pytest test/generative/test_euler_mean_flow.py
python -m pytest test/generative/test_wflow_drifting_toy.py
python -m pytest test/generative/test_frontier_promotion_gate.py
python -m pytest test/generative/test_frontier_pilot_runner.py
python -m scripts.generative_frontier_pilot --matrix configs/paper/phm_generative/frontier_2026_pilot_matrix.yaml --execute
test -f results/demo/frontier_2026_pilot/FINAL_SMOKE_STATUS.md
rg -n "Decision|Changed Files|New Goal Required|PASS|PASS_WITH_WARNINGS|BLOCKED" results/demo/frontier_2026_pilot/FINAL_SMOKE_STATUS.md
python -m scripts.validate_docs
```

## Failure handling
任何方法失败都保留 status/reason。若新 frontier 方法失败，不影响已有 CFM/RF/DDPM 结果，但最终状态必须 PARTIAL，不得写 PASS。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
