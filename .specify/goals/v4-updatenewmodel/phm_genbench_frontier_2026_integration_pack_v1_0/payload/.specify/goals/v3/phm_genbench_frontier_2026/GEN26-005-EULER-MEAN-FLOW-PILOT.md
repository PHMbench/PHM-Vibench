/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-005-EULER-MEAN-FLOW-PILOT

## Objective
实现 JVP-free Euler Mean Flow exploratory pilot，而不是继续使用 Rectified Flow wrapper。

## Why
EMF 的工程价值是 long-range trajectory consistency 与 JVP-free 训练；必须有独立目标。

## Scope
允许新增：
- `src/task_factory/Components/generative/losses/euler_mean_flow.py`
- `src/task_factory/task/generative/euler_mean_flow.py`
- `configs/base/task/generative_euler_mean_flow.yaml`
- `configs/demo/10_generative/dummy_generative_euler_mean_flow.yaml`
- `test/generative/test_euler_mean_flow.py`

## Out of scope
不声称 faithful MeanFlow；不实现 JVP；不 benchmark-valid。

## Required behavior
1. 实现文档化的 JVP-free surrogate。
2. 支持 u-prediction 或 x1-prediction，配置中显式选择。
3. one-step sample NFE=1。
4. manifest 记录 `jvp_free=true` 与 target type。
5. 旧 meanflow wrapper 标记 deprecated experimental wrapper。

## Deliverables
- EMF loss/task/config/tests
- registry status update

## Acceptance criteria
- finite loss/backward
- target variants tested
- dummy preflight passes
- paperpack 显示 EMF exploratory pilot，而非 MeanFlow faithful reproduction

## Validation commands
```bash
python -m pytest test/generative/test_euler_mean_flow.py
python main.py --config configs/demo/10_generative/dummy_generative_euler_mean_flow.yaml --preflight-only
python -m scripts.validate_docs
```

## Failure handling
如果公式细节与原文无法确认，不得自行简化后称 EMF；应停留 design-only 并记录 blocker。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
