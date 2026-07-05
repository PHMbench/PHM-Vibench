/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-010-FRONTIER-PROMOTION-GATE

## Objective
实现 frontier method promotion gate，阻止 placeholder、toy-only、证据不足方法进入 benchmark-valid comparison。

## Why
前沿方法只有在方法忠实度与证据链完整时才可从 exploratory 升级。

## Scope
允许新增：
- `src/task_factory/Components/generative/manifests/frontier_promotion_gate.py`
- `test/generative/test_frontier_promotion_gate.py`
允许修改 benchmark-effect/paperpack。

## Out of scope
不手工升级现有结果；不修改模型 loss。

## Required behavior
检查 method/loss cards、runtime status、method-specific objective、tests、dummy E2E、sample/eval/stage manifests、condition/statistical evidence、reviewer status。

## Deliverables
- promotion module
- structured result JSON
- effect/paperpack integration
- tests

## Acceptance criteria
- toy/project-only always rejected
- placeholder rejected
- missing evidence gives explicit reasons
- manual status cannot override gate
- complete method-specific runtime, tests, manifests, metrics, source paths,
  and reviewer PASS evidence can pass the gate as eligible for
  `benchmark-valid`

## Validation commands
```bash
python -m pytest test/generative/test_frontier_promotion_gate.py
python -m pytest test/generative/test_frontier_promotion_gate_positive.py
python -m pytest test/generative/test_benchmark_effect.py
python -m scripts.validate_docs
```

## Failure handling
输入文件缺失时输出 `benchmark-valid=false` + reasons；schema corruption 可 fail fast。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
