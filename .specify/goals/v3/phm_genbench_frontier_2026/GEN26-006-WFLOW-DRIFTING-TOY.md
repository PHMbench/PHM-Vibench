/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-006-WFLOW-DRIFTING-TOY

## Objective
为 W-Flow 与 Drifting Models 建立 toy-only 2D/dummy research validation，不接入 paper benchmark matrix。

## Why
两者需要 distribution-level gradient/drifting field；在方法证据不足前只做隔离 toy 验证。

## Scope
允许新增：
- `projects/phm_generative/frontier_2026/toy/w_flow_2d.py`
- `projects/phm_generative/frontier_2026/toy/drifting_2d.py`
- `test/generative/test_wflow_drifting_toy.py`
- toy docs/figures source

## Out of scope
不加入 core task registry；不运行六数据集；不生成 benchmark-valid manifest。

## Required behavior
1. 只使用 2D Gaussian mixture 或 repo dummy signal。
2. W-Flow 明确 Sinkhorn/OT approximation。
3. Drifting 明确 positive/negative particles 与 stop-gradient target。
4. 输出 toy loss curve 和 coverage metrics。
5. runtime_status=toy_only。

## Deliverables
- two toy scripts
- deterministic tests
- toy README/evidence

## Acceptance criteria
- CPU 可在短时间内运行
- 固定 seed 可复现
- 不出现在 frontier paper matrix
- reviewer 能确认 toy-only

## Validation commands
```bash
python -m pytest test/generative/test_wflow_drifting_toy.py
python -m scripts.validate_docs
```

## Failure handling
数值不稳定时降低 toy step/bandwidth并记录，不得修改 core pipeline。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
