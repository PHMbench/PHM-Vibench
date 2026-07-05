/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-002-ONE-STEP-MAP-INTERFACE

## Objective
实现 one-step transport-map 的共享 task/sampler contract，供 OT-NFM、W-Flow、Drifting 等复用。

## Why
共享接口只统一生命周期与 shape，不统一不同论文的 loss，避免复制 pipeline 代码。

## Scope
允许新增：
- `src/task_factory/task/generative/base_one_step_map.py`
- `src/task_factory/Components/generative/samplers/one_step_map.py`
- `test/generative/test_one_step_map_interface.py`

## Out of scope
不实现具体 W-Flow/Drifting/OT loss；不改现有 CFM/RF/DDPM task。

## Required behavior
1. 定义 `map_forward(z, condition) -> x_hat`。
2. 输入输出 `[N,C,L]`。
3. condition batch size 必须匹配。
4. sampler_id=`one_step_map`。
5. sample manifest 能记录 one-step NFE=1。
6. 抽象不能吞掉 method-specific loss。

## Deliverables
- base task
- sampler
- shape/condition/finite tests

## Acceptance criteria
- dummy subclass 能 train_step 和 sample
- gradients finite
- bad shape fail fast
- manifest metadata 包含 NFE=1

## Validation commands
```bash
python -m pytest test/generative/test_one_step_map_interface.py
python main.py --config configs/demo/10_generative/dummy_generative_one_step_map.yaml --preflight-only
python -m scripts.generative_sweep --config configs/demo/10_generative/dummy_generative_one_step_map.yaml --dry-run --output-dir results/demo/frontier_2026_one_step_map
python - <<'PY'
from pathlib import Path
text = Path("results/demo/frontier_2026_one_step_map/sweep_manifest.json").read_text()
assert '"sampler_id": "one_step_map"' in text
assert '"nfe": 1' in text or '"NFE": 1' in text
PY
```

## Failure handling
抽象无法适配某方法时，应保留方法独立实现，不得扭曲目标函数。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
