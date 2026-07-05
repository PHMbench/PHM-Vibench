/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-007-EQUIVARIANT-LATENT-FLOW

## Objective
实现振动信号 translation/amplitude equivariance 的 latent-flow exploratory pilot。

## Why
该方向直接针对 time-series latent geometry，比把视觉 backbone 生搬到 PHM 更有结构先验。

## Scope
允许新增：
- `src/model_factory/generative_model/latent_ae1d.py`
- `src/task_factory/Components/generative/losses/equivariance.py`
- `src/task_factory/task/generative/latent_flow_matching.py`
- configs/tests

## Out of scope
不进入核心 paper matrix；不宣称优于 diffusion；不一次实现复杂多尺度 AE。

## Required behavior
1. AE 输入输出 `[N,C,L]`。
2. transformations 至少 time shift 与 amplitude scaling。
3. equivariance loss 定义清楚。
4. latent flow 使用现有 CFM contract，但在 latent space。
5. 输出 recon/equivariance/flow diagnostics。

## Deliverables
- AE/model/task/loss/config/tests
- reconstruction metric metadata

## Acceptance criteria
- recon shape match
- shift/scale tests
- finite gradients
- dummy preflight and one training_step smoke
- status exploratory

## Validation commands
```bash
python -m pytest test/generative/test_equivariant_latent_flow.py
python main.py --config configs/demo/10_generative/dummy_generative_equivariant_latent_flow.yaml --preflight-only
python main.py --config configs/demo/10_generative/dummy_generative_equivariant_latent_flow.yaml --override trainer.num_epochs=1 --override data.num_workers=0
python -m scripts.validate_docs
```

## Failure handling
若 latent shape 不可审计或 inverse reconstruction 失败，停止 promotion，不得仅报告 flow loss。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
