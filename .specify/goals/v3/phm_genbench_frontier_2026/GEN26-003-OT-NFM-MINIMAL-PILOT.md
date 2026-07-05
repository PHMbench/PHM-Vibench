/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-003-OT-NFM-MINIMAL-PILOT

## Objective
实现 method-specific OT-NFM exploratory pilot：minibatch consistent coupling + one-step flow map。

## Why
OT-NFM 是最适合先接入现有 raw-signal `[N,C,L]` pipeline 的 one-step map 方法。

## Scope
允许新增/修改：
- `src/task_factory/Components/generative/losses/ot_nfm.py`
- `src/task_factory/task/generative/ot_nfm.py`
- `configs/base/task/generative_ot_nfm.yaml`
- `configs/demo/10_generative/dummy_generative_ot_nfm.yaml`
- `test/generative/test_ot_nfm_loss.py`
- task registry

## Out of scope
不复用 RectifiedFlowLoss 后改名字；不引入大型 OT 依赖；不 benchmark-valid。

## Required behavior
1. cost matrix 基于 flattened/feature distance，并明确 scale。
2. first implementation 可使用 scipy linear_sum_assignment；无 scipy 时 clear error 或 tested greedy fallback。
3. pairing 在 stop-gradient 下构造。
4. loss 是 map prediction 对 paired real target 的 MSE。
5. sampler 单次 forward。
6. manifest 记录 pairing method、cost、NFE=1。

## Deliverables
- OT loss/task/config
- registry entry
- tests and dummy preflight

## Acceptance criteria
- loss finite + backward
- pairing 非空且 permutation 合法
- sample `[N,C,L]`
- method fidelity=experimental
- reviewer 不报告 RF wrapper masquerading

## Validation commands
```bash
python -m pytest test/generative/test_ot_nfm_loss.py
python main.py --config configs/demo/10_generative/dummy_generative_ot_nfm.yaml --preflight-only
python -m scripts.validate_docs
```

## Failure handling
pairing 失败、batch size <2 或 cost 非 finite 时 fail fast，并记录准确原因。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
