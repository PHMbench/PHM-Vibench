/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-004-TRANSITION-CUMULATIVE-FLOW-PILOT

## Objective
实现 Transition Flow Matching 的独立 transition-map pilot，并为 Cumulative Flow Maps 保留兼容扩展点。

## Why
Transition/Cumulative 方法学习 finite-time/global map，不能沿用 local velocity loss 冒充。

## Scope
允许新增：
- `src/task_factory/Components/generative/losses/transition_flow.py`
- `src/task_factory/task/generative/transition_flow_matching.py`
- `configs/base/task/generative_transition_flow_matching.yaml`
- `test/generative/test_transition_flow.py`
允许修改相关 task registry/config。

## Out of scope
不宣称 Cumulative Flow 完整复现；不删除已有 exploratory wrapper，先替换为 method-specific task。

## Required behavior
1. 显式采样 r<t。
2. 输入 `(x_r,r,t,c)`，输出 endpoint 或 delta，配置中声明 prediction_target。
3. loss 与 local CFM velocity 区分。
4. one-step/few-step sampler metadata 明确。
5. Cumulative Flow 只作为 future extension flag，除非另有完整 loss。

## Deliverables
- transition loss/task/config
- tests
- method card runtime status update

## Acceptance criteria
- r<t invariant tested
- endpoint/delta target tested
- finite gradients
- dummy preflight passes
- status exploratory

## Validation commands
```bash
python -m pytest test/generative/test_transition_flow.py
python main.py --config configs/demo/10_generative/dummy_generative_transition_flow_matching.yaml --preflight-only
python -m scripts.validate_docs
```

## Failure handling
如果旧 wrapper 与新实现冲突，保留兼容 alias 但标记 deprecated；不得静默加载旧 RF loss。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
