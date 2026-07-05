/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-000-FRONTIER-METHOD-CARDS

## Objective
核对并固化 10 个 frontier method cards、loss cards 与 claim policy；不实现 runtime。

## Why
先冻结方法定义和 claim boundary，防止把 wrapper 或 placeholder 写成真实复现。

## Scope
允许修改：
- `projects/phm_generative/frontier_2026/**`
- 本 goal 自带 method/loss cards
- 只补充引用、shape contract、promotion requirements

## Out of scope
不修改 `src/`、`main.py`、runtime configs；不运行训练。

## Required behavior
1. 核对 10 个 method card 的原论文、family、integration level。
2. 每个 card 声明 `[N,C,L]` 或明确非 raw-signal target。
3. 每个方法默认 claim_status=exploratory。
4. CoGenCast/physical-field 明确 project-card only。
5. DiM-TS 明确真实 SSM/Mamba 要求。

## Deliverables
- 10 method cards
- 10 loss cards
- METHOD_MAP.md
- CLAIM_POLICY.md

## Acceptance criteria
- method card 数量恰好 10
- 所有 reference 可追溯
- 无 benchmark-valid 默认状态
- validate_frontier_2026_pack 通过

## Validation commands
```bash
python -m scripts.validate_frontier_2026_pack
python -m scripts.validate_docs
```

## Failure handling
引用或方法定义不确定时停止并记录 issue，不得凭名称猜实现。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
