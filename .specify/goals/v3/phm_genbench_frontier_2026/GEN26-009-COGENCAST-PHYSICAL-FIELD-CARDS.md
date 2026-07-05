/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-009-COGENCAST-PHYSICAL-FIELD-CARDS

## Objective
为 CoGenCast 与 path-dependent physical-field one-step FM 创建隔离 project cards 与 protocol drafts。

## Why
这两条路线的 target 不同于当前 raw-vibration generation，应先项目化分流。

## Scope
允许新增：
- `projects/phm_generative/cogencast_phm/**`
- `projects/phm_generative/physical_field_fm/**`

## Out of scope
不新增 runtime code；不加入 task/model registry；不进入 pilot matrix。

## Required behavior
每个 project card 写明 generation target、conditions、dataset requirements、loss、metrics、first pilot、go/no-go。

## Deliverables
- 2 project cards
- 2 protocol drafts

## Acceptance criteria
- 明确 why-not-core
- 有 first pilot 和 go/no-go
- docs validation passes

## Validation commands
```bash
python -m scripts.validate_docs
```

## Failure handling
若没有适合数据集，只记录 blocked data requirement，不得虚构数据。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
