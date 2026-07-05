/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-008-DIMTS-SSM-BACKBONE

## Objective
审计并实现 claim-safe DiM-TS/SSM backbone pilot：真实 Mamba 可选；否则明确 placeholder。

## Why
当前任何 Conv/depthwise adapter 都不能被写成真实 Mamba baseline。

## Scope
允许修改：
- `src/model_factory/generative_model/mamba1d_backbone.py`
- model registry/docs
允许新增：
- `src/model_factory/generative_model/ssm1d_backbone.py`
- `test/generative/test_ssm_backbone_claim.py`

## Out of scope
不强制安装 CUDA Mamba；不把 optional dependency 变为全仓库硬依赖。

## Required behavior
1. 检测真实 Mamba dependency。
2. 有依赖时 smoke forward `[N,C,L]`。
3. 无依赖时 clear error，或 registry 标记 placeholder。
4. Conv placeholder 重命名/标记，不得显示 DiM-TS faithful。
5. paperpack 输出 backbone fidelity。

## Deliverables
- claim audit
- optional real SSM adapter or explicit placeholder
- tests/docs

## Acceptance criteria
- no false Mamba claim
- optional import failure clear
- registry fidelity accurate
- smoke config/preflight records whether the backbone is real SSM or explicit
  placeholder
- paperpack emits backbone fidelity metadata
- reviewer PASS

## Validation commands
```bash
python -m pytest test/generative/test_ssm_backbone_claim.py
python main.py --config configs/demo/10_generative/dummy_generative_dimts_ssm.yaml --preflight-only
python -m scripts.paperpack_generative --config configs/demo/10_generative/dummy_generative_dimts_ssm.yaml --dry-run --output-dir results/demo/frontier_2026_dimts_ssm_paperpack
rg -n "backbone_fidelity|placeholder|real_ssm|claim_status" results/demo/frontier_2026_dimts_ssm_paperpack
python -m scripts.validate_docs
```

## Failure handling
依赖缺失时不得 silent fallback 到 Conv 模型后仍保留 Mamba 名称。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
