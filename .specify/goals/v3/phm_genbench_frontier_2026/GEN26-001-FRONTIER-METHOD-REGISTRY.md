/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-001-FRONTIER-METHOD-REGISTRY

## Objective
实现可加载、可验证的 frontier method registry，并向 paperpack 暴露 method fidelity。

## Why
结构化 registry 是后续 runtime、claim guard 和 promotion gate 的单一来源。

## Scope
允许新增：
- `src/task_factory/Components/generative/registry/frontier_method_registry.py`
- `test/generative/test_frontier_method_registry.py`
允许修改：
- `configs/registry/generative_frontier_methods.yaml`
- `scripts/paperpack_generative.py`

## Out of scope
不实现任何新 loss/task；不修改现有 CFM/RF/DDPM 数学。

## Required behavior
1. 加载 YAML registry。
2. 校验 required fields 与 allowed status。
3. unknown method fail fast。
4. placeholder/project-card-only 禁止 benchmark-valid。
5. paperpack appendix 能输出 registry snapshot。

## Deliverables
- registry loader
- registry tests
- paperpack registry appendix

## Acceptance criteria
- 10 个方法全部加载
- invalid status 测试失败
- unknown method 测试失败
- registry snapshot 可导出
- paperpack 或等价 appendix export 命令能生成 registry snapshot 文件，且
  snapshot 中每个方法都有 fidelity/runtime/claim 字段

## Validation commands
```bash
python -m pytest test/generative/test_frontier_method_registry.py
python -m scripts.paperpack_generative --frontier-registry configs/registry/generative_frontier_methods.yaml --registry-only --output-dir results/demo/frontier_2026_registry_snapshot
test -f results/demo/frontier_2026_registry_snapshot/frontier_method_registry_snapshot.json
python -m scripts.validate_frontier_2026_pack
python -m scripts.validate_docs
```

## Failure handling
YAML/schema 错误必须结构化报错，不得 fallback 到空 registry。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
