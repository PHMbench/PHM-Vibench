/goal

你正在 PHMbench/PHM-Vibench 的 `Feature_factory-update` 分支工作。
维护主路径是：`python main.py --config <yaml> [--override key=value ...]`。
一次只完成当前 goal；新前沿方法默认 exploratory。

## Goal ID
GEN26-011-STAGE-AWARE-PILOT-RUNNER

## Objective
实现 stage-aware frontier dummy pilot runner，串联 train → sample → eval → paperpack，不使用 `<experiment_name>` placeholder。

## Why
最终 smoke 必须真正运行四阶段并从产物中解析 checkpoint/sample/metrics，而不是只生成命令字符串。

## Scope
允许新增：
- `scripts/generative_frontier_pilot.py`
- `test/generative/test_frontier_pilot_runner.py`
允许修改 pilot matrix template 与 stage ledger helper。

## Out of scope
不运行真实六数据集；不并行 GPU；不改变 main.py。

## Required behavior
1. 读取 matrix。
2. 每个 method 先 preflight。
3. 运行 train 后从 stage ledger/manifest 解析 best checkpoint。
4. sample 后解析 samples + manifest。
5. eval 后解析 metrics + eval evidence。
6. 运行 paperpack。
7. 写 frontier_pilot_status.csv/json。
8. 支持 `--dry-run` 与 `--execute`。
9. 任何 frontier method 仍标 exploratory。

## Deliverables
- runner
- fixtures/tests
- updated pilot matrix

## Acceptance criteria
- dry-run command count correct
- execute fixture has no placeholder paths
- stage failures recorded
- successful run has four stage artifacts

## Validation commands
```bash
python -m pytest test/generative/test_frontier_pilot_runner.py
python -m scripts.generative_frontier_pilot --matrix configs/paper/phm_generative/frontier_2026_pilot_matrix.yaml --dry-run
python -m scripts.generative_frontier_pilot --matrix configs/paper/phm_generative/frontier_2026_pilot_matrix.yaml --execute --fixture --output-dir results/demo/frontier_2026_pilot_fixture
test -f results/demo/frontier_2026_pilot_fixture/frontier_pilot_status.csv
test -f results/demo/frontier_2026_pilot_fixture/frontier_pilot_status.json
python -m scripts.validate_docs
```

## Failure handling
任一 stage 失败时写 status/reason，不得伪造下一阶段路径。

## Mandatory review
使用 `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md` 审查。任何 BLOCKING 必须变成新小 goal。
