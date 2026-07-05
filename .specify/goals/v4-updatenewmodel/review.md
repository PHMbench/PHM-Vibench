# PHM-GenBench 评价验收 Reviewer `/goal` 指令集合

这套目标不是继续实现模型，而是建立一套**只读、证据驱动、不可被平均分掩盖硬伤的验收流程**。Reviewer 默认不得修改 runtime、config 或结果，只能读取仓库和实验产物，并把报告写入：

```text
specs/002-phm-genbench-frontier/reviews/acceptance/<review-run-id>/
```

对应 goal 文件建议放在：

```text
.specify/goals/v2/
  GOAL-REV-000-review-constitution.md
  GOAL-REV-001-evidence-inventory.md
  ...
```

`Feature_factory-update` 已经具备 `train/sample/eval` pipeline、condition sampling、normalization evidence、多个 metric family、paperpack、benchmark-effect aggregation 和 submission gate，因此现在的验收重点应从“是否有代码”转为“代码与实验是否足以支持论文 claim”。

分支契约要求 benchmark-valid 结果必须具备 non-test source split、config/protocol hash、normalization artifact/hash、condition counts、leakage checks、metric status/reason 和 paperpack traceability，缺任一项都必须降级。 此外，归一化、FFT eval-only、NaN/Inf guard、split guard 和 Mamba stateless 都应成为验收硬条件，而不是建议项。

---

## 一、统一验收等级

所有 reviewer 必须使用相同等级，不允许各自定义“通过”。

| 等级                           | 含义                                                 | 允许的论文 claim               |
| ---------------------------- | -------------------------------------------------- | ------------------------- |
| `A0 DOCS_ONLY`               | 只有设计、schema、config 或 demo                          | 只能说“提出设计/框架”              |
| `A1 INFRASTRUCTURE_ACCEPTED` | preflight、train/sample/eval/paperpack smoke 可运行    | 可说“构建了基础设施”               |
| `A2 EXPLORATORY_ACCEPTED`    | 有真实运行产物，但 evidence 不完整或统计强度不足                      | 可说“探索性实验”                 |
| `A3 BENCHMARK_VALID`         | 所有 validity gate 通过                                | 可报告 benchmark-valid 单模型结果 |
| `A4 PAPER_COMPARATIVE_READY` | 多数据集、多方法、多种子、真实 utility、统计与 canonical evidence 全通过 | 可支撑比较型高水平论文               |

硬规则：

```text
benchmark_valid_row_count == 0
→ 最高只能是 A2 EXPLORATORY_ACCEPTED

存在任何 BLOCKING issue
→ 不允许 A3/A4

只完成 2 seeds 的 paperpack aggregation
→ 可满足仓库聚合 smoke contract
→ 不能自动满足高水平论文统计标准

高水平主表：
至少 3 seeds，推荐 5 seeds
```

分支最低成功标准要求 paperpack 至少能聚合两个 seed，但这是基础设施验收，不等价于论文主结果统计充分。

---

# 二、全局 Reviewer Contract

每个 reviewer goal 都必须包含以下公共段落：

```md
## Global Reviewer Contract

Review mode is READ_ONLY.

Target branch:
`Feature_factory-update`

Canonical process-artifact location:
`specs/002-phm-genbench-frontier/reviews/acceptance/<review-run-id>/`

The reviewer may write only:
- report.md
- report.json
- evidence_index.csv
- recommended_goals.md

The reviewer must not modify:
- src/
- configs/
- scripts/
- schemas/
- results/
- manifests produced by experiments

Required behavior:
1. Read repository contracts before judging implementation.
2. Inspect actual files and artifacts; do not infer missing evidence.
3. Report every skipped command as `not_run` with a concrete reason.
4. Separate repository-contract readiness from paper-claim readiness.
5. Do not upgrade exploratory evidence to benchmark-valid.
6. Do not average away a blocking issue.
7. Every finding must include evidence path.
8. Every blocker must generate one PR-sized remediation `/goal`.

Required final block:

<REVIEW_DECISION>APPROVE | REQUEST_CHANGES | BLOCKING</REVIEW_DECISION>
<ACCEPTANCE_LEVEL>A0 | A1 | A2 | A3 | A4</ACCEPTANCE_LEVEL>
<BENCHMARK_VALID_ROW_COUNT>integer</BENCHMARK_VALID_ROW_COUNT>
<SUBMISSION_READY>true | false</SUBMISSION_READY>
<CANONICAL_EVIDENCE_ROOT>path | not_found | inconsistent</CANONICAL_EVIDENCE_ROOT>
```

统一 JSON 输出最少应包含：

```json
{
  "review_id": "<date>-<short-sha>",
  "branch": "Feature_factory-update",
  "commit_sha": "<sha>",
  "reviewer": "<reviewer-id>",
  "decision": "APPROVE|REQUEST_CHANGES|BLOCKING",
  "acceptance_level": "A0|A1|A2|A3|A4",
  "benchmark_valid_row_count": 0,
  "submission_ready": false,
  "blocking_issues": [],
  "warnings": [],
  "evidence_paths": [],
  "commands": [],
  "recommended_goals": []
}
```

---

# 三、Goal Registry

| Goal           | Reviewer                      | 核心验收对象                                              |
| -------------- | ----------------------------- | --------------------------------------------------- |
| `GOAL-REV-000` | Constitution Reviewer         | 统一验收等级、输出 schema、硬门禁                                |
| `GOAL-REV-001` | Evidence Inventory Reviewer   | 证据清点与 canonical evidence root                       |
| `GOAL-REV-002` | CLI/Config/Pipeline Reviewer  | preflight、train/sample/eval、config contract         |
| `GOAL-REV-003` | Model/Loss/Sampler Reviewer   | 数学正确性、shape、method status                           |
| `GOAL-REV-004` | Data/Domain/Validity Reviewer | split、domain、normalization、manifest、leakage         |
| `GOAL-REV-005` | Metrics/Statistics Reviewer   | 指标充分性、样本数、seed、CI、smoke 标记                          |
| `GOAL-REV-006` | Utility/Cross-domain Reviewer | downstream utility、source-target、dataset-aware grid |
| `GOAL-REV-007` | Paperpack Reviewer            | tables、figure sources、source-path traceability      |
| `GOAL-REV-008` | Claim/Method Reviewer         | 方法状态、允许 claim、禁止 claim                              |
| `GOAL-REV-009` | Acceptance Orchestrator       | 汇总 reviewer，给最终非补偿式判定                               |
| `GOAL-REV-010` | Remediation Synthesizer       | 将 blocker 转成 Codex `/goal`                          |
| `GOAL-REV-011` | Negative-gate Tester          | 用负样例验证 gate 确实拒绝坏证据                                 |
| `GOAL-REV-012` | Release Acceptance Reviewer   | 针对具体 commit 发布最终验收报告                                |

---

# 四、具体 `/goal` 指令

## GOAL-REV-000：Reviewer Constitution

````md
/goal

## Goal ID
GOAL-REV-000

## Objective
Establish a unified, machine-readable acceptance constitution for PHM-GenBench reviewers.

## Why
Independent reviewers currently risk using inconsistent meanings of “ready”, “valid”, and “submission-ready”. A common non-compensatory gate is required before running specialized reviews.

## Scope
Read:
- `specs/002-phm-genbench-frontier/spec.md`
- `specs/002-phm-genbench-frontier/contracts/generative-benchmark-contract.md`
- `specs/002-phm-genbench-frontier/data-model.md`
- `specs/002-phm-genbench-frontier/checklists/benchmark-readiness.md`

Write only:
- `specs/002-phm-genbench-frontier/reviews/acceptance/REVIEWER_CONSTITUTION.md`
- `specs/002-phm-genbench-frontier/reviews/acceptance/reviewer-output.schema.json`
- `specs/002-phm-genbench-frontier/reviews/acceptance/README.md`

## Out of scope
- Do not modify runtime.
- Do not modify configs.
- Do not modify existing evidence.
- Do not judge current experiment results.

## Required behavior
Define:
- A0 DOCS_ONLY
- A1 INFRASTRUCTURE_ACCEPTED
- A2 EXPLORATORY_ACCEPTED
- A3 BENCHMARK_VALID
- A4 PAPER_COMPARATIVE_READY

Define non-compensatory blocking gates:
- broken maintained CLI
- missing benchmark-valid evidence
- forbidden source split
- missing config/protocol hash
- missing normalization artifact/hash
- missing leakage evidence
- missing metric status/reason
- inconsistent canonical evidence path
- unsupported utility/cross-domain/method claim

Define reviewer JSON and XML output.

## Acceptance criteria
- All reviewer roles use the same statuses.
- A blocker cannot be cancelled by a high average score.
- `benchmark_valid_row_count == 0` caps acceptance at A2.
- JSON schema is valid.
- The constitution distinguishes repository smoke readiness from paper readiness.

## Validation commands
```bash
python -m json.tool \
  specs/002-phm-genbench-frontier/reviews/acceptance/reviewer-output.schema.json

python -m scripts.validate_docs
````

````

---

## GOAL-REV-001：Evidence Inventory 与 Canonical Root

```md
/goal

## Goal ID
GOAL-REV-001

## Objective
Create a read-only inventory of all generative benchmark evidence and identify one canonical evidence root.

## Why
Dry-run artifacts, from-runs artifacts, per-run paperpacks, root summaries, and submission sidecars may disagree. A paper cannot be audited unless every table row points to one consistent evidence chain.

## Scope
Inspect:
- all `synthetic_data_manifest.json`
- all `generative_eval_metrics.csv`
- all `benchmark_effect_summary.csv`
- all `benchmark_effect_manifest.json`
- all `submission_readiness.md`
- all `paperpack/`
- all `manifest_index.json`
- all `run_index.csv`

Write:
- `<review-run>/01_evidence_inventory/report.md`
- `<review-run>/01_evidence_inventory/report.json`
- `<review-run>/01_evidence_inventory/evidence_index.csv`

## Out of scope
- Do not copy or relocate artifacts.
- Do not edit manifests.
- Do not choose a root merely because it has the largest row count.

## Required behavior
Record:
- branch
- commit SHA
- path
- artifact type
- file hash
- dataset
- method
- seed
- validity status
- benchmark_valid flag
- observed/configured dataset counts
- metric source paths
- manifest source paths
- whether artifact is dry-run or observed evidence

Identify:
- canonical candidate
- duplicate roots
- inconsistent roots
- orphan metrics
- orphan manifests
- stale paperpacks

## Hard blockers
- root manifest says 0 observed while submission package claims six observed
- summary rows have no metric source path
- summary rows have no manifest path
- multiple roots can independently claim submission readiness
- dry-run artifact can be selected as observed evidence

## Acceptance criteria
- Exactly one canonical evidence root is identified, or status is `inconsistent`.
- Every evidence row has a source path.
- Benchmark-valid row count is computed from actual rows.
- No missing artifact is inferred.

## Validation commands
```bash
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD

find . -name synthetic_data_manifest.json -print
find . -name generative_eval_metrics.csv -print
find . -name benchmark_effect_summary.csv -print
find . -name benchmark_effect_manifest.json -print
find . -name submission_readiness.md -print
find . -name manifest_index.json -print
````

````

---

## GOAL-REV-002：CLI / Config / Pipeline 验收

```md
/goal

## Goal ID
GOAL-REV-002

## Objective
Review whether the maintained CLI, five-block config contract, preflight, and train/sample/eval pipeline form a reproducible executable loop.

## Why
Paper evidence is invalid if train, sample, and eval rely on different hidden entry points or if preflight does not fail before execution.

## Scope
Inspect:
- `main.py`
- `src/Pipeline_06_generative.py`
- `src/config_schema/`
- `src/configs/`
- `configs/base/model/generative_*.yaml`
- `configs/base/task/generative_*.yaml`
- `configs/demo/10_generative/`
- `configs/paper/phm_generative/`

Write:
- `<review-run>/02_cli_config_pipeline/report.md`
- `<review-run>/02_cli_config_pipeline/report.json`

## Required checks
1. Maintained command:
   `python main.py --config <yaml> [--override key=value ...]`
2. `--preflight-only` exits before trainer execution.
3. Invalid YAML fails.
4. Invalid pipeline fails.
5. Required five sections exist.
6. `Pipeline_06_generative` supports train/sample/eval.
7. Train only consumes allowed source split.
8. Sample requires a checkpoint unless explicitly marked untrained smoke.
9. Eval records reference split and sample counts.
10. Smoke and paper configs are clearly distinguished.

## Blocking rules
- silent fallback on config failure
- train/sample/eval bypass main.py
- sample without checkpoint is not marked smoke
- test or target_test used as generation source
- eval one-batch smoke is presented as full evaluation

## Validation commands
```bash
python main.py \
  --config configs/demo/00_smoke/dummy_dg.yaml \
  --preflight-only

python main.py \
  --config configs/demo/10_generative/dummy_generative_cfm.yaml \
  --preflight-only

python -m scripts.generative_benchmark_effect \
  --dry-run \
  --matrix configs/paper/phm_generative/six_dataset_benchmark_matrix.yaml \
  --allow-missing-data
````

## Acceptance criteria

* Each command is classified as passed, failed, or not_run with reason.
* Pipeline contract is separately scored for train, sample, and eval.
* One-batch eval is explicitly classified as smoke.
* No paper-readiness claim is inferred from preflight success.

````

当前 eval 实现使用 `next(iter(...))` 读取一个 reference batch，并截断到 real/fake 的最小样本数，因此 reviewer 必须显式判断它是 smoke 还是完整评测，不能把存在 metric CSV 等同于论文统计充分。

---

## GOAL-REV-003：Model / Loss / Sampler 数学验收

```md
/goal

## Goal ID
GOAL-REV-003

## Objective
Review mathematical correctness, shape contracts, sampler compatibility, and method maturity for all generative families.

## Scope
Inspect:
- `src/model_factory/generative_model/`
- `src/model_factory/model_registry.csv`
- `src/task_factory/Components/generative/losses/`
- `src/task_factory/Components/generative/samplers/`
- `src/task_factory/task/generative/`
- corresponding base/demo configs

Write:
- `<review-run>/03_model_loss_sampler/report.md`
- `<review-run>/03_model_loss_sampler/report.json`
- `<review-run>/03_model_loss_sampler/method_status.csv`

## Required mathematical checks

CFM:
```text
x_t = (1-t)z + t*x1
target_velocity = x1 - z
loss = MSE(v_theta, target_velocity)
````

DDPM:

```text
target = epsilon
prediction = epsilon_theta
```

Score SDE:

```text
target = conditional score / DSM-compatible target
prediction = score_theta
```

Rectified Flow:

```text
path, velocity target, and sampler must be mutually consistent
```

## Required engineering checks

* input `[N,C,L]`
* output `[N,C,L]`
* condition keys are `fault_label`, `domain_id`
* no direct load/rpm condition
* loss finite guards
* sampler finite guards
* NFE recorded
* Mamba/SSM stateless across ODE/SDE steps
* optional Mamba dependency does not break CPU smoke

## Method classification

For each method assign exactly one:

* `stable_baseline`
* `exploratory_runtime`
* `experimental_wrapper`
* `docs_only`

Methods:

* CFM
* Rectified Flow
* DDPM
* Score SDE
* Mamba/SSM
* MeanFlow
* Drifting
* Transition Flow Matching
* OT-NFM

## Blocking rules

* incorrect CFM/DDPM/Score target
* incompatible sampler/loss
* Mamba cache reused across generation steps
* placeholder called a validated baseline
* experimental wrapper included in a main comparison table

## Validation commands

```bash
python -m pytest -q -k \
  "generative and (flow_matching or rectified_flow or ddpm or score_sde or sampler or mamba)"
```

If no matching tests are collected, report this as a test-coverage gap.

## Acceptance criteria

* Every method has maturity status.
* Every stable method has model, config, loss, sampler, smoke evidence, and manifest compatibility.
* Experimental methods cannot unlock comparative claims.

````

当前 CFM loss 已正确实现 `x1-z` 速度目标并带有限值检查。 当前 Mamba 文件明确是 stateless SSM-style placeholder，因此不能直接作为“真实 Mamba baseline”写入主比较表。

---

## GOAL-REV-004：Data / Domain / Normalization / Leakage 验收

```md
/goal

## Goal ID
GOAL-REV-004

## Objective
Review data provenance, split safety, domain mapping, normalization evidence, condition coverage, and leakage protection.

## Scope
Inspect:
- `src/data_factory/`
- `src/data_factory/ID/domain_map.py`
- `src/data_factory/data_utils.py`
- `configs/domain_maps/`
- synthetic manifests
- normalization artifacts
- leakage metric outputs

Write:
- `<review-run>/04_data_validity/report.md`
- `<review-run>/04_data_validity/report.json`
- `<review-run>/04_data_validity/condition_coverage.csv`

## Required checks
- generation source split is train/non-test
- normalization source split is train
- normalization method and per-channel parameters recorded
- normalization artifact SHA256 exists
- domain_map path and hash exist
- `domain_id` maps to load/rpm/system/sampling rate
- generated condition counts match requested counts
- condition combinations are dataset-aware
- no fixed `[0,1] x [0,1]` grid is used on incompatible datasets
- leakage results include status and reason
- no random-window temporal leakage is hidden

## Required evidence
```text
normalization_params.json
normalization_params.sha256
domain_map path/hash
source_split
condition_sampling_policy
condition_counts
leakage_checks
````

## Blocking rules

* normalization computed from val/test
* Min-Max silently used as default for vibration data
* domain map missing or unhashed
* load/rpm directly passed to model contrary to contract
* generated condition pairs absent from source metadata
* benchmark-valid without leakage evidence

## Acceptance criteria

* Each dataset has an observed condition coverage table.
* Requested and generated condition counts match.
* Missing combinations have explicit reasons.
* Benchmark-valid status is downgraded on missing evidence.

````

---

## GOAL-REV-005：Metrics 与统计验收

```md
/goal

## Goal ID
GOAL-REV-005

## Objective
Determine whether quantitative evidence is sufficient for paper-level generative benchmark claims.

## Scope
Inspect:
- all generative metric implementations
- all `generative_eval_metrics.csv`
- all paperpack mean/std tables
- benchmark-effect summaries
- sample counts and seed counts

Write:
- `<review-run>/05_metrics_statistics/report.md`
- `<review-run>/05_metrics_statistics/report.json`
- `<review-run>/05_metrics_statistics/metric_gap_matrix.csv`

## Metric families
- temporal fidelity
- spectral fidelity
- distribution fidelity
- diversity / coverage
- leakage / memorization
- utility
- efficiency
- robustness / seeds
- per-fault metrics
- per-domain metrics

## Statistical checks
For every dataset-method pair record:
- num_real
- num_fake
- number of seeds
- mean
- std
- CI availability
- missing count
- missing reasons
- whether row is smoke/probe/full
- whether sample budget is comparable across methods

## Hard rules
Main comparative claims require:
- at least 3 seeds; 5 preferred
- more than smoke-scale real/fake sample counts
- identical protocol hash across compared methods
- comparable sampling budgets
- no missing primary metric
- uncertainty reporting

Mark BLOCKING if:
- main evidence uses 2 real + 2 fake
- main evidence uses fewer than 3 seeds
- rank/delta is produced from smoke/probe rows
- methods use unequal condition/sample budgets without disclosure
- missing metrics are silently omitted

## Metric-specific checks
Temporal:
- moments
- RMS / crest factor
- autocorrelation
- cross-channel correlation
- impulse/peak statistics

Spectral:
- sampling-rate-aware frequencies
- PSD
- band energy
- spectral angle
- envelope spectrum
- fault-frequency preservation

Distribution:
- MMD
- sliced Wasserstein
- energy distance
- feature-space or discriminative score

Diversity:
- PRDC
- intra-class variance
- condition consistency

Leakage:
- train NN
- test NN
- train/test distance ratio
- threshold sensitivity

Efficiency:
- parameter count
- training time
- sampling time
- NFE
- memory
- samples/s

## Acceptance criteria
- Every metric has value/status/reason.
- Each metric is classified smoke-grade or paper-grade.
- Statistics reviewer separately reports repository minimum and paper minimum.
- Main table eligibility is explicit for every row.
````

当前 metric suite 已覆盖 temporal、spectral、distribution、diversity、leakage 和 TSTR/TRTS，但现有 spectral API 没有 sampling rate 参数，utility 也主要是 nearest-centroid probe，因此它们应分别被标记为“基础指标实现”和“paper-grade gap”。

---

## GOAL-REV-006：Utility 与 Cross-domain 验收

````md
/goal

## Goal ID
GOAL-REV-006

## Objective
Review whether the repository supports defensible downstream utility and cross-domain PHM claims.

## Scope
Inspect:
- utility metrics
- benchmark matrices
- source/target protocol fields
- data split handling
- downstream task integration
- condition sampling policies

Write:
- `<review-run>/06_utility_cross_domain/report.md`
- `<review-run>/06_utility_cross_domain/report.json`
- `<review-run>/06_utility_cross_domain/claim_eligibility.csv`

## Required utility protocols
- real-only
- synthetic-only / TSTR
- real-on-synthetic / TRTS
- real + synthetic augmentation
- few-shot real + synthetic
- cross-domain transfer

## Required downstream evidence
For fault classification:
- accuracy
- macro-F1
- AUROC where valid

For anomaly detection:
- AUROC
- AUPRC
- FPR@TPR

For RUL:
- MAE
- RMSE
- task-specific score/calibration where available

## Cross-domain checks
- source and target domains are explicit
- runner behavior follows protocol, not merely config wording
- target test remains evaluation-only
- condition grid is generated from dataset metadata
- per-domain coverage is recorded
- source-only train and target-only test are auditable

## Blocking rules
- nearest-centroid probe used to claim downstream improvement
- eval references train only but claims target generalization
- no real-only baseline
- no real+synthetic comparison
- source/target domain exists only in YAML but not execution
- fixed condition grid applied across incompatible datasets

## Acceptance criteria
Output separate booleans:
```text
TSTR_CLAIM_ALLOWED
AUGMENTATION_GAIN_CLAIM_ALLOWED
FEW_SHOT_CLAIM_ALLOWED
CROSS_DOMAIN_CLAIM_ALLOWED
````

No claim may be allowed solely because a config field exists.

````

---

## GOAL-REV-007：Paperpack 与可追溯性验收

```md
/goal

## Goal ID
GOAL-REV-007

## Objective
Review whether paperpack, benchmark-effect aggregation, and submission-draft gating form one canonical, reproducible evidence chain.

## Scope
Inspect:
- `scripts/paperpack_generative.py`
- `scripts/generative_benchmark_effect.py`
- `scripts/generative_submission_draft.py`
- generated paperpacks
- benchmark-effect summaries/manifests
- readiness sidecars

Write:
- `<review-run>/07_paperpack/report.md`
- `<review-run>/07_paperpack/report.json`
- `<review-run>/07_paperpack/traceability_matrix.csv`

## Required traceability
For each paper table row:

```text
paper table row
→ benchmark_effect_summary row
→ metric_source_paths
→ generative_eval_metrics.csv
→ manifest_paths
→ synthetic_data_manifest.json
→ config/protocol/normalization hashes
→ source run
````

## Required paperpack assets

* reproducibility statement
* run index
* manifest completeness
* quality table
* utility table
* efficiency table
* leakage table
* ablation table
* missing metric appendix
* figure source files
* canonical manifest index

## Figure-source checks

Distinguish:

* raw plotting source
* aggregated metric source
* screenshot/manual figure

Signal gallery and temporal/spectral overlays require raw or sufficiently resolved plotting data, not only one scalar metric per run.

## Submission gate checks

`--require-submission-ready` must fail when:

* no benchmark-valid rows
* observed configured dataset count below requirement
* quality or utility evidence absent
* source paths absent
* input gaps exist

## Validation commands

```bash
python -m scripts.paperpack_generative \
  --run_dir <canonical-run-dir>

python -m scripts.generative_submission_draft \
  --summary <canonical-summary.csv> \
  --manifest <canonical-manifest.json> \
  --output <review-output>/paper.md \
  --require-submission-ready
```

## Acceptance criteria

* One canonical evidence root.
* Every main table row is traceable.
* Submission gate result agrees with actual row status.
* Figure sources are sufficient to regenerate claimed figures.

````

现有 paperpack 已能输出 mean/std、run index、manifest completeness、missing metrics 和多类 figure-source CSV；reviewer 需要进一步判断这些 figure sources 是否足以重绘论文图，而不是只确认目录存在。

---

## GOAL-REV-008：Method Status 与 Claim 验收

```md
/goal

## Goal ID
GOAL-REV-008

## Objective
Classify every method and every planned paper claim according to actual evidence maturity.

## Scope
Inspect:
- method configs
- model/loss/sampler implementations
- smoke outputs
- benchmark-effect rows
- paper draft
- README/model cards

Write:
- `<review-run>/08_method_claim/report.md`
- `<review-run>/08_method_claim/report.json`
- `<review-run>/08_method_claim/method_claim_matrix.csv`
- `<review-run>/08_method_claim/safe_claim_rewrite.md`

## Method table format
```text
Method
Runtime status
Evidence status
Allowed claim
Forbidden claim
Promotion requirements
Allowed paper tables
````

## Required classifications

* stable_baseline
* exploratory_runtime
* experimental_wrapper
* docs_only

## Claim levels

* infrastructure claim
* exploratory result claim
* benchmark-valid result claim
* comparative superiority claim
* cross-domain claim
* downstream utility claim

## Hard rules

* Mamba-style placeholder is not a validated Mamba baseline.
* MeanFlow/Drifting/TFM/OT-NFM wrappers are not validated comparisons.
* DDPM with smoke-scale samples or incomplete split verification is exploratory.
* No “best method” language when all rows are exploratory.
* No cross-domain language without source-target execution evidence.
* No utility-improvement language without real downstream protocol.

## Acceptance criteria

Produce:

* safe title
* safe abstract positioning
* allowed contributions
* forbidden claims
* method promotion roadmap

If benchmark-valid rows are zero, the safe positioning must use:
“evidence-gated infrastructure” or “exploratory study”.

````

---

## GOAL-REV-009：综合验收 Orchestrator

```md
/goal

## Goal ID
GOAL-REV-009

## Objective
Combine all specialized reviewer reports into one non-compensatory final acceptance decision.

## Dependencies
Requires completed:
- GOAL-REV-001
- GOAL-REV-002
- GOAL-REV-003
- GOAL-REV-004
- GOAL-REV-005
- GOAL-REV-006
- GOAL-REV-007
- GOAL-REV-008

## Scope
Read:
- all reviewer `report.json`

Write:
- `<review-run>/acceptance_summary.md`
- `<review-run>/acceptance_summary.json`
- `<review-run>/blocking_issues.csv`
- `<review-run>/paper_claim_matrix.csv`

## Required behavior
1. Validate every reviewer report against reviewer-output schema.
2. Reject incomplete reviewer reports.
3. Merge duplicate blockers by root cause.
4. Preserve all evidence paths.
5. Compute axis score without allowing score compensation for hard gates.
6. Determine maximum allowed acceptance level.
7. Determine maximum allowed paper claim level.

## Non-compensatory rules
A4 is impossible if:
- any blocker exists
- benchmark-valid row count is zero
- canonical evidence root is inconsistent
- utility evidence is probe-only
- fewer than 3 seeds support main claims
- required dataset coverage is absent

A3 is impossible if:
- any validity evidence item is missing
- any contributing row is exploratory

## Required output
```xml
<REVIEW_DECISION>APPROVE | REQUEST_CHANGES | BLOCKING</REVIEW_DECISION>
<ACCEPTANCE_LEVEL>A0 | A1 | A2 | A3 | A4</ACCEPTANCE_LEVEL>
<PAPER_CLAIM_LEVEL>INFRASTRUCTURE_ONLY | EXPLORATORY_STUDY | BENCHMARK_VALID_RESULTS | COMPARATIVE_BENCHMARK_PAPER</PAPER_CLAIM_LEVEL>
<BENCHMARK_VALID_ROW_COUNT>...</BENCHMARK_VALID_ROW_COUNT>
<SUBMISSION_READY>true | false</SUBMISSION_READY>
<CANONICAL_EVIDENCE_ROOT>...</CANONICAL_EVIDENCE_ROOT>
````

## Acceptance criteria

* Final level never exceeds the weakest hard gate.
* All blockers point to evidence.
* Safe claims and forbidden claims are explicitly listed.
* No runtime modification occurs.

````

---

## GOAL-REV-010：Reviewer → Codex Remediation Goals

```md
/goal

## Goal ID
GOAL-REV-010

## Objective
Convert every final acceptance blocker into small, ordered, Codex-ready remediation goals.

## Input
- `acceptance_summary.json`
- all specialized reviewer reports

## Scope
Write:
- `.specify/goals/v2/remediation/GOAL-REV-FIX-*.md`
- `<review-run>/remediation_goal_index.yaml`

Do not modify runtime in this goal.

## Required behavior
- One root-cause blocker = one goal.
- Merge duplicate findings.
- Do not create a broad “make benchmark paper-ready” goal.
- Each goal must identify exact files.
- Each goal must include negative and positive acceptance tests.
- Each goal must state which claim it unlocks.
- Order goals by evidence dependency.

## Required goal format
```md
/goal

## Goal ID
GOAL-REV-FIX-XXX

## Reviewer blocker
...

## Objective
...

## Why this matters for paper claims
...

## Current evidence
...

## Scope
...

## Out of scope
...

## Required behavior
...

## Acceptance criteria
...

## Validation commands
...

## Claim unlocked after success
...
````

## Priority ordering

1. canonical evidence root
2. full-split eval
3. dataset-aware condition sampling
4. source-target protocol
5. real utility protocol
6. spectral metadata
7. leakage train/test comparison
8. multi-seed statistics
9. figure-source completeness
10. method claim correction

## Acceptance criteria

* Every blocker maps to at least one goal.
* No goal contains unrelated fixes.
* No goal silently upgrades old evidence.
* Resolved goals require new review execution.

````

---

## GOAL-REV-011：负样例与 Gate 回归测试

```md
/goal

## Goal ID
GOAL-REV-011

## Objective
Create negative evidence fixtures and regression tests proving that acceptance gates reject invalid paper claims.

## Why
A reviewer policy is not reliable unless bad evidence is mechanically rejected.

## Scope
Allowed to add:
- `specs/002-phm-genbench-frontier/reviews/fixtures/`
- `tests/generative/reviewer_acceptance/`

Allowed to modify:
- reviewer acceptance tooling only

## Required negative fixtures
1. zero benchmark-valid rows
2. exploratory rows labeled benchmark-valid
3. missing config hash
4. missing protocol hash
5. missing normalization hash
6. source_split=test
7. missing leakage checks
8. missing metric status/reason
9. six datasets configured but zero observed
10. observed unexpected datasets
11. missing metric source paths
12. missing manifest paths
13. only 2 real + 2 fake samples
14. only 2 seeds for a claimed main result
15. nearest-centroid utility claimed as downstream improvement
16. experimental wrapper claimed as stable baseline
17. inconsistent evidence roots
18. dry-run manifest selected as observed evidence

## Required positive fixture
A minimal internally consistent A3 benchmark-valid fixture.

## Acceptance criteria
- Every negative fixture fails the correct gate.
- Positive fixture passes A3 but not automatically A4.
- Error messages identify the missing evidence.
- No fixture uses real experiment artifacts.

## Validation commands
```bash
python -m pytest -q tests/generative/reviewer_acceptance/
````

````

---

## GOAL-REV-012：针对 Commit 的最终 Release 验收

```md
/goal

## Goal ID
GOAL-REV-012

## Objective
Run the complete reviewer suite against one immutable commit and publish a final acceptance report.

## Preconditions
- Target branch is clean.
- Target commit SHA is recorded.
- GOAL-REV-000 through GOAL-REV-011 are complete.
- Canonical evidence root is specified or explicitly unresolved.

## Scope
Read-only review of the target commit and evidence root.

Write:
- `<review-run>/FINAL_ACCEPTANCE.md`
- `<review-run>/FINAL_ACCEPTANCE.json`
- `<review-run>/FINAL_BLOCKERS.csv`
- `<review-run>/FINAL_ALLOWED_CLAIMS.md`
- `<review-run>/FINAL_REMEDIATION_INDEX.yaml`

## Required behavior
Record:
- branch
- commit SHA
- dirty working-tree status
- canonical evidence root
- reviewer versions
- commands run
- acceptance level
- claim level
- benchmark-valid row count
- observed configured dataset count
- method count
- seed coverage
- unresolved blockers

## Final decision rules
`APPROVE A4` requires:
- zero blockers
- canonical evidence root
- benchmark-valid quality and utility rows
- required observed configured datasets
- at least 3 seeds for main results
- full-split evaluation
- real downstream utility protocol
- valid leakage evidence
- paperpack traceability
- submission gate pass

`APPROVE A3` permits benchmark-valid individual results but not necessarily comparative top-tier claims.

`APPROVE A2` permits exploratory infrastructure/study claims only.

## Validation commands
```bash
git status --short
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD

python -m scripts.validate_docs

python main.py \
  --config configs/demo/10_generative/dummy_generative_cfm.yaml \
  --preflight-only

python -m pytest -q tests/generative/reviewer_acceptance/
````

## Acceptance criteria

* Report is tied to one commit.
* Report states safe and forbidden claims.
* Report contains no unsupported “paper-ready” statement.
* Any code/evidence change invalidates this acceptance and requires rerun.

````

---

# 五、统一 Reviewer 报告结构

每个 reviewer 的 `report.md` 必须使用相同结构：

```md
# Reviewer Report

## Identity
- Reviewer:
- Branch:
- Commit:
- Review run:
- Timestamp:

## Decision
- Review decision:
- Maximum acceptance level:
- Maximum paper claim level:

## Evidence inspected
| Artifact | Path | Status | Hash/identifier |

## Commands
| Command | Result | Reason if not run |

## Blocking issues
| ID | Issue | Evidence | Why blocking | Required fix |

## Non-blocking issues
| ID | Issue | Evidence | Recommendation |

## Acceptance matrix
| Requirement | Status | Evidence | Missing condition |

## Allowed claims
...

## Forbidden claims
...

## Recommended goals
...

<REVIEW_DECISION>...</REVIEW_DECISION>
<ACCEPTANCE_LEVEL>...</ACCEPTANCE_LEVEL>
<BENCHMARK_VALID_ROW_COUNT>...</BENCHMARK_VALID_ROW_COUNT>
<SUBMISSION_READY>...</SUBMISSION_READY>
<CANONICAL_EVIDENCE_ROOT>...</CANONICAL_EVIDENCE_ROOT>
````

---

# 六、最终验收矩阵

| Gate              | 必须满足                                | 主要 Reviewer |
| ----------------- | ----------------------------------- | ----------- |
| CLI Gate          | main config 路径与 preflight 正确        | REV-002     |
| Runtime Gate      | train/sample/eval smoke 闭环          | REV-002     |
| Mathematical Gate | loss/target/sampler 正确              | REV-003     |
| Data Gate         | train-only、domain map、normalization | REV-004     |
| Validity Gate     | hashes、counts、leakage、status/reason | REV-001、004 |
| Metric Gate       | 指标充分且数值可信                           | REV-005     |
| Statistical Gate  | 样本数、seed、CI、相同协议                    | REV-005     |
| Utility Gate      | 真实 downstream protocol              | REV-006     |
| Cross-domain Gate | source-target runner 真实执行           | REV-006     |
| Traceability Gate | canonical evidence path             | REV-001、007 |
| Paperpack Gate    | tables、figures、appendix 可复现         | REV-007     |
| Claim Gate        | claim 与 method status 匹配            | REV-008     |
| Submission Gate   | 综合无 blocker                         | REV-009、012 |

---

# 七、建议执行顺序

```text
GOAL-REV-000
→ GOAL-REV-001

→ 并行：
  GOAL-REV-002
  GOAL-REV-003
  GOAL-REV-004
  GOAL-REV-005
  GOAL-REV-006
  GOAL-REV-007
  GOAL-REV-008

→ GOAL-REV-009
→ GOAL-REV-010
→ 修复 goals
→ GOAL-REV-011
→ GOAL-REV-012
```

这套流程的关键不是得到一个漂亮的平均分，而是确保：

```text
任何一个论文核心 claim
都能定位到：
config
→ run
→ manifest
→ metrics
→ paperpack
→ summary
→ submission gate
```

当前若仍为 `benchmark_valid_row_count = 0`，最终 reviewer 应明确判为：

```xml
<REVIEW_DECISION>REQUEST_CHANGES 或 BLOCKING</REVIEW_DECISION>
<ACCEPTANCE_LEVEL>A2</ACCEPTANCE_LEVEL>
<PAPER_CLAIM_LEVEL>EXPLORATORY_STUDY</PAPER_CLAIM_LEVEL>
<SUBMISSION_READY>false</SUBMISSION_READY>
```

而不是用“六数据集 × 三方法 × 两种子计划已存在”替代真实 benchmark-valid evidence。
