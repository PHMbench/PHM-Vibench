/goal

## Goal ID

GOAL-GEN-V4-BLOCKER-001-TRANSITION-FLOW-PLACEHOLDER

## Time Budget

4h maximum.

## Objective

Replace the current `transition_flow_matching` placeholder one-step wrapper
with an exploratory method-specific Transition Flow Matching pilot before
executing `GEN26-004`.

## Scope

Allowed:

- `src/task_factory/Components/generative/losses/transition_flow_matching.py`
- `src/task_factory/task/generative/transition_flow_matching.py`
- `src/task_factory/task_registry.csv`
- `test/generative/test_transition_flow.py`
- V4 process/review files under `.specify/goals/v4-updatenewmodel/`

Out of scope:

- Do not modify OT-NFM, CFM, Rectified Flow, DDPM, or MeanFlow behavior.
- Do not promote Transition Flow to `benchmark-valid`.
- Do not implement cumulative flow maps in this blocker unless needed as a
  minimal tested follow-on for `GEN26-004`.

## Required Behavior

- Remove the current dependency on `ExperimentalOneStepFlowTask` for
  `transition_flow_matching`.
- Add a method-specific exploratory transition objective rather than reusing
  Rectified Flow loss under a different name.
- Preserve `[N,C,L]` input/output checks.
- Keep `task.generative.experimental=true`, `num_steps=1`, and
  `validity_status=exploratory`.
- Record sampler metadata with method fidelity, NFE=1, and promotion-required
  status.

## Acceptance Criteria

- `rg -n "ExperimentalOneStepFlowTask|placeholder|RectifiedFlowTask" src/task_factory/task/generative/transition_flow_matching.py src/task_factory/Components/generative/losses/transition_flow_matching.py` finds no wrapper/placeholder usage.
- Transition loss has finite forward/backward tests.
- Transition sample output shape is `[N,C,L]`.
- Dummy preflight passes for
  `configs/demo/10_generative/dummy_generative_transition_flow_matching.yaml`.
- Reviewer decision for `GEN26-004` is not blocked by wrapper masquerading.

## Validation Commands

```bash
python -m pytest test/generative/test_transition_flow.py -q
python main.py --config configs/demo/10_generative/dummy_generative_transition_flow_matching.yaml --preflight-only
python -m scripts.validate_frontier_2026_pack
```

## Failure Handling

- If the paper-specific transition objective is underspecified for this repo
  slice, keep the implementation exploratory and create a narrower follow-up
  goal rather than promoting it.
- If validation fails from unrelated V2/M2 docs gates, record the exact
  failure in the V4 status file and continue only when the current method's
  runtime evidence is unaffected.
