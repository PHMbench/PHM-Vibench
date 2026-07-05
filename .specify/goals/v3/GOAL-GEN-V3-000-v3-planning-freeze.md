/goal

## Goal ID

GOAL-GEN-V3-000-V3-PLANNING-FREEZE

## Time Budget

10h maximum.

## Objective

Freeze the v3 PHM-GenBench planning entrypoint so later v3 work starts from a
bounded, evidence-gated, reviewable goal queue instead of ad hoc runtime or
paper edits.

## Why

The M2 queue left useful scaffolding and partial execution evidence, but the
paper package is not submission-ready because real six-dataset
benchmark-valid evidence is incomplete. v3 must start by preserving that truth,
separating planning from execution, and giving later agents a bounded goal
queue that cannot accidentally promote exploratory or blocked outputs.

This goal exists to make the next 10h of work reviewable before any additional
GPU execution, aggregation, figure generation, or paper-claim work begins.

## Current Facts To Verify

Run or inspect:

```bash
find .specify/goals/v3 -maxdepth 1 -type f -print | sort
sed -n '1,220p' specs/002-phm-genbench-frontier/m2/execution-status.md
sed -n '1,180p' specs/002-phm-genbench-frontier/paper/submission_readiness.md
python -m scripts.validate_docs
```

Verify:

- `.specify/goals/v3/` is the v3 goal-contract directory.
- `GOAL-GEN-M2-003-REAL-RUNS-EVIDENCE` remains the evidence blocker until real
  train, sample, eval, paperpack, and aggregation evidence exists.
- `specs/002-phm-genbench-frontier/paper/submission_readiness.md` remains
  `NOT_SUBMISSION_READY` unless benchmark-valid evidence is complete.
- Current `scripts.validate_docs` failures, if present, are evidence/link
  blockers to be handled by later goals, not a reason to weaken v3 validity
  gates.
- The working tree may already contain unrelated modified files; this goal does
  not clean, revert, or normalize them.

## Scope

Allowed:

- Add or update this v3 planning-freeze goal contract under
  `.specify/goals/v3/`.
- Reference current M2 status from `specs/002-phm-genbench-frontier/`.
- Record v3 planning assumptions, blocked evidence, validation gates, and next
  goal boundaries.
- Keep this goal docs/process-only.

Out of scope:

- Do not train models.
- Do not run long GPU jobs.
- Do not modify runtime code, configs, registry rows, tests, or generated atlas
  content.
- Do not mark the paper draft `SUBMISSION_READY`.
- Do not reorganize, revert, or normalize existing dirty worktree changes.

## Required Behavior

- Treat `.specify/goals/v3/` as the v3 goal-contract queue.
- Keep every v3 goal small enough for one reviewable PR and one bounded work
  session.
- Record the 10h budget explicitly in this planning-freeze goal.
- Preserve the public entrypoint `python main.py --config <yaml>`.
- Preserve the five config blocks: `environment`, `data`, `model`, `task`, and
  `trainer`.
- Preserve existing factory boundaries for data, model, task, components, and
  trainer wiring.
- Keep PHM generative benchmark validity evidence-gated. Do not promote
  exploratory or incomplete outputs to `benchmark-valid`.
- Carry forward the current M2 blocker: real six-dataset benchmark-valid
  evidence is still missing until GPU execution, aggregation, paperpack, and
  readiness checks complete successfully.
- If v3 adds execution goals later, those goals must require GPU preflight,
  source-path traceability, run-status ledger handling, and explicit missing
  metric reasons.
- If v3 adds paper-readiness goals later, those goals must require
  benchmark-effect summary and manifest inputs, non-empty benchmark-valid
  quality and utility rows, and source paths that exist locally.
- Keep development-process artifacts under the active Speckit feature unless a
  later goal explicitly creates a new feature directory.
- Keep module-specific public guidance in owning READMEs, not in a central
  `docs/phm_generative/` or `docs/generative/` tree.

## v3 Queue Defaults

Future v3 goals should use this naming pattern:

```text
.specify/goals/v3/GOAL-GEN-V3-<nnn>-<short-slug>.md
```

Each goal must include:

- Goal ID.
- Time budget.
- Objective.
- Scope and out-of-scope items.
- Required behavior.
- Acceptance criteria.
- Validation commands.
- Expected blocked-state handling when external GPU/data resources are absent.

Recommended initial v3 follow-up queue:

- `GOAL-GEN-V3-001-m2-evidence-recovery`: bounded recovery plan for remaining
  M2-003 real train/sample/eval/paperpack evidence.
- `GOAL-GEN-V3-002-readiness-regeneration`: regenerate aggregation, figures,
  tables, and guarded paper draft only after benchmark-valid evidence exists.
- `GOAL-GEN-V3-003-final-review-handoff`: final Codex verification and advisory
  review handoff after evidence and readiness checks pass.

## Deliverables

- A complete v3 planning-freeze goal contract at:
  `.specify/goals/v3/GOAL-GEN-V3-000-v3-planning-freeze.md`.
- A documented 10h budget and docs/process-only scope.
- A default v3 goal naming pattern and required section checklist.
- A concise follow-up queue that separates evidence recovery, readiness
  regeneration, and final review.
- A blocked-state contract that prevents submission-readiness promotion while
  real benchmark-valid evidence is missing.

## Acceptance Criteria

- `.specify/goals/v3/` contains a v3 planning-freeze goal contract.
- The goal states a 10h maximum budget.
- The goal is docs/process-only and does not require runtime edits.
- The goal explicitly preserves constitution constraints for config-first
  execution, factory boundaries, evidence-gated validity, leakage controls, and
  minimal auditable change sets.
- The goal names the current evidence blocker and prevents paper-readiness
  promotion without benchmark-valid evidence.
- The goal defines a default naming pattern and minimum required sections for
  future v3 goals.
- The goal gives later implementers enough context to decide whether their work
  belongs in evidence recovery, readiness regeneration, or final review.
- The goal records validation commands and acceptable blocked-state reporting.

## Validation Commands

```bash
python -m scripts.validate_docs
git status --short --untracked-files=all .specify/goals/v3
```

Expected results:

- Documentation validation passes, or reports only pre-existing unrelated
  issues not introduced by this v3 planning goal.
- `git status --short --untracked-files=all .specify/goals/v3` shows only the
  intended v3 goal file changes.

## Failure Handling

Report `FACT_MISMATCH` if current repository facts contradict this goal, such
as a submission-ready paper without real benchmark-valid evidence.

Report `SCOPE_VIOLATION` if completing this goal would require runtime,
configuration, registry, test, generated-atlas, GPU execution, or paper-claim
changes.

Report `BLOCKED_EXISTING_EVIDENCE_GAP` if validation fails because expected M2
run plans, GPU preflight reports, blocked ledgers, or paper evidence files are
missing. Do not silently treat those failures as v3 success; record that they
are known blockers for later v3 goals.

Report `WORKTREE_DIRTY_UNRELATED` if unrelated modified files are present. Do
not revert them as part of this goal.

## Review Checklist

- [ ] Does the goal state a 10h maximum budget?
- [ ] Is the goal docs/process-only?
- [ ] Does it avoid runtime, config, registry, test, and generated-atlas edits?
- [ ] Does it preserve `python main.py --config <yaml>`?
- [ ] Does it preserve the five config blocks?
- [ ] Does it preserve factory-first runtime boundaries?
- [ ] Does it keep PHM generative validity evidence-gated?
- [ ] Does it prevent `SUBMISSION_READY` promotion without benchmark-valid
      evidence?
- [ ] Does it identify M2-003 real evidence as the current blocker?
- [ ] Does it define the v3 naming pattern and required goal sections?
- [ ] Does it separate follow-up work into evidence recovery, readiness
      regeneration, and final review?
- [ ] Does it document acceptable blocked-state reporting for current
      validation failures?
