/goal

## Goal ID

GOAL-GEN-V4-000-FRONTIER-2026-10H-AGENT-LOOP

## Time Budget

10h maximum.

## Objective

Run a bounded V4 agent loop that uses the Frontier 2026 integration pack,
the local package summary, and the V4 reviewer loop to install, execute, and
review the frontier method goal queue one atomic goal at a time.

## Source Materials

- `.specify/goals/v4-updatenewmodel/1.md`
- `.specify/goals/v4-updatenewmodel/review.md`
- `.specify/goals/v4-updatenewmodel/phm_genbench_frontier_2026_integration_pack_v1_0/`
- `.specify/memory/constitution.md`
- `AGENTS.md`
- `CLAUDE.md`

## Scope

Allowed:

- Read and apply the integration pack through its installer.
- Create or update V4 blocker goals under `.specify/goals/v4-updatenewmodel/`.
- Install the pack payload only after a clean `--dry-run` shows no unreviewed
  conflicts.
- Execute the installed frontier goals in registry order, one goal at a time.
- Record reviewer results, validation commands, changed files, blockers, and
  next goal after each atomic goal.

Out of scope:

- Do not use installer `--force`.
- Do not clean, revert, normalize, or reorganize unrelated dirty worktree
  changes.
- Do not modify v1/v2 goal history.
- Do not claim dummy, toy, exploratory, or project-card results as
  `benchmark-valid`.
- Do not run real six-dataset paper benchmarks unless a later goal explicitly
  authorizes the resources and evidence contract.

## Required Behavior

1. Start by reading the source materials listed above.
2. Run the package installer in dry-run mode against the current repo:

   ```bash
   python .specify/goals/v4-updatenewmodel/phm_genbench_frontier_2026_integration_pack_v1_0/install_into_vibench.py --repo . --dry-run
   ```

3. If dry-run reports conflicts, stop and write a small V4 blocker goal that
   lists the conflicted paths and required manual decision.
4. If dry-run is clean, install without `--force`:

   ```bash
   python .specify/goals/v4-updatenewmodel/phm_genbench_frontier_2026_integration_pack_v1_0/install_into_vibench.py --repo . --apply
   ```

5. Validate package installation:

   ```bash
   python .specify/goals/v4-updatenewmodel/phm_genbench_frontier_2026_integration_pack_v1_0/validate_package.py --repo .
   ```

6. Read the installed frontier queue:

   ```text
   .specify/goals/v3/phm_genbench_frontier_2026/README.md
   .specify/goals/v3/phm_genbench_frontier_2026/GOAL_REGISTRY.yaml
   .specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md
   ```

7. Execute only the next eligible `GEN26-*` goal from the registry. Do not
   batch multiple goals into one review step.
8. After each atomic goal, run that goal's validation commands and then apply
   `.specify/goals/v4-updatenewmodel/review.md`.
9. If the reviewer decision is `PASS` or `PASS_WITH_WARNINGS`, record the
   result and advance to the next eligible registry goal.
10. If the reviewer decision is `BLOCKED`, stop execution and create a new
    small blocker goal under `.specify/goals/v4-updatenewmodel/` before doing
    any more runtime work.
11. Stop when the 10h budget is exhausted, when a blocker is found, or when
    `GEN26-012-FRONTIER-E2E-DUMMY-PILOT` has completed and passed review.

## Review Loop Contract

Every review pass must output the sections required by
`.specify/goals/v4-updatenewmodel/review.md`:

- Decision
- Score
- Blocking Issues
- Non-blocking Issues
- Evidence Matrix
- Commands Run
- Changed Files
- Next Goal
- New Goal Required

The loop may not advance if any blocking check fails. Blocking findings must be
converted into a new goal with a narrow scope, explicit validation commands, and
no unrelated cleanup.

## Acceptance Criteria

- The pack is installed only after a non-conflicting dry-run.
- The installed frontier queue contains `GOAL_REGISTRY.yaml`,
  `14_reviewer.md`, and at least 13 `GEN26-*` goals.
- Each completed goal has validation evidence and a V4 reviewer decision.
- Any blocker has a corresponding small V4 goal before further execution.
- Existing entrypoint remains `python main.py --config <yaml>
  [--override key=value ...]`.
- All new frontier methods default to `exploratory`.
- No placeholder, wrapper, toy, or smoke output is promoted to
  `benchmark-valid`.

## Validation Commands

```bash
python -m scripts.validate_docs
git status --short --untracked-files=all -- .specify/goals/v4-updatenewmodel
rg -n "10h maximum|GOAL-GEN-V4-000|PASS_WITH_WARNINGS|New Goal Required|--force" .specify/goals/v4-updatenewmodel
python .specify/goals/v4-updatenewmodel/phm_genbench_frontier_2026_integration_pack_v1_0/install_into_vibench.py --repo . --dry-run
```

## Failure Handling

- Installer conflict: stop and create a blocker goal listing exact paths.
- Validation failure: record command output and create a blocker goal unless
  the failure is proven unrelated to V4.
- Reviewer `BLOCKED`: stop immediately and create a blocker goal.
- Missing external resources: record the blocked state; do not silently reroute
  to CPU or weaker evidence.
- Time budget exhausted: stop with current goal status, commands run, changed
  files, next eligible goal, and remaining blockers.
