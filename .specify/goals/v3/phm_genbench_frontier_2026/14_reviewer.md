# Frontier 2026 Reviewer Gate

审查当前 goal 的实现，只输出：

- Decision
- Score
- Blocking Issues
- Non-blocking Issues
- Evidence Matrix
- Commands Run
- Changed Files
- Next Goal
- New Goal Required

## Blocking checks

1. 是否保持 `python main.py --config <yaml>` 主路径。
2. 是否有 method-specific loss，而不是复用 Rectified Flow 后改名字。
3. 是否声明 `[N,C,L]` shape contract。
4. 是否有 unit test、smoke config 和 preflight command。
5. 是否记录 method fidelity / runtime status / claim status。
6. 是否默认 exploratory。
7. 是否生成或扩展 synthetic manifest、eval evidence、stage ledger metadata。
8. 是否阻止 placeholder / experimental wrapper 进入 benchmark-valid。
9. 是否未把 Conv1D placeholder 称作 Mamba。
10. 是否未把 toy/project-only 方法放进 paper benchmark matrix。
11. 是否保留 `benchmark-valid` / `exploratory` / `docs-only` 这三个
    constitution vocabulary，不引入 `benchmark_valid`、`research_only` 或
    `benchmark_candidate` 作为可提升 claim 状态。

只要任一 Blocking check 失败，Decision=BLOCKED。
若 Decision=BLOCKED，`New Goal Required` 必须给出一个小而可执行的后续
goal 名称与范围。
