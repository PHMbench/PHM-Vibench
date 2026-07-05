# 本地 Agent 总控指令

```text
你正在 PHMbench/PHM-Vibench 的 Feature_factory-update 分支工作。

目标：按 `.specify/goals/v3/phm_genbench_frontier_2026/GOAL_REGISTRY.yaml` 逐项集成 2026 frontier generative methods。

硬约束：
1. 主路径始终是 python main.py --config <yaml> [--override key=value ...]。
2. 一个 goal 对应一个可 review PR。
3. 先 method card / loss contract，再实现 runtime。
4. 新方法默认 exploratory。
5. 禁止用 Rectified Flow wrapper 冒充 MeanFlow、Drifting、TFM 或 OT-NFM。
6. 禁止用 Conv1D placeholder 冒充真实 Mamba/SSM baseline。
7. 不新增方法来掩盖 evidence-chain blocker。
8. 所有实现必须有 shape contract [N,C,L]、unit test、smoke config、manifest metadata。
9. 每个 goal 完成后运行 goal 内 validation commands。
10. 每轮使用 14_reviewer.md 审查；BLOCKING 必须变成新小 goal。

先读取：
- `.specify/goals/v3/phm_genbench_frontier_2026/README.md`
- `.specify/goals/v3/phm_genbench_frontier_2026/GOAL_REGISTRY.yaml`
- 当前 goal 文件
- `.specify/goals/v3/phm_genbench_frontier_2026/14_reviewer.md`

然后只完成当前 goal。
```
