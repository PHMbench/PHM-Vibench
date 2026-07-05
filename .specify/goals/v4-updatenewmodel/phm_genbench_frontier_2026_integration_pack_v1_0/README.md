# PHM-GenBench Frontier 2026 Integration Pack v1.0

本包用于将 2026 年前沿生成模型研究路线以 **repo-native、claim-safe、goal-driven** 的方式集成到 PHM-Vibench `Feature_factory-update` 分支。

它不会直接覆盖 runtime，也不会把 10 个方法一次性塞进 benchmark core。安装后会加入：

- 10 个 method cards 与 loss cards；
- frontier method registry 与 JSON schema；
- 13 个可逐个执行的 `/goal`；
- reviewer gate；
- dummy frontier pilot matrix 模板；
- 一个最终端到端 dummy pilot goal；
- 安装、校验和回滚清单。

## 设计边界

- 维护入口保持 `python main.py --config <yaml> [--override key=value ...]`。
- CFM / Rectified Flow / DDPM 保持论文核心 baseline。
- 新前沿方法默认 `exploratory`。
- W-Flow / Drifting 首先只做 toy/research 路线。
- CoGenCast / path-dependent physical field 只建立 project card，不进入当前 raw-vibration benchmark。
- 没有 method-specific loss、manifest、eval evidence、statistical adequacy 与 promotion gate，不得进入 benchmark-valid 表。

## 快速安装

```bash
python install_into_vibench.py --repo /path/to/PHM-Vibench --dry-run
python install_into_vibench.py --repo /path/to/PHM-Vibench --apply
python validate_package.py --repo /path/to/PHM-Vibench
```

安装完成后，从以下文件开始：

```text
.specify/goals/v3/phm_genbench_frontier_2026/GOAL_REGISTRY.yaml
.specify/goals/v3/phm_genbench_frontier_2026/GEN26-000-FRONTIER-METHOD-CARDS.md
```

最终 smoke 闭环目标：

```text
GEN26-012-FRONTIER-E2E-DUMMY-PILOT.md
```
