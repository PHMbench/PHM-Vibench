# PHM-Vibench 五维模块化验证规范与兼容性真值矩阵（`Pipeline × Data × Model × Task × Loss`）

本文档面向 `PHM-Vibench` “配置驱动全模块化自由装配、不限定模型范式、声明实验严格等于执行实验”的架构目标，在组织级宪章 `P1`–`P6`、训练内核宪章 `P7`–`P11` 与社区工程目标 `G1`–`G4` 约束下，系统定义 **`Pipeline × Data × Model × Task × Loss` 五个维度的单模块原子验证规范（L0）、跨维合法组合与静态阻断真值矩阵（L1 / L1-Neg）以及真实公开数据集复核锚点（L2）**。

## 1. 验证总体架构：用接口因式分解覆盖 $10^4$ 组合空间

通过锁定数据侧不可变批次元组 $\mathcal{B}_b = (\mathbf{X}_b \in \mathbb{R}^{B \times L \times C_{\max}},\, \mathbf{M}_b^{\mathrm{ch}},\, \mathcal{S}_b,\, \mathbf{Y}_b,\, \boldsymbol{\eta}_b)$ 与模型侧无状态不可变输出 $\hat{\mathcal{O}}_b = (\hat{\mathbf{Y}},\, \mathbf{F},\, \{\mathcal{L}_{\mathrm{aux}}^{(r)}\})$，五维验证复杂度按四层金字塔因式分解：

| 验证层级 | 覆盖对象与组合规模 | 数据源与算力预算 | 触发时机（CI 门禁） | 对应目标与原则 |
| :--- | :--- | :--- | :--- | :--- |
| **L0 单维原子契约层** | 仓内 **100% 注册组件**逐一独立对接标准合成桩（3 核心 `Pipeline` + 全部 `Reader/Dataset` + **全部 41+ 模型** + 全部 `Task` + 全部 19 个损失与正则项） | 内存确定性合成张量，纯 CPU `< 15 s` | 每次 `git push` / PR 必跑 | `P7`, `P9`, `P10`, `P11`, `G1`, `G2` |
| **L1 五维等价类正交组合层** | 3 正交 `Pipeline` × 6 `Data` 协议 × 4 `Model` 能力等价类 × 7 `Task` 协议 × 7 `Loss` 语义族的 **16 组黄金等价类代表五元组**（含同族 `Loss` 热插拔遍历与 `T1`–`T6` 断言） | 内存微批次（`B=4, L=64`），`fit → best_ckpt → test → 2-seed 聚合`，纯 CPU `< 45 s` | 每次 PR 必跑（`core-quality-gates.yml`） | `P1`, `P7`, `P9`–`P11`, `G2` |
| **L1-Neg 静态阻断负例层** | **12 类跨维非法混搭五元组**（幽灵状态、缺必需状态、盲域泄漏、定通道喂补零、跨语义族损失、缺 `features` 槽位、退役 `Pipeline` 等） | **零 PyTorch 训练栈导入**，纯配置与元数据集合代数，CPU `< 2 s` | 每次 PR 必跑（要求拦截率 `= 100%`） | `P1`, `P3`, `P8`, `G2` |
| **L2 真实公开数据集复核层** | MFPT、CWRU 等代表性公开工业数据集三随机种子（`17, 18, 19`）端到端复算锚点 | 真实公开数据集 + 完整周期训练，独立脚本重算误差 `<= 1e-6` | 发包门禁与核心算子变更时触发 | `P1`, `P2`, `P6`, `G3`, `G4` |

## 2. 五维单模块各自独立原子验证清单（L0 Per-Dimension Contracts）

### 2.1 `Pipeline` 维：生命周期阶段编排器收敛与原子验证（对齐 `P1, P2, P5`）

| 现行模块标识 | 阶段一（当前发包门禁）验证要求 | 终态收敛归宿 | L0 阶段编排原子必测断言 |
| :--- | :--- | :--- | :--- |
| `Pipeline_01_Fault_Diagnosis` | **主线必过（`supported`）**：承载全部单阶段判别、回归、`DG`/`CDDG`/`FS`/`GFS` 与单阶段预训练 | 通用**单阶段标准编排器（`SingleStage`）** | ① 返回 `None` 必判失败；② `test` 前强制恢复 `val` 最佳权重；③ 声明指标在 `test_metrics` 中 100% 非空有限；④ 多种子写入单一不可变调用根目录 |
| `Pipeline_02_Pretraining_Few_Shot` | **受限支持（`supported_limited`）**：维持单阶段 Demo 冒烟不退化 | 与 `Pipeline_03` 合并为**多阶段迁移编排器（`MultiStage`）** | ① 完整执行三阶段不截断；② 跨阶段权重键匹配显式校验；③ 跨阶段传递源训练集冻结的 `StateScaler` 描述符 |
| `Pipeline_03_Multitask_Pretraining_Finetuning` | **默认阻断（`opt_in_required=True`）**：未传 `--allow-experimental` 必抛 `PipelineMaturityError` | 合并入 `MultiStage` 后归档原入口，清除吞没阶段异常的遗留分支 | 验证任何子阶段抛错均立即向上冒泡终止进程，零异常吞没（`P1`） |
| `Pipeline_04_Unified_Evaluation` | **强制阻断（`experimental_blocked`）** | **彻底退役**：纯评估收敛为 `SingleStage(mode="eval_only", ckpt_path=...)` | L1-Neg 负例断言：配置引用 `Pipeline_04` 时在预检显式报错并提示替代语法 |
| `Pipeline_05_Explainable_Fault_Diagnosis` | **兼容隔离（`compatibility`）** | 解耦为可插拔**后置解释回调钩子（`ExplanationHook`）** | 验证开启解释钩子前后主模型 `test_metrics` 数值完全恒等（`delta == 0.0`） |
| `Pipeline_06_Generative_Modeling` | **契约受控（`experimental_contract`）** | **条件生成与采样编排器（`GenerativeStage`）** | ① 固定随机种子下 ODE 采样波形可精确复现；② 生成控制条件键 $c_{\mathrm{gen}}$ 与判别评估标签 `batch["y"]` 严格隔离 |
| `Pipeline_ID` | **兼容隔离（`compatibility`）** | **彻底退役**：随遗留 `id_data_factory` 一并下线 | L1-Neg 负例断言：公开 CLI 默认拒绝已弃用的 `id` 路由 |

### 2.2 `Data` 维、`Model` 四大等价类（`M-C1`–`M-C4`）、`Task` 防火墙与 `Loss` 七大封闭语义族（`F1`–`F7`）

- **`Data` 六项 L0 核验**：① 物理个体先切分零重叠；② `[B, L, C_max]` 权威轴序与补零前 `NaN`/`Inf` 早阻断；③ `StateBundle` 四槽键集互斥与 `MappingProxyType` 不可变冻结；④ `StateOntology` 真实 SI 单位门禁（拒绝 `"unknown"`/`"arbitrary"`）；⑤ `OptionalStateScaler` 仅源训练集 `present_mask==True` 拟合并只读挂载 `scaler_stats`（绝不覆写原始 SI `values`）；⑥ 缺失状态有限 `0.0` 占位且 `StateBundle` 零标签/`file_id` 混入。
- **`Model` 四大完备能力等价类（覆盖全部 41+ 注册模型）**：`M-C1` 纯波形定通道无状态 `f(x)`（含 `**kwargs` 保守无状态防呆，扫非整除窗口 `L in {64, 127}`）；`M-C2` 变通道无状态 `f(x, channel_mask)`（补零等价 `<= 1e-6`）；`M-C3` 显式状态感知混合模型 `f(x, channel_mask, state)`（物理前端读原始 SI `Hz` + 神经后端 `Gather-Encode-Scatter` 零梯度污染）；`M-C4` 复合表征/内生 `aux_losses`/3D 向量场模型（内部 1D 卷积确定性 `.transpose(1, 2)` 闭环）。
- **`Loss` 七大封闭语义族（取代 `task_semantics.py` 中的 `"custom"` 盲区，并修复 `Components/loss.py` 未实例化类缺陷）**：`F1: multiclass` (`CE`, `NLL`, `FOCAL`)、`F2: binary` (`BCE`)、`F3: regression` (`MSE`, `MAE`, `HUBER`, `GAUSSIAN_NLL`)、`F4: episodic_metric` (`PROTOTYPICAL`, `MATCHING`, `TRIPLET`，强制校验 `ModelOutput.features`)、`F5: ssl_contrastive` (`INFONCE`, `SUPCON`, `BARLOWTWINS`, `VICREG`，强制校验 `features`)、`F6: waveform_recon` (`SIGNAL_MASK_LOSS`, `MASKED_MSE`，强制 3D `[B, L, C_max]`)、`F7: vector_field_flow` (`FLOW_MATCHING`, `MEAN_FLOW`，强制 3D)，外加正交 `regularizers` (`MMD`, `CORAL`, `TENT_ENTROPY`)。

## 3. L1 16 组正向等价类五元组与 L1-Neg 12 类静态阻断套件

全部 **16 组正向五维组合（`C-01` 至 `C-16`）**、**12 类零 GPU 预检静态阻断负例（`N-01` 至 `N-12`）** 以及 **`T1`–`T6` 不变性命题** 均已在 `test/test_5d_modular_contracts.py` 中实现为自动化契约门禁（`python -m pytest test/test_5d_modular_contracts.py -q`），用于保障社区任意合法配置自由组合不崩、非法混搭第 0 秒显式阻断。
