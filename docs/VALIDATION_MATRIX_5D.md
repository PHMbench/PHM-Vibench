# PHMFactory 五维模块化验证规范与兼容性真值矩阵（`Pipeline × Data × Model × Task × Loss`）

本文档面向 `PHM-Vibench`（`PHMFactory`）“配置驱动全模块化自由装配、不限定模型范式、声明实验严格等于执行实验”的终态架构目标，在组织级宪章 `P1`–`P6`、训练内核宪章 `P7`–`P11` 与项目里程碑门禁 `G1`–`G5` 约束下，系统定义 **`Pipeline × Data × Model × Task × Loss` 五个维度的单模块原子验证规范（L0）、跨维合法组合与静态阻断真值矩阵（L1 / L1-Neg）以及真实数据科学复核黄金锚点（L2）**。

## 1. 验证总体架构：用接口因式分解破解 $10^4$ 组合爆炸

现行 `dev` 源码中，`7 Pipelines × ~7 Data 协议 × 41+ Models × ~8 Tasks × ~15 Losses` 的原始五维笛卡尔积超过 $6 \times 10^4$ 种组合；若仅维护 `SUPPORTED_COMBINATIONS.md` 现有的 8 条固定冒烟配方，无法证明用户在 YAML 中自由替换模型或损失函数时的正交兼容性。

通过锁定两道标准化中间契约——数据侧不可变批次元组 $\mathcal{B}_b = (\mathbf{X}_b \in \mathbb{R}^{B \times L \times C_{\max}},\, \mathbf{M}_b^{\mathrm{ch}},\, \mathcal{S}_b,\, \mathbf{Y}_b,\, \boldsymbol{\eta}_b)$ 与模型侧无状态不可变输出 $\hat{\mathcal{O}}_b = (\hat{\mathbf{Y}},\, \mathbf{F},\, \{\mathcal{L}_{\mathrm{aux}}^{(r)}\})$——全空间验证复杂度按四层金字塔因式分解：

$$
\mathcal{V}_{\mathrm{all}} = \underbrace{\bigcup_{d \in \{P, D, M, T, L\}} \mathcal{V}_{\mathrm{L0}}(d)}_{O(\sum N_d)\;\text{单维 100\% 注册组件原子插头测试}} \;\cup\; \underbrace{\mathcal{V}_{\mathrm{L1}}\bigl(\widetilde{\mathcal{P}}_{1..3} \times \widetilde{\mathcal{D}}_{1..6} \times \widetilde{\mathcal{M}}_{1..4} \times \widetilde{\mathcal{T}}_{1..7} \times \widetilde{\mathcal{L}}_{1..7}\bigr)}_{\text{能力等价类五维合法正交全交集 + }\texttt{T1-T6}\text{ 不变性}} \;\cup\; \underbrace{\mathcal{V}_{\mathrm{L1\text{-}Neg}}}_{\text{0 GPU }\texttt{Preflight}\text{ 100\% 负例阻断}} \;\cup\; \underbrace{\mathcal{V}_{\mathrm{L2}}(\mathcal{E}_{\mathrm{anchor}})}_{\text{真实数据 }\texttt{baseline\_valid}\text{ 科学复核}}
$$

| 验证层级 | 覆盖对象与组合规模 | 数据源与算力预算 | 触发时机（CI 门禁） | 对应目标与原则 |
| :--- | :--- | :--- | :--- | :--- |
| **L0 单维原子契约层** | 仓内 **100% 注册组件**逐一独立对接标准合成桩（3 核心 `Pipeline` + 全部 `Reader/Dataset` + **全部 41+ 模型** + 全部 `Task` + 全部 17 个 `Loss`） | 内存确定性合成张量，纯 CPU `< 15 s` | 每次 `git push` / PR 必跑 | `P7`, `P9`, `P10`, `P11`, `G2` |
| **L1 五维等价类正交组合层** | 3 正交 `Pipeline` × 6 `Data` 协议 × 4 `Model` 能力等价类 × 7 `Task` 协议 × 7 `Loss` 语义族的 **16 组黄金等价类代表五元组**（含同族 `Loss` 热插拔遍历与 `T1`–`T6` 断言） | 内存微批次（`B=4, L=64`），`fit → best_ckpt → test → 2-seed 聚合`，纯 CPU `< 45 s` | 每次 PR 必跑（`core-quality-gates.yml`） | `P1`, `P7`, `P9`–`P11`, `G3` |
| **L1-Neg 静态阻断负例层** | **12 类跨维非法混搭五元组**（幽灵状态、缺必需状态、盲域泄漏、定通道喂补零、跨语义族损失、缺 `features` 槽位、退役 `Pipeline` 等） | **零 PyTorch 训练栈导入**，纯配置与元数据集合代数，CPU `< 2 s` | 每次 PR 必跑（要求拦截率 `= 100%`） | `P1`, `P3`, `P8`, `G3` |
| **L2 真实数据科学复核层** | `Gate-1 [v0.3.0]` 1 组（MFPT 3-seed）$\to$ `Gate-2 [v1.0]` 5 组跨协议真实工业数据集五元组 | 真实公开数据集 + GPU/多核完整周期训练，独立脚本重算误差 `<= 1e-6` | 发包门禁与核心算子变更时触发 | `P1`, `P2`, `P6`, `G1`, `G4` |

## 2. 五维单模块各自独立原子验证清单（L0 Per-Dimension Contracts）

### 2.1 `Pipeline` 维：生命周期阶段编排器收敛与原子验证（对齐 `P1, P2, P5`）

`Pipeline` 严格界定为**跨阶段训练生命周期与权重移交编排器**，不重复承载具体预测任务语义。现行 `phmfactory/pipelines.py` 中 7 个入口按分代际双层门禁收敛如下：

| 现行模块标识 | `Gate-1 [v0.3.0]` 状态与验证要求 | `Gate-2 [Target v1.0]` 终态归宿 | L0 阶段编排原子必测断言 |
| :--- | :--- | :--- | :--- |
| `Pipeline_01_Fault_Diagnosis` | **主线必过（`supported`）**：承载全部单阶段判别、回归、`DG`/`CDDG`/`FS`/`GFS` 与单阶段预训练 | 演进为通用**单阶段标准编排器（`SingleStage`）** | ① 返回 `None` 必判失败；② `test` 前强制恢复 `val` 最佳权重（禁止用末轮过拟合权重测试）；③ 声明指标在 `test_metrics` 中 100% 非空有限；④ 多种子写入单一不可变调用根目录 |
| `Pipeline_02_Pretraining_Few_Shot` | **受限支持（`supported_limited`）**：维持单阶段 Demo 冒烟不退化 | 与 `Pipeline_03` 合并为**多阶段迁移编排器（`MultiStage`）** | ① 完整执行三阶段（如 `Pretrain → Finetune/FS/TTA → Test`）不截断；② 跨阶段权重键匹配显式白名单校验（严禁静默跳过不匹配层）；③ 跨阶段传递源训练集冻结的 `StateScaler` 描述符 |
| `Pipeline_03_Multitask_Pretraining_Finetuning` | **默认阻断（`opt_in_required=True`）**：未传 `--allow-experimental` 必抛 `PipelineMaturityError` | 合并入 `MultiStage` 后归档原入口，清除捕获并吞没阶段异常的遗留分支 | 验证任何子阶段抛错均立即向上冒泡终止进程，零异常吞没（`P1`） |
| `Pipeline_04_Unified_Evaluation` | **强制阻断（`experimental_blocked`）** | **彻底退役**：清除硬编码路径与 `sys.path` 篡改，纯评估收敛为 `SingleStage(mode="eval_only", ckpt_path=...)` | L1-Neg 负例断言：配置引用 `Pipeline_04` 时在 `Preflight` 显式报错并提示 `eval_only` 替代语法 |
| `Pipeline_05_Explainable_Fault_Diagnosis` | **兼容隔离（`compatibility`）** | 解耦为可插拔**后置解释回调钩子（`ExplanationHook`）**，可挂载于 `SingleStage` / `MultiStage` 测试步之后 | 验证开启解释钩子前后主模型 `test_metrics` 数值完全恒等（`delta == 0.0`），不篡改主评估流 |
| `Pipeline_06_Generative_Modeling` | **契约受控（`experimental_contract`）**：验证 `pipeline06_adapter` 接口不退化 | **条件生成与采样编排器（`GenerativeStage`）**：承载流匹配/扩散训练、确定性 ODE 采样合成与分布指标评估 | ① 固定随机种子下 ODE 采样波形可精确复现；② 生成控制条件键 $c_{\mathrm{gen}}$ 与判别评估标签 `batch["y"]` 严格隔离 |
| `Pipeline_ID` | **兼容隔离（`compatibility`）** | **彻底退役**：随遗留 `id_data_factory` 一并下线 | L1-Neg 负例断言：公开 CLI 默认拒绝已弃用的 `id` 路由并指向标准 `default` 配置 |

### 2.2 `Data` 维：防泄漏切分、`[B, L, C_max]` 与四槽 `StateBundle` 原子验证（对齐 `P3, P4, P9, P10, P11`）

`Data Factory`（含本地 `explicit_data_factory` 与 `[v0.3.1 Gate]` `phm_data` IoTDB 适配器；淘汰存在静默跳样本行为的 `department` 与 `id` 旧路径）在独立于任何模型与损失的 L0 测试中必须通过以下 6 项硬核验：

| 原子检验项 | 覆盖的数据子模块 | 输入扰动 / 测试构造 | 严格通过判据（Pass Criterion） |
| :--- | :--- | :--- | :--- |
| **D-L0-1 物理个体先切分零窗口泄漏** | `IID`, `DG`, `CDDG`, `FS`, `GFS`, `Pretrain` 全部 `SplitPlan` | 构造带 75% 重叠滑窗的多物理部件记录表 | 任意两划分的物理资产组交集为空 $\mathcal{G}_u \cap \mathcal{G}_v = \varnothing$（$u \neq v$），且跨集窗口原始采样区间零重叠 |
| **D-L0-2 `[B, L, C_max]` 权威轴序与坏值早阻断** | 全部 `Reader` + 异构 `Collate` | ① 混拼 2 通道与 6 通道样本；② 注入单个 `NaN`/`Inf` 采样点 | ① 正常混拼输出 `x.shape == (B, L, 6)`、`channel_mask.shape == (B, 6)`，补零区精确为 `0.0`；② 原始信号含 `NaN`/`Inf` 在补零前直接抛 `FloatingPointError` / `ValueError` |
| **D-L0-3 四槽键互斥与不可变冻结** | `StateBundle` (`temporal`, `scalars`, `categorical`, `semantic`) | ① 注入同名键至 `scalars` 与 `temporal`；② 尝试原地修改 `state.scalars["fs_hz"] = ...` | ① `__post_init__` 立即抛 `ValueError`；② 原地写字典抛 `TypeError`（`MappingProxyType` 冻结） |
| **D-L0-4 物理本体与真实 SI 量纲门禁** | `StateOntology` + 各数据集 `Adapter`（如 `CWRU`, `MFPT`, `HUST23`, `Ottawa19`） | 传入 `"unit": "unknown"` / `"arbitrary"`，或核查 `HUST23` 转频与采样率字段映射 | 伪单位 100% 抛错阻断；`HUST23` 轴转频映射至 `shaft_rate_hz` [Hz]，采集率 `51200.0` 映射至 `fs_hz` [Hz] |
| **D-L0-5 原始 SI 只读保真与无泄漏可选 `StateScaler`** | `OptionalStateScaler` + `ScalarState` | 开启 `scaled_keys=("fs_hz", "rpm_nominal")`，并将 `test` 集转速放大 100 倍、掺入 `present_mask=False` 样本 | ① `entry.values` 恒等于未缩放原始 SI 值（如 `51200.0`）；② `entry.scaler_stats` 均值/标准差仅等于 `train` 集 `present_mask==True` 子集统计矩，对 `test` 集导数严格为 `0` |
| **D-L0-6 零 `NaN` 缺失占位与标签/身份零混入** | `heterogeneous_collate_fn` + `phm_data` 适配器 | 跨库拼批（Dataset A 含负载，Dataset B 无负载）；扫描 `StateBundle` 全键 | 缺失槽位底层值恒为有限 `0.0` / `0` 且 `present_mask=False`（`torch.isnan` 计数 `= 0`）；`StateBundle` 内绝不出现 `y`、`label`、`file_id` |

### 2.3 `Model` 维：4 大能力等价类与 41+ 模型 100% 遍历原子验证（对齐 `P7, P8, P10, P11`）

框架不限定任何模型范式且严禁强制继承私有模型基类。仓内全部 41+ 个注册模型及任意外部原生 `torch.nn.Module` 按签名能力精确归入 **4 个完备等价类**，L0 测试必须用参数化循环**逐一实例化全部注册模型**跑完以下契约校验：

| 模型能力等价类 | 接口签名与属性特征 | 覆盖的仓内真实模型家族（`src/model_factory`） | L0 全量模型逐一必测断言 |
| :--- | :--- | :--- | :--- |
| **`M-C1` 纯波形定通道无状态类** | `forward(x)`（可带无关 `**kwargs`），未声明状态白名单（保守默认 $\mathcal{R}=\mathcal{O}=\varnothing$），`accepts_variable_channels=False` | `Baseline/GlobalAverageLinear`、`MLP/*`、标准 `CNN/{ResNet1D, TCN, MobileNet1D, MultiScaleCNN}`、`RNN/*`、外部原生 `nn.Module` / `timm` | ① 输入 `[B, L, C]`（测试 `L in {64, 127, 512}` 非整除边界）输出有限张量或 `ModelOutput`；② 函数参数绝不含 `file_id`；③ 即使含 `**kwargs` 亦被识别为 $\mathcal{R}=\mathcal{O}=\varnothing$ |
| **`M-C2` 变通道无状态类** | `forward(x, channel_mask)`，$\mathcal{R}=\mathcal{O}=\varnothing$，具备掩码感知池化或变变量注意力 | 支持 `channel_mask` 改造后的多通道通用骨干（如 Any-variate `PatchTST` / `TSMixer` / 掩码平均线性基线） | **补零等价断言（`T4`）**：2 通道真实信号单跑结果与右侧补零至 6 通道并传 `channel_mask=[1,1,0,0,0,0]` 的输出无穷范数误差 `<= 1e-6` |
| **`M-C3` 显式状态感知混合类** | `forward(x, channel_mask, state)`，显式声明非空 `required_states` / `optional_states` | `ISFM/{M_01_ISFM, M_02_ISFM_heterogeneous_batch, M_02_ISFM_Prompt, M_03_ISFM, M_P08_PhysicalConditioning}`（含 `E_01_HSE` 物理前端与 `FiLM` 神经调制） | ① **缺失梯度正交（`T2`）**：改变 `present_mask=False` 样本的占位常数不改变编码器权重梯度；② **双视图无冲突（`T5`）**：挂载 `scaler_stats` 时 `E_01_HSE` 仍读原始 `51200 Hz` 而 `FiLM` 读归一化值；③ `FiLM/AdaLN-Zero` 第 0 步零初始化恒等 |
| **`M-C4` 复合表征/内生正则/生成向量场类** | 显式返回 `ModelOutput(pred, features, aux_losses)` 或输出 `[B, L, C_max]` 速度场（含 1D 卷积子模块内部确定性转置） | 对比/度量学习骨干（`ContrastiveSSL`, `B_11_MomentumEncoder`）、`MoE`（返回负载均衡 `aux_losses`）、生成式 `FiLM1D` / `CFM` 网络 | ① `provides_features=True` 时 `features` 非空且维度与文档一致；② `aux_losses` 为纯函数标量字典（无有状态 `consume_auxiliary_losses()` 副作用）；③ 内部 1D 卷积严格出入口确定性 `.transpose(1, 2)` 还原 `[B, L, C_max]`（零 `.shape == in_channels` 猜轴） |

### 2.4 `Task` 维：防火墙剥离、自适应分派与分组评估原子验证（对齐 `P7, P8, P9`）

| 原子检验项 | 覆盖的 `src/task_factory` 任务类 | 核心验证内容与通过判据 |
| :--- | :--- | :--- |
| **T-L0-1 监督真值与溯源 ID 物理剥离（`T1`）** | `Default_task`, `DG/*`, `CDDG/*`, `FS/*`, `GFS/*`, `RUL/*` | 拦截 `model.forward` 实参：确认 `batch["y"]` 与 `batch["meta"]`（含 `file_id`, `dataset_id`）100% 未传入模型；随机打乱 `y`、`file_id` 与未准入状态键 $k \notin \mathcal{A}$ 时模型前向输出逐位恒等 |
| **T-L0-2 受控角色转换隔离（SSL & 生成条件）** | `pretrain/*`（掩码状态回归）、`generative/flow_matching`、`FS` Episodic | SSL 预测转速时，目标从投影前 $\mathcal{S}_b$ 提取且确保 `rpm_nominal` $\notin \mathcal{A}$（入模 `state` 中已剔除该键）；生成任务控制键 $c_{\mathrm{gen}}$ 与判别评估 `batch["y"]` 存储于不同字段 |
| **T-L0-3 跨数据集混批分组指标更新** | 全部判别与回归 `Task` + `system_metrics_tracker` | 喂入同一 Batch 内混合 `dataset_id=["CWRU", "MFPT"]` 的样本：不再抛 `"cannot mix dataset identities"`，且分数据集指标 `acc_CWRU`、`acc_MFPT` 与拆开单跑完全一致 |
| **T-L0-4 三档无状态模型自适应分派** | `dispatch_modular_forward` 统一分派入口 | 同一 `Task` 无需改一行代码即可依次驱动 `M-C1`（纯张量输出自动包装为 `ModelOutput`）、`M-C2`、`M-C3`、`M-C4`，并按权重 $\lambda_r$ 准确累加 `ModelOutput.aux_losses` |
| **T-L0-5 捷径审计与反事实探针（`T6`）** | 状态感知任务评估器 | 开启 `fusion="state_only"` 时，将输入波形 $\mathbf{X}$ 替换为 $\mathbf{0}$ 或任意高斯噪声 $\boldsymbol{\epsilon}$，输出严格恒等；反事实探针 $\Delta_{\mathrm{CF}}(k)$ 对有效依赖键返回有限非负 KL 散度 |

### 2.5 `Loss` 维：7 大封闭语义族强类型注册表与现存缺陷清零（对齐 `P1, P7, P8`）

彻底废除 `phmfactory/task_semantics.py` 中的 `"custom"` 宽泛兜底分支，将仓内全部损失函数纳入 **7 大封闭语义族（`EstimandFamily`）** 并强制校验 `RequiredOutputSlot`：

| 损失语义族 (`EstimandFamily`) | 覆盖的注册损失组件（`Components/`） | 必需 `ModelOutput` 槽位 | 兼容 `Data` 目标域 | 兼容评估指标族 (`task.metrics`) | L0 原子必测断言 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`F1: multiclass`** | `CE`, `NLL`, `FOCAL` | `pred: [B, K]` ($K \ge 2$) | 离散类别索引 $\mathbb{Z}_{[0, K)}$ | `acc`, `f1`, `precision`, `recall`, `auroc` | 实例可调用（非类对象）、返回 0 维有限标量、对 `pred` 梯度有限非零 |
| **`F2: binary`** | `BCE` | `pred: [B]` 或 `[B, 1]` | 二值标签 $\{0, 1\}$ | `acc`, `f1`, `precision`, `recall`, `auroc` | 极值 Logits（`±50`）下数值稳定无 `NaN` |
| **`F3: regression`** | `MSE`, `MAE`, `HUBER`, `GAUSSIAN_NLL` | `pred: [B]` 或 `[B, D_y]` | 连续实数（如 RUL / 健康度） $\mathbb{R}^{D_y}$ | `mse`, `mae`, `r2`, `mape` | 预测等于真值时 `MSE`/`MAE` 精确为 `0.0` |
| **`F4: episodic_metric`** | `PROTOTYPICAL`, `MATCHING`（修复未实例化缺陷）, `TRIPLET` | `features: [B, D_f]`（强制 `provides_features=True`） | Episode Support/Query 类别索引 | `acc`, `f1`（基于原型/匹配距离转 Logits） | **回归防呆**：断言 `get_loss_fn("MATCHING")` 返回已实例化 `nn.Module` 而非类本身 |
| **`F5: ssl_contrastive`** | `INFONCE`, `SUPCON`, `BARLOWTWINS`, `VICREG` | `features: [B, D_f]`（双视图或投影特征） | 无标签自监督视图对或伪标签 | `ssl_align_loss`, `feature_std`（线性探针前不混用分类 `acc`） | 坍缩常数特征输入时方差正则项显式拉升惩罚、防除零 `NaN` |
| **`F6: waveform_recon`** | `SIGNAL_MASK_LOSS`（修复未实例化缺陷）, `MASKED_MSE` | `pred: [B, L, C_max]`（配合 `channel_mask` 与掩码位置） | 原始掩码区波形片段 $\mathbb{R}^{B \times L \times C_{\max}}$ | `mse`, `mae`（仅在有效通道掩码区积分） | **补零区零贡献**：右侧补零通道（$M_{b,c}^{\mathrm{ch}}=0$）注入任意残差不改变损失值与梯度 |
| **`F7: vector_field_flow`** | `FLOW_MATCHING`, `MEAN_FLOW` | `pred: [B, L, C_max]` 瞬时速度场 $v_\theta(x_t, t, \mathcal{S})$ | 线性插值目标流场 $u_t = x_1 - x_0$ | `flow_mse`, `spectral_fd`, `mmd_gen` | $t \in [0, 1]$ 边界采样稳定，有效通道掩码外速度场损失严格置零 |
| **正交附加正则槽 (`regularizers`)** | `MMD`, `CORAL`, `DOMAIN_ADV`（由 `task.regularizers` 声明） | `features: [B, D_f]` + `meta["domain_id"]`（仅训练期源域间对齐） | 多源域训练批次（`DG` / `CDDG`） | 不改变主任务指标族 | 同分布两源域特征输入时 `MMD`/`CORAL` 精确趋近 `0.0`；绝不读取目标测试域身份 |

## 3. 五维交叉组合验证真值矩阵（L1 Positive & L1-Neg Preflight）

### 3.1 零 PyTorch `Preflight` 五维合法性静态判定公理

任意五元组配置 $\mathcal{C} = (\mathcal{P}, \mathcal{D}, \mathcal{M}, \mathcal{T}, \mathcal{L})$ 在 `phmfactory preflight` 阶段获准放行，当且仅当同时满足以下五项纯静态布尔谓词（耗时 `< 10 ms`，零 GPU 分配）：

1. **编排成熟度门禁**：$\mathcal{P} \notin \{\texttt{Pipeline\_04}, \texttt{Pipeline\_ID}\} \;\land\; (\neg \mathrm{OptIn}(\mathcal{P}) \lor \texttt{allow\_experimental})$；
2. **变通道兼容性**：$\mathrm{VarChannel}(\mathcal{D}) \implies \mathrm{AcceptsChannelMask}(\mathcal{M})$；
3. **状态集合代数（`P8`）**：$\bigl(\mathcal{A} \cap \mathcal{F}(\Pi_{\mathcal{D},\mathcal{T}}) = \varnothing\bigr) \;\land\; \bigl(\mathcal{R}(\mathcal{M}) \subseteq \mathcal{A} \subseteq \mathcal{R}(\mathcal{M}) \cup \mathcal{O}(\mathcal{M})\bigr)$；
4. **任务-损失-指标同族（`task_semantics`）**：$\mathrm{Family}(\mathcal{D}) = \mathrm{Family}(\mathcal{T}) = \mathrm{Family}(\mathcal{L}_{\mathrm{main}}) = \mathrm{Family}(\texttt{task.metrics})$；
5. **输出槽位与维度匹配**：$\bigl(\mathrm{ReqSlots}(\mathcal{L}_{\mathrm{all}}) \subseteq \mathrm{OutSlots}(\mathcal{M})\bigr) \;\land\; \bigl(\mathrm{OutRank}(\mathcal{M}) = \mathrm{ReqRank}(\mathcal{L}_{\mathrm{main}})\bigr)$。

### 3.2 L1 合法五维等价类全交集验证矩阵（16 组正交标准组合）

以下 16 组参数化五元组覆盖全部合法架构交叉面，每一组在 CI 中均使用合成微批次执行完整 `Preflight → Fit → Best Checkpoint Restore → Test → Multi-Seed Aggregation` 闭环：

| 组合 ID | 门禁级别 | `Pipeline` 编排维 | `Data` 协议与状态特征 | `Model` 等价类与代表模型 | `Task` 协议维 | `Loss` 组合维（支持同族遍历） | 核心跨维耦合验证目标 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **C-01** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `IID` 定通道 (`C=3`), 无状态 ($\mathcal{S}=\varnothing$) | `M-C1` (`GlobalAverageLinear` / `ResNet1D`) | `Default_task` (分类) | `F1: CE` $\leftrightarrow$ `FOCAL` $\leftrightarrow$ `NLL` | 最简纯波形基线与 `F1` 同族损失零改码热插拔、最佳权重恢复闭环 |
| **C-02** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `IID` 定通道 (`C=2`), 无状态 | `M-C1` (外部原生 `nn.Module` 线性/MLP) | `RUL/prediction` (回归) | `F3: MSE` $\leftrightarrow$ `MAE` $\leftrightarrow$ `HUBER` | 零私有基类外部 `nn.Module` 接入回归任务与 `F3` 损失热插拔（`P7`） |
| **C-03** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `IID` 定通道 (`C=1`), 二分类异常数据 | `M-C1` (`TCN` / `MobileNet1D`) | `Default_task` (二分类异常) | `F2: BCE` | 二分类 Logits 与 `BCE` + `auroc/f1` 有限值指标闭环 |
| **C-04** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `DG` 跨工况定通道, 含原始 SI `fs_hz` + `rpm_nominal`（未开 `StateScaler`） | `M-C3` (`M_01_ISFM` 含 `E_01_HSE`) | `DG/classification` (盲域 $\mathcal{F}=\{d_{\mathrm{dom}}\}$) | `F1: CE` | 盲域防泄漏 + 未缩放原始 SI `fs_hz` 直驱物理时间网格 $\Delta t = f_s^{-1}$（`P9`, `P10`） |
| **C-05** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `DG` 跨工况部分缺失状态 (`load_nm` 50% `present_mask=0`), **开启 `OptionalStateScaler`** | `M-C3` (`M_P08_PhysicalConditioning` 物理前端 + `FiLM` 神经后端) | `DG/classification` ($\mathcal{A}=\{f_s, \omega, \tau\}$) | `F1: FOCAL` | **单键双消费与零梯度污染（`T2`, `T5`）**：物理算子读原始 SI `values`、神经 `ScalarEncoder` 读 `scaler_stats` 归一化视图 |
| **C-06** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `DG` 多源域定通道 | `M-C4` (`ResNet1D` 带 `features` 输出) | `DG/classification` | `F1: CE` + `reg: MMD / CORAL` | 主分类损失与可插拔跨源域特征对齐正则损失复合装配 |
| **C-07** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `CDDG` 跨系统混批（`C_A=2, C_B=6` 右补零至 `[B,L,6]`）+ 无状态 | `M-C2` (掩码感知 `PatchTST` / `MaskedAvgLinear`) | `CDDG/classification` (分库指标) | `F1: CE` | `[B, L, C_max]` 变通道补零等价（`T4`）与混合 `dataset_id` 分数据集指标聚合（`P7`, `P11`） |
| **C-08** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `CDDG` 跨系统变通道 + 异构四槽状态（`fs_hz`, `channel_modality`, `prompt` 部分缺失） | `M-C3` (`M_02_ISFM_heterogeneous_batch` / `M_02_ISFM_Prompt`) | `CDDG/classification` | `F1: CE` | 四槽异构状态 + 变通道掩码 + 零 `file_id` 反查全链路联调 |
| **C-09** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `CDDG` 跨系统变通道 | `M-C4` (`MoE` 骨干，返回 `features` + `aux_losses["load_balance"]`) | `CDDG/classification` | `F1: CE` + `reg: CORAL` + `ModelOutput.aux_losses` | 三源损失（主损失 + 任务域正则 + 模型内生 `MoE` 辅助损失）无状态纯函数加权反传 |
| **C-10** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `FS` `5-way 1-shot` Episode 采样数据 | `M-C4` (提供 `features` 的度量骨干) | `FS/classification` | `F4: PROTOTYPICAL` $\leftrightarrow$ `MATCHING` $\leftrightarrow$ `TRIPLET` | 少样本 Episode 采样器与已修复实例化的 `F4` 度量损失族互换 |
| **C-11** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `GFS` 跨系统变通道少样本 + 传感器模态状态 | `M-C3` + `M-C4` (状态感知表征模型) | `GFS/classification` | `F4: PROTOTYPICAL` | 跨系统变通道 + 状态条件少样本泛化闭环 |
| **C-12** | `Gate-1 [v0.3.0]` | `SingleStage` (`Pipeline_01`) | `Pretrain` 多库无标签波形 + `fs_hz` | `M-C4` (`ContrastiveSSL` / `B_11_MomentumEncoder`) | `pretrain/hse_contrastive` | `F5: INFONCE` $\leftrightarrow$ `BARLOWTWINS` $\leftrightarrow$ `VICREG` | 单阶段自监督表征预训练与 `F5` 对比损失族热插拔 |
| **C-13** | `Gate-2 [v1.0]` | `SingleStage` (`Pipeline_01`) | `Pretrain` 变通道掩码波形（`C_A=3, C_B=6`） | `M-C4` (`MaskedAutoencoder` 输出 `[B, L, C_max]`) | `pretrain/masked_recon` | `F6: SIGNAL_MASK_LOSS` $\leftrightarrow$ `MASKED_MSE` | `[B, L, C_max]` 波形重构损失仅在有效通道掩码区积分、补零区零梯度污染 |
| **C-14** | `Gate-2 [v1.0]` | `MultiStage` (`Pipeline_02/03` 合并态) | Stage 1: `Pretrain` 大库 + 开启 `StateScaler` $\to$ Stage 2: `FS` 目标域小样本 | `M-C3` + `M-C4` (`M_01_ISFM` 预训练骨干 $\to$ 分类头微调) | Stage 1 `pretrain` $\to$ Stage 2 `FS/classification` | Stage 1 `F5: INFONCE` $\to$ Stage 2 `F1: CE` | **跨阶段状态与权重契约**：三阶段无截断执行、显式骨干权重加载、源训练集 `StateScaler` 冻结透传目标域 |
| **C-15** | `Gate-2 [v1.0]` | `MultiStage` (`Pipeline_02` + `TTA` 阶段) | Stage 1: 源域训练 $\to$ Stage 2: 目标域有序无标签流 (`tent_stream` / `sar_stream`) | `M-C3` (含可自适应归一化层的模型) | Stage 1 `DG/classification` $\to$ Stage 2 `TTA` | Stage 1 `F1: CE` $\to$ Stage 2 熵最小化 (`TENT`/`SAR`) | 在线自适应流绝不偷看 `batch["y"]`、仅更新受控归一化仿射参数 |
| **C-16** | `Gate-2 [v1.0]` | `GenerativeStage` (`Pipeline_06` + 可选 `ExplanationHook`) | 条件生成数据集（携带独立生成控制键 $c_{\mathrm{gen}}$ 与原始 `fs_hz`） | `M-C4` (`FiLM1D` / `CFM` 速度场网络，内部确定性 `.transpose(1,2)` 闭环) | `generative/flow_matching` | `F7: FLOW_MATCHING` $\leftrightarrow$ `MEAN_FLOW` | `[B, L, C_max]` 进出一致性（零猜轴）、条件 ODE 采样确定性复现与控制键/真值标签隔离 |

### 3.3 L1-Neg 非法五维配对 `Preflight` 100% 静态阻断真值表（12 类必拦负例）

以下 12 类非法五元组必须在 `phmfactory preflight` 阶段（0 GPU 开销、`< 50 ms`）100% 抛出结构化契约异常，**任何一条未被静态拦截或发生静默降级即判 CI 门禁失败**：

| 负例 ID | 违规五元组构造（注入的冲突维度） | 违反原则 | 静态拦截阶段与定位边界 | 期望报错诊断关键信息 |
| :--- | :--- | :--- | :--- | :--- |
| **N-01 幽灵状态透传 `**kwargs`** | `Pipeline_01 × DG Data × M-C1 (含 **kwargs 但无状态白名单) × DG Task (admitted_states=[fs_hz]) × CE` | `P1`, `P8` | `Preflight` 状态集合代数（$\mathcal{A} \not\subseteq \mathcal{R} \cup \mathcal{O}$） | `GhostStateError`: 模型未显式声明消费 `fs_hz`，拒绝向 `**kwargs` 静默丢弃 |
| **N-02 缺失模型必需物理状态** | `Pipeline_01 × IID Data × M-C3 (required_states={fs_hz}) × Default_task (admitted_states=[]) × CE` | `P1`, `P8` | `Preflight` 必需状态完备检查（$\mathcal{R} \not\subseteq \mathcal{A}$） | `MissingRequiredStateError`: 模型必需状态 `fs_hz` 未列入 `task.admitted_states` |
| **N-03 盲域泛化协议域身份泄漏** | `Pipeline_01 × DG Data × M-C3 × Blind DG Task (forbidden={domain_id}, admitted=[domain_id]) × CE` | `P1`, `P8`, `P9` | `Preflight` 协议黑名单交集检查（$\mathcal{A} \cap \mathcal{F}(\Pi) \neq \varnothing$） | `ProtocolLeakageError`: `domain_id` 属于盲域 `DG` 禁入集 |
| **N-04 监督标签非法塞入 `StateBundle`** | `Data Adapter` 或配置尝试注册 `admitted_states=[fault_label]` / `file_id` | `P9` | `StateOntology` & `Preflight` 保留禁入词拦截 | `ForbiddenTargetInStateError`: 监督标签与 `file_id` 严禁进入 `StateBundle` |
| **N-05 定通道模型混搭变通道 `CDDG` 数据** | `Pipeline_01 × CDDG 变通道 Data (C_A=2, C_B=6) × M-C1 (定通道 ResNet1D) × CDDG Task × CE` | `P1`, `P11` | `Preflight` / `Task` 变通道能力检查 | `VariableChannelMismatchError`: 定通道模型不支持带右侧补零的变通道批次 |
| **N-06 判别任务误配生成流匹配损失** | `Pipeline_01 × IID 分类 Data × M-C1 × Default_task (分类) × F7: FLOW_MATCHING` | `P1`, `P8` | `Preflight` `task_semantics` 语义族联锁 | `EstimandMismatchError`: `multiclass` 任务与 `vector_field_flow` 损失语义族不兼容 |
| **N-07 表征/域正则损失配对无 `features` 模型** | `Pipeline_01 × DG Data × M-C1 (provides_features=False) × DG Task × (CE + reg: MMD 或 F5: SUPCON)` | `P7`, `P8` | `Preflight` `ModelOutput` 槽位检查 | `MissingOutputSlotError`: 损失组件要求 `ModelOutput.features`，但所选模型仅输出 `pred` |
| **N-08 分类损失混搭回归评估指标** | `Pipeline_01 × IID Data × M-C1 × Default_task (metrics=[acc, rmse/mae]) × F1: CE` | `P1` | `Preflight` `validate_loss_metric_contract` | `ValueError`: 禁止在同一任务混用分类与回归估计量 |
| **N-09 波形重构损失配对标量分类头模型** | `Pipeline_01 × Pretrain Data × M-C1 (输出 [B, K] 2D 张量) × MaskedRecon Task × F6: SIGNAL_MASK_LOSS` | `P8`, `P11` | `Preflight` 输出秩匹配（2D vs 3D `[B, L, C_max]`） | `OutputRankMismatchError`: `waveform_recon` 要求 3D `[B, L, C_max]` 输出 |
| **N-10 未授权调用实验性 `Pipeline_03`** | `Pipeline_03 × MultiTask Data × M-C3 × Task × CE`（未显式开启 `--allow-experimental`） | `P1`, `P2` | `Preflight` `require_pipeline_access` | `PipelineMaturityError`: 实验性流水线默认锁死，防止误触未复核路径 |
| **N-11 调用已退役违规 `Pipeline_04` / `Pipeline_ID`** | `Pipeline_04` 或 `Pipeline_ID × 任意四维组件` | `P1`, `P5`, `P9` | `Preflight` 退役入口硬阻断 | `RetiredPipelineError`: 已退役入口，请改用 `SingleStage(eval_only=True)` 与标准 `default` 数据工厂 |
| **N-12 伪物理量纲注册或非训练集拟合缩放器** | 数据配置声明 `unit="unknown"`，或尝试在 `test` 划分调用 `StateScaler.fit` | `P10` | `StateOntology` / `OptionalStateScaler` 边界断言 | `InvalidPhysicalUnitError` / `DataLeakageError`: 拒绝伪单位与非源训练集统计拟合 |

## 4. 真实数据科学复核黄金锚点（L2 `baseline_valid` Golden Matrix）

L0/L1/L1-Neg 通过合成契约证明全架构“插头严丝合缝、梯度与掩码数学精确”，L2 则在真实工业振动数据集上证明完整实验协议的**端到端科学可复现性**（晋升 `protocol_status = baseline_valid` 的唯一依据）：

| 黄金锚点 ID | 里程碑门禁 | 完整五元组配置（`Pipeline × Data × Model × Task × Loss`） | 科学复核硬门槛（全部满足方可标 `baseline_valid`） |
| :--- | :--- | :--- | :--- |
| **L2-Anchor-1** | **`Gate-1 [v0.3.0 必过]`** | `Pipeline_01 × MFPT (20 MAT: 14 train / 6 test, 定通道无状态) × Baseline/GlobalAverageLinear × DG/classification × F1: CE` | 固定种子 `17, 18, 19`（`count=3`），6 个测试文件零泄漏，每次 `test` 精确恢复最佳 `ckpt`，`acc` 与 `macro-F1` 同独立脚本重算误差 `<= 1e-6`（解封 `v0.3.0` 发包，对齐 `G1`） |
| **L2-Anchor-2** | `Gate-2 [v0.3.1 / v1.0]` | `Pipeline_01 × CWRU / HUST23 跨工况数据 (带原始 SI fs_hz, shaft_rate_hz + 可选 StateScaler) × ISFM/M_01_ISFM (HSE+FiLM) × DG/classification × F1: CE` | 验证真实变采样率/变转速下“物理前端读原始 SI Hz + 神经调制读源训练 `scaler_stats`”端到端收敛，且通过 `state_only` 捷径审计探针 |
| **L2-Anchor-3** | `Gate-2 [v0.3.1 / v1.0]` | `Pipeline_01 × 跨系统联合数据集 (CWRU + MFPT 变通道 [B,L,C_max], 本地文件 vs phm_data IoTDB 双后端对比) × M_02_ISFM_heterogeneous_batch × CDDG/classification × (F1: CE + reg: CORAL)` | 验证跨系统变通道掩码与分数据集指标聚合，且 `phm_data` 后端与本地离线后端在同种子下指标一致、单轮吞吐退化 `<= 15%`（对齐 `G4`） |
| **L2-Anchor-4** | `Gate-2 [v1.0]` | `MultiStage (Pipeline_02 升级态) × 多库自监督预训练 → 目标设备 5-shot 微调 × M_01_ISFM × (Stage 1 SSL → Stage 2 FS) × (F5: INFONCE → F1: CE)` | 验证三阶段无截断自动交接、源训练集 `StateScaler` 冻结继承及微调相较随机初始化的正向迁移增益 |
| **L2-Anchor-5** | `Gate-2 [v1.0]` | `GenerativeStage (Pipeline_06) × 轴承故障条件波形集 (带独立 c_gen 与 fs_hz) × CFM 1D 速度场网络 × generative/flow_matching × F7: FLOW_MATCHING` | 验证 `[B, L, C_max]` 内部确定性转置无猜轴、固定种子 ODE 合成波形特征频率（BPFO/BPFI）谱包络保真度达标 |

## 5. 现行仓库落盘与 CI 接入执行清单

1. **修复两处现存阻碍点（立即可合入 `dev`）**：在 `src/task_factory/Components/loss.py` 中将 `MatchingLoss` 与 `Signal_mask_Loss` 统一修正为按配置参数返回实例化 `nn.Module`；在 `phmfactory/task_semantics.py` 中用 `F1`–`F7` 七大封闭语义族与 `required_slots` 替换 `"custom"` 分支。
2. **挂载分钟级 PR 必过门禁**：将配套的 `test_5d_modular_contracts.py` 放入 `test/test_5d_modular_contracts.py` 并写入 `.github/workflows/core-quality-gates.yml`——每次提交先跑 `< 2s` 的零 PyTorch `L1-Neg` 静态阻断与 `< 45s` 的 `L0 + L1 + T1–T6` 契约全交集，全部绿灯后再启动真实数据 `L2` 复验任务。
