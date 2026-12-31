# Project Design Principles

- **Project**: `PHM-Vibench` / `PHMFactory` Training Engine Kernel (target path: `PHM-Vibench/PRINCIPLES.md`; merges and supersedes `PHM-Vibench/CORE.md`, inherits organization-wide `P1`–`P6` from `PHMbench/.github/PRINCIPLES.md`)
- **Last Updated**: 2026-12-31
- **Scope**: Foundational experiment-tuple axiom $\mathcal{E} = (\mathcal{D}, \Pi, f_\theta, \mathcal{L}, \widehat{R})$ (`requested experiment = executed experiment`, resolved through single config authority `phmfactory.config.analyze_config`) and intra-framework kernel trade-offs governing 4D configuration-driven orthogonal assembly (`Data × Model × Task × Loss`), conservative static preflight verification, asset-first split & task firewall isolation, raw SI physical-unit state immutability, and canonical `[B, L, C_max]` waveform layout. Numbered `P7`–`P11` for global ID uniqueness across `PHMbench`; on cross-repository packaging, release, or external MCP/CLI conflicts, Tier-1 `P1`–`P6` take constitutional precedence. Sync `AGENTS.md` and `tools/repo/check_release_readiness.py` (`C_docs`) to point here when retiring `CORE.md`.

---

## P7: 四维正交零基类装配与垂直孵化优先于框架继承强绑与公共工厂特判 (Model-Agnostic Orthogonal Assembly & Vertical Incubation Over Base-Class Coupling)

- **裁决规则 (Decision Rule)**: 当配置驱动的四维正交自由装配（`Data × Model × Task × Loss` 零私有基类强绑）及在研论文独立垂直包孵化与强制所有模型继承统一框架抽象基类或在公共工厂内植入论文专属条件分支的开发捷径冲突时，优先选择四维正交零基类装配与单向窄注册挂载的垂直包孵化，因为强制私有继承树会将原生 PyTorch `nn.Module` 与第三方生态模型锁死在样板适配层外，而单篇论文逻辑侵入公共工厂会瓦解任意组件交叉混搭的模块化契约。
- **适用边界与例外 (Boundary & Escape Hatch)**: 框架不限定任何模型范式——经典浅层模型、`MLP`、`1D-CNN`、`RNN`、`Transformer`、`Neural Operator`、`MoE`、生成式 `DDPM`/`CFM`/`VAE` 及多模态 `ISFM` 均作为平等一等公民接入；普通原生 `torch.nn.Module` 只需实现 `forward(x)` 或 `forward(x, channel_mask)`，其纯张量输出由 `Task` 无状态自动提升为不可变 `ModelOutput(pred, features, aux_losses)`（彻底废除 `return_feature=True` 元组变体与有状态的 `consume_auxiliary_losses()` 副作用方法），且 `Task` 按样本级 `dataset_id` 更新评估指标而不再锁死同批次单一数据集。在研论文方法必须在独立垂直目录自包含组织专属采样器、网络与损失并经 `@register_*` 单向挂载，上游四大工厂源码对具体论文名保持零感知；仅当组件通过端到端科学复核且拥有至少 **2 个跨论文受维护消费者**（对齐组织级 `P5`）时，方可升级人工审查拆解合入上游标准工厂。
- **反例警示 (Anti-Pattern)**: 要求接入外部 `timm` 骨干网或标准 `MLP` 时必须继承 `PHMBaseModel` 并重写字典输出，或者在公共 `Default_task`、`build_data` 中硬编码 `if paper_id == "p08":` 特判分支及混合 `Dataset_id` 直接报错锁死逻辑。

## P8: 保守无状态默认与启动前静态集合预检优先于动态签名猜测放行 (Conservative Stateless Default & Static Preflight Over Dynamic Signature Guessing)

- **裁决规则 (Decision Rule)**: 当未显式声明状态白名单时的保守无状态默认（$\mathcal{R}=\mathcal{O}=\varnothing$）及启动前 `Preflight` 零 GPU 静态集合代数硬校验与基于 `inspect.signature` 检测到 `state` 或 `**kwargs` 形参即自动放行任意状态键的便利性冲突时，优先选择保守无状态默认与 `Preflight` 键级静态硬拦截，因为向 `**kwargs` 或未实际读取该键的模型静默透传配置状态会制造“幽灵控制变量”，使实际执行实验偏离配置声明语义（违背组织级 `P1`）。
- **适用边界与例外 (Boundary & Escape Hatch)**: 纯波形与变通道无状态模型保持零状态属性样板（默认 `required_states = frozenset()`、`optional_states = frozenset()`）；任何需要消费 `StateBundle` 的状态感知模型必须在类属性或 `@register_model` 装饰器中显式声明精确消费的标准物理本体键集。`phmfactory preflight` 在不导入重型训练栈的前提下强制核验三项集合代数判据：防协议禁入泄漏（$\mathcal{A} \cap \mathcal{F}(\Pi) = \varnothing$）、模型必需状态完备（$\mathcal{R}(f_\theta) \subseteq \mathcal{A}$）及零幽灵状态（$\mathcal{A} \subseteq \mathcal{R}(f_\theta) \cup \mathcal{O}(f_\theta)$）。唯一受控例外为 `Task` 层执行自监督掩码状态预测（SSL）或反事实消融探针时，可在调用白名单投影算子 $\mathcal{P}_{\mathcal{A}}(\mathcal{S}_b)$ **之前**提取非准入状态键作为任务侧监督目标，严禁绕过 $\mathcal{P}_{\mathcal{A}}$ 流入 `model.forward`；扩展新的协议级豁免必须升级人工拍板。
- **反例警示 (Anti-Pattern)**: 检测到第三方模型签名含 `def forward(self, x, *args, **kwargs)` 或裸 `state=None` 形参便跳过 `required_states` / `optional_states` 键集比对，任由用户在 YAML 中误配的 `task.admitted_states: [fs_hz, load_nm]` 静默跑完全程而不被模型消费。

## P9: 物理资产组先切分与任务层标签身份防火墙优先于全局先滑窗及整包透传 (Asset-First Splitting & Task Label/ID Firewall Over Pre-Windowing & Raw Batch Pass-Through)

- **裁决规则 (Decision Rule)**: 当先按物理部件个体或独立采集记录组互斥划分 `train/val/test` 再于分区内独立滑窗并由 `Task` 防火墙彻底剥离监督真值 `batch["y"]` 及溯源身份 `file_id` 的严格隔离与全局先滑窗后随机切分或将整包 `batch` 透传给模型的编码省事冲突时，优先选择物理资产组先切分与 `Task` 标签身份防火墙硬剥离，因为重叠滑窗跨集散落及公开数据集 `file_id` 文件编号区间隐含的故障类别映射会制造隐蔽的数据泄漏与评估指标虚高。
- **适用边界与例外 (Boundary & Escape Hatch)**: 全部实验协议（`IID`、`DG`、`CDDG`、`FS`、`TTA`）均须保证物理组集合两两不交（$\mathcal{G}_{\mathrm{tr}} \cap \mathcal{G}_{\mathrm{val}} \cap \mathcal{G}_{\mathrm{te}} = \varnothing$），批次采样策略（域均衡、`N-way K-shot` Episode、有序自适应流）完全内聚于可插拔 `Sampler / BatchSampler`，不侵入 `Reader` 与 `Dataset`。监督目标 $\mathbf{Y}_b$ 与溯源元数据 $\boldsymbol{\eta}_b$（`file_id`、`dataset_id`、`group_id`）严格锚定于顶层 `Batch` 由 `Task` 独占计算主损失与分组指标，**严禁装入 `StateBundle`（$\mathcal{S}_b$）或传入模型内部反查全局 `metadata` 表**。受控例外仅限类别条件生成任务（`Pipeline_06`）或少样本 Episodic `Support` 上下文，须由专用采样器显式构造与待评测 `batch["y"]` 物理分离的生成控制条件键（如 $c_{\mathrm{gen}}$）；任何放宽物理个体互斥切分边界的基准协议必须升级人工拍板。
- **反例警示 (Anti-Pattern)**: 在 `Default_task.forward` 中将 `file_id` 直接传给 `M_01_ISFM` / `M_02_ISFM_Prompt` 并在模型内部调用 `resolve_batch_metadata(self.metadata, file_id)` 反查采样率，或先对整条振动长序列切出 50% 重叠窗口再按 `8:1:1` 随机打乱划分训练与测试集。

## P10: 原始国际单位制物理量纲只读保真与零梯度污染切片优先于原地覆盖缩放与 NaN 占位 (Raw SI Physical-Unit Immutability & Gather-Encode-Scatter Over In-Place Scaling & NaN Padding)

- **裁决规则 (Decision Rule)**: 当 `StateBundle` 连续状态值全链路锁定原始国际单位制（SI）物理量纲只读不变量并采用有限零填充配合 `Gather-Encode-Scatter` 有效切片编码与在 `DataFactory` 内原地将状态张量覆写为归一化无量纲值或用 `NaN` 填充缺失状态冲突时，优先选择原始 SI 物理量纲只读保真、有限零填充与 `Gather-Encode-Scatter` 切片隔离，因为原地覆写缩放会在 `Data × Model` 自由切换或“物理前端 + 神经调制后端”混合模型中把负 z-score 喂给确定性物理公式（如 $\Delta t = f_s^{-1}$、阶次重采样）引发物理失真或除零崩溃，而 IEEE-754 `0.0 * NaN = NaN` 与跨样本统计耦合会污染反向传播梯度。
- **适用边界与例外 (Boundary & Escape Hatch)**: `StateBundle` 四槽位（`temporal`、`scalars`、`categorical`、`semantic`）采用不可变 `@dataclass(frozen=True)` 与全局两两互斥的扁平键集，由 `StateOntology` 强制对齐真实 SI 量纲（拒绝 `"unknown"` / `"arbitrary"` 伪单位），异构 `Collate` 对缺失状态一律填有限中性值 `0.0` / `0` 并置 `present_mask = False`。`StateScaler` 严格作为**显式可选组件（默认关闭，$\mathcal{K}_{\mathrm{scale}} = \varnothing$）**：仅当配置启用时，严格在**源训练集有效观测子集（$i \in \mathcal{I}_{\mathrm{tr}} \land m_{i,k}=1$）**上无泄漏拟合 $(\mu_k, \sigma_k, g_k)$ 并作为只读 `scaler_stats` 描述符随 `ScalarState` 挂载，**绝不原地覆写 `values` 也不派生 `_scaled` 冗余双键**；前端物理算子直读原始 SI `values`，神经网络原子 `ScalarEncoder` 按需读取标准化视图，并严格仅对 $\tilde{m}_{b,k}=1$ 有效样本切片执行无跨样本耦合映射（禁用 `BatchNorm`）、对缺失位置散射可学习无条件先验 $\mathbf{e}_k^{\mathrm{miss}}$。任何向 `StateOntology` 增删标准物理量纲或启用非训练集先验统计量的改动必须升级人工拍板。
- **反例警示 (Anti-Pattern)**: 在共享数据配置开启 `StateScaler` 后直接把 `state.scalars["fs_hz"].values` 原地替换成均值归零的浮点数，导致切换到含 `E_01_HSE` 时间网格算子的模型时计算出负时间步；或在缺失工况槽位填入 `float("nan")` 后依赖下游注意力权重乘零掩盖。

## P11: 全链路 `[B, L, C_max]` 唯一权威轴序与模块内确定性转置优先于多轴并存及运行期维度猜轴 (Canonical `[B, L, C_max]` Layout & Deterministic Local Transpose Over Runtime Axis Guessing)

- **裁决规则 (Decision Rule)**: 当全链路公共边界锁定单一 `[B, L, C_max]`（批次 $\times$ 时间步 $\times$ 右补零最大通道）权威波形轴序与在公共数据流并存 `[B, L, C]` / `[B, C, L]` 双轴约定并靠比对静态 `in_channels` 运行期猜测转置的局部便利冲突时，优先选择全链路唯一 `[B, L, C_max]` 权威轴序与 1D 卷积模块内部出入口确定性转置闭环，因为保障存量 41 个注册模型及 `v0.3.0` 科学复核基线零回归迁移收益远大于省去卷积层局部一次显式转置，而基于形状数值的启发式猜轴在跨系统变通道补齐（动态 $C_{\max}$）或短序列（$L = C_{\max}$）下必然静默误判。
- **适用边界与例外 (Boundary & Escape Hatch)**: `Reader → Collate → Task → Model` 之间流转的主信号张量 $\mathbf{X}$ 唯一合法轴序为 `[B, L, C_max]`，配套有效通道掩码 $\mathbf{M}^{\mathrm{ch}}$ 恒为 `[B, C_max]`（原始观测窗口含 `NaN`/`Inf` 必须在通道补零前立即报错阻断；未声明 `channel_mask` 形参或 `accepts_variable_channels=True` 的定通道模型遇到含补零批次必须由 `Task` 显式抛错拦截）。内部采用 `[B, C, L]` 运算的 1D 卷积、频域滤波或生成式子模块（如 `FiLM1D`、`GenerativeTask` 卷积核）必须在自身模块入口执行无条件确定性 `.transpose(1, 2)` 并在模块出口还原为 `[B, L, C_max]`，全仓严禁任何比对 `.shape` 维度大小的猜轴分支。唯一例外为 `StateBundle.temporal` 槽位承载的不等间隔事件时间戳序列 `timestamps: [B, L_s]`（无通道轴）及保留原生采样率的状态子序列；若未来主版本规划全仓破坏性轴序调整，必须升级人工拍板并伴随主版本号递增。
- **反例警示 (Anti-Pattern)**: 在 `GenerativeTask._to_ncl` 中保留 `if x.shape[-1] == self.in_channels:` 动态猜轴代码，或在跨系统变通道补零后将未按 `channel_mask` 修正有效分母的特征张量直接送入全局通道均值池化层。

---

## Changelog

| Date | Principle ID | Change Summary | Trigger / Incident |
| :--- | :--- | :--- | :--- |
| 2026-12-31 | P7–P11 | Merge `PHM-Vibench/CORE.md` experiment-tuple axioms with 5 falsifiable intra-framework kernel principles (`Data × Model × Task × Loss` zero-base-class modularity, conservative static preflight, asset-first split & `Task` label/ID firewall, immutable raw SI physical units with read-only optional `scaler_stats`, and canonical `[B, L, C_max]` waveform layout) | Option C (C2 merge strategy) kernel architecture deep-dive & `StateBundle` dataflow formalization |
