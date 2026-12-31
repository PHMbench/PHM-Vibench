# PHM-Vibench 模块化配置装配、异构状态契约与全链路数据流工程规范

本文档定义 `PHM-Vibench` 面向通用工业时序建模的**全模块化配置驱动架构（Data $\times$ Model $\times$ Task $\times$ Loss 任意正交组合，不限定模型范式）**、异构工况状态契约及端到端数据流边界（对齐组织级宪章 `P1`–`P6` 与训练内核宪章 `P7`–`P11`）。全链路遵循单一核心公理：**声明实验严格等于执行实验，任何契约失配均在责任归属边界显式终止，零静默回退**。

## 1. 问题形式化与配置驱动的全模块化总则

### 1.1 实验五元组公理与四维正交工厂装配

任意一项由配置声明的工业故障预测与健康管理（PHM）实验形式化为五元组，并通过单一权威解析器 `analyze_config` 解析可见配置 $\mathcal{C}$ 自动分派实例化数据、模型、任务、损失与训练器组件：

$$
\mathcal{E} = \bigl(\mathcal{D},\, \Pi,\, f_{\theta},\, \mathcal{L},\, \widehat{R}\bigr), \qquad \mathcal{C} = (\texttt{data}, \texttt{model}, \texttt{task}, \texttt{trainer}) \mapsto \mathcal{F}_{\mathrm{data}} \times \mathcal{F}_{\mathrm{model}} \times \mathcal{F}_{\mathrm{task}} \times \mathcal{F}_{\mathrm{loss}}, \qquad \widehat{\mathcal{E}}_{\mathrm{exec}} \equiv \mathcal{E}_{\mathrm{req}} \tag{1}
$$

框架在设计上**完全不限定模型架构范式，且严禁强制继承框架私有模型基类（`P7`）**：无论是经典统计/浅层基线、`MLP`、`1D-CNN`、`RNN`、`Transformer`、神经算子（`Neural Operator`）、混合专家（`MoE`）、生成式扩散/流匹配模型（`DDPM` / `CFM` / `VAE`），还是多模态工业信号基础模型（`ISFM`），均作为平等的一等公民通过统一能力协议接入，并可与任意兼容的数据集划分、任务协议及损失函数自由组合。

为兼顾下游研究方法高度内聚与上游公共底座彻底解耦，新组件遵循两阶演进机制（`P5`, `P7`）：

1. **孵化期（下游独立仓库垂直包）**：在研方法以独立垂直包自包含组织专属采样器、网络结构、损失项与契约单测，仅通过窄注册接口（`@register_model`、`@register_task`、`@register_loss`、`@register_sampler`）单向挂载；上游四大工厂源码对下游课题保持零感知与零条件特判。
2. **晋升期（合入四大标准工厂）**：仅当通用组件通过端到端复核、防泄漏契约单测且在至少两个独立受维护场景中具备复用价值时，按职责拆解晋升至上游标准工厂目录。

### 1.2 核心符号与“标签归属边界”约定（Notation & Label Boundary）

- **监督评估目标 $\mathbf{Y}_b$ 必须严格位于顶层 `Batch` 元组 $\mathcal{B}_b$ 中，绝对不放入状态容器 $\mathcal{S}_b$（`P9`）**：诊断类别标签、剩余寿命（RUL）真值或异常标签属于待预测目标与评估真值，保留在 `Batch` 顶层由 `Task` 独占消费（计算 $\mathcal{L}_{\mathrm{task}}$ 与 $\widehat{R}$），从数据结构根源上隔绝模型前向传播误读标签的风险。
- **跨任务角色转换的两类受控例外**：① **自监督掩码状态预测（SSL）**：某物理状态键 $k \in \mathcal{S}_b$ 在配置中移出准入集（$k \notin \mathcal{A}$），由 `Task` 在白名单投影前从原始 $\mathcal{S}_b$ 提取作为辅助回归目标；② **类别条件生成或少样本 Support 上下文（`Pipeline_06` / Episodic `FS`）**：由专用采样器显式构造独立的条件键（如 $c_{\mathrm{gen}} \in \mathcal{S}_b^{\mathrm{cat}}$），与判别评估持有的测试真值 `batch["y"]` 严格物理分离。

| 符号 | 定义域 / 所属空间 | 物理与架构语义 | 代码契约映射 |
| :--- | :--- | :--- | :--- |
| $\mathcal{B}_b$ | $(\mathbf{X}_b, \mathbf{M}_b^{\mathrm{ch}}, \mathcal{S}_b, \mathbf{Y}_b, \boldsymbol{\eta}_b)$ | `DataLoader` 产出的完整批次元组（止步于 `Task` 层，不直接整包入模） | `batch` 顶层字典 |
| $\mathbf{X},\; \mathbf{M}^{\mathrm{ch}}$ | $\mathbb{R}^{B \times L \times C_{\max}} \times \{0, 1\}^{B \times C_{\max}}$ | 唯一权威 `[B, L, C_max]` 轴序主观测信号张量（末维右侧补零）与有效通道掩码（`P11`） | `batch["x"]`, `channel_mask` |
| $\mathbf{Y},\; \boldsymbol{\eta}$ | $\mathcal{Y}^{B} \times \mathcal{H}^{B}$ | 监督目标张量与样本溯源元数据（`file_id`, `dataset_id`, `group_id`），留守 `Task` | `batch["y"]`, `batch["meta"]` |
| $\mathcal{S}_b$ | $\mathcal{S}^{\mathrm{temp}} \times \mathcal{S}^{\mathrm{scal}} \times \mathcal{S}^{\mathrm{cat}} \times \mathcal{S}^{\mathrm{sem}}$ | 四槽位全局键名互斥异构工况/系统状态容器（不含判别真值标签，原始 SI 量纲只读保真） | `batch["state"]` (`StateBundle`) |
| $\mathcal{K}_{\mathrm{scale}}$ | $2^{\mathcal{K}_{\mathrm{scal}}}$ | 配置中显式挂载训练集缩放统计量的连续状态键子集（**默认为空集 $\varnothing$；不覆写原始 SI `values`，`P10`**） | `data.state_scaler` (可选) |
| $\mathcal{A},\; \mathcal{F}(\Pi)$ | $2^{\mathcal{K}}$ | 配置声明的准入状态键集与协议 $\Pi$ 严禁入模的黑名单集 | `task.admitted_states` |
| $\mathcal{R}(f_\theta),\; \mathcal{O}(f_\theta)$ | $2^{\mathcal{K}}$ | 模型显式声明的必需与可选状态白名单（**未声明一律保守默认 $\mathcal{R}=\mathcal{O}=\varnothing$，`P8`**） | `required_states`, `optional_states` |
| $(\hat{\mathbf{Y}},\, \mathbf{F},\, \{\mathcal{L}_{\mathrm{aux}}^{(r)}\}_{r=1}^{M})$ | 无状态输出空间 | 统一封装的主预测张量、可选中间表征与可选模型内生正则损失字典 | `ModelOutput` (不可变) |

## 2. 单向防泄漏数据流与只读 SI 量纲契约

1. **物理资产组互斥切分与分区内滑窗（`P9`）**：先按物理部件个体/独立采集记录组划定互不相交的 $\mathcal{G}_{\mathrm{tr}} \cap \mathcal{G}_{\mathrm{val}} \cap \mathcal{G}_{\mathrm{te}} = \varnothing$，再于各分区内独立滑窗。
2. **四槽位互斥不可变 `StateBundle` 与零 `NaN` 成批（`P10`）**：`temporal`、`scalars`、`categorical`、`semantic` 四槽键集全局互斥，缺失项一律填有限中性值 `0.0` / `0` 并置 `present_mask = False`。
3. **原始 SI 量纲只读保真与可选 `OptionalStateScaler`（`P10`）**：`ScalarState.values` 永远存储未缩放的原始国际单位制物理量（如 `Hz`、`RPM`、`N·m`），前端物理算子（如 $\Delta t_b = f_{s,b}^{-1}$）直读 `values`；启用可选 `StateScaler` 时仅在源训练集有效观测子集（$m_{i,k}=1$）拟合只读 `scaler_stats` 描述符，供神经网络 `Gather-Encode-Scatter` 编码器按需读取标准化视图 $\tilde{s}_{b,k}^{\mathrm{norm}}$。
4. **保守无状态默认与 `Preflight` 静态集合门禁（`P8`）**：启动前零 GPU 校验 $(\mathcal{A} \cap \mathcal{F}(\Pi) = \varnothing) \land (\mathcal{R} \subseteq \mathcal{A} \subseteq \mathcal{R} \cup \mathcal{O})$，杜绝经 `**kwargs` 静默丢弃幽灵状态。
