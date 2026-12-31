# PHMFactory 模块化配置装配、异构状态代数与全链路数据流形式化规范

本文档将 `PHM-Vibench`（`PHMFactory`）面向多论文方法孵化与通用工业时序建模的**全模块化配置驱动架构（Data $\times$ Model $\times$ Task $\times$ Loss 任意正交组合，不限定模型范式）**、异构工况状态契约及端到端数学形式化体系整理为标准论文方法稿（对齐组织级宪章 `P1`–`P6` 与训练内核宪章 `P7`–`P11`）。全链路遵循单一核心公理：**声明实验严格等于执行实验，任何契约失配均在责任归属边界显式终止，零静默回退**。

## 1. 问题形式化与配置驱动的全模块化总则

### 1.1 实验五元组公理与四维正交工厂装配

任意一项由配置声明的工业故障预测与健康管理（PHM）实验形式化为五元组，并通过单一权威解析器 `analyze_config` 解析可见配置 $\mathcal{C}$ 自动分派实例化数据、模型、任务、损失与训练器组件：

$$
\mathcal{E} = \bigl(\mathcal{D},\, \Pi,\, f_{\theta},\, \mathcal{L},\, \widehat{R}\bigr), \qquad \mathcal{C} = (\texttt{data}, \texttt{model}, \texttt{task}, \texttt{trainer}) \mapsto \mathcal{F}_{\mathrm{data}} \times \mathcal{F}_{\mathrm{model}} \times \mathcal{F}_{\mathrm{task}} \times \mathcal{F}_{\mathrm{loss}}, \qquad \widehat{\mathcal{E}}_{\mathrm{exec}} \equiv \mathcal{E}_{\mathrm{req}} \tag{1}
$$

框架在设计上**完全不限定模型架构范式，且严禁强制继承框架私有模型基类（`P7`）**：无论是经典统计/浅层基线、`MLP`、`1D-CNN`、`RNN`、`Transformer`、神经算子（`Neural Operator`）、混合专家（`MoE`）、生成式扩散/流匹配模型（`DDPM` / `CFM` / `VAE`），还是多模态工业信号基础模型（`ISFM`），均作为平等的一等公民通过统一能力协议接入，并可与任意兼容的数据集划分、任务协议及损失函数自由组合。

为兼顾**单篇论文方法高度内聚**与**上游公共底座彻底解耦**，新方法模块遵循两阶演进机制（`P5`, `P7`）：

1. **孵化期（垂直高内聚方法包）**：每篇在研论文或复合新算法以独立垂直模块包自包含组织其专属采样器、网络结构、损失项、示例 YAML 与契约单测，仅通过窄注册接口（`@register_model`、`@register_task`、`@register_loss`、`@register_sampler`）单向挂载；上游四大工厂源码对具体论文名保持零感知与零条件特判。
2. **晋升期（合入四大标准工厂）**：仅当组件通过端到端科学复核、防泄漏契约单测且在至少两个独立受维护场景中具备跨论文复用价值时，按职责拆解晋升至上游标准工厂目录。

### 1.2 核心数学符号与“标签归属边界”约定（Notation & Label Boundary）

**关于监督标签 $\mathbf{Y}_b$ 位于 `Batch` 还是 $\mathcal{S}_b$ 的核心边界裁决（`P9`）**：
- **监督评估目标 $\mathbf{Y}_b$ 必须严格位于顶层 `Batch` 元组 $\mathcal{B}_b$ 中，绝对不放入状态容器 $\mathcal{S}_b$**：诊断类别标签、剩余寿命（RUL）真值或异常标签属于待预测目标与评估真值，保留在 `Batch` 顶层由 `Task` 独占消费（计算 $\mathcal{L}_{\mathrm{task}}$ 与 $\widehat{R}$），从数据结构根源上隔绝模型前向传播误读标签的风险。
- **跨任务角色转换的两类受控例外**：① **自监督掩码状态预测（SSL）**：某物理状态键 $k \in \mathcal{S}_b$（如转速）在配置中移出准入集（$k \notin \mathcal{A}$），由 `Task` 在白名单投影前从原始 $\mathcal{S}_b$ 提取作为辅助回归目标，模型输入侧依然看不到该键；② **类别条件生成或少样本 Support 上下文（`Pipeline_06` / Episodic `FS`）**：仅当任务协议本身以目标工况/类别作为生成控制条件（或少样本 Support 集示例对）时，由专用采样器显式构造独立的条件键（如 $c_{\mathrm{gen}} \in \mathcal{S}_b^{\mathrm{cat}}$），与判别评估持有的测试真值 `batch["y"]` 严格物理分离。

| 数学符号 | 定义域 / 所属空间 | 物理与架构语义 | 代码契约映射 |
| :--- | :--- | :--- | :--- |
| $\mathcal{B}_b$ | $(\mathbf{X}_b, \mathbf{M}_b^{\mathrm{ch}}, \mathcal{S}_b, \mathbf{Y}_b, \boldsymbol{\eta}_b)$ | `DataLoader` 产出的完整批次元组（止步于 `Task` 层，不直接整包入模） | `batch` 顶层字典 |
| $\mathbf{X},\; \mathbf{M}^{\mathrm{ch}}$ | $\mathbb{R}^{B \times L \times C_{\max}} \times \{0, 1\}^{B \times C_{\max}}$ | 唯一权威 `[B, L, C_max]` 轴序主观测信号张量（末维右侧补零）与有效通道掩码（`P11`） | `batch["x"]`, `channel_mask` |
| $\mathbf{Y},\; \boldsymbol{\eta}$ | $\mathcal{Y}^{B} \times \mathcal{H}^{B}$ | 监督目标张量（分类/回归真值）与样本溯源元数据（`file_id`, `dataset_id`, `group_id`），留守 `Task` | `batch["y"]`, `batch["meta"]` |
| $\mathcal{S}_b$ | $\mathcal{S}^{\mathrm{temp}} \times \mathcal{S}^{\mathrm{scal}} \times \mathcal{S}^{\mathrm{cat}} \times \mathcal{S}^{\mathrm{sem}}$ | 样本 $b$ 的四槽位全局键名互斥异构工况/系统状态容器（不含判别真值标签，原始 SI 量纲只读保真） | `batch["state"]` (`StateBundle`) |
| $m_{b,k},\; \tilde{m}_{b,k}$ | $\{0, 1\}$ | 状态键 $k$ 在样本 $b$ 上的原始观测指示符与叠加随机失活后的有效掩码 | `present_mask` |
| $\mathcal{K}_{\mathrm{scale}}$ | $2^{\mathcal{K}_{\mathrm{scal}}}$ | 配置中显式挂载训练集缩放统计量的连续状态键子集（**默认为空集 $\varnothing$；不覆写原始 SI `values`，`P10`**） | `data.state_scaler` (可选) |
| $\mathcal{A},\; \mathcal{F}(\Pi)$ | $2^{\mathcal{K}}$ | 实验配置声明的准入状态键集与协议 $\Pi$ 严禁入模的黑名单集 | `task.admitted_states` |
| $\mathcal{R}(f_\theta),\; \mathcal{O}(f_\theta)$ | $2^{\mathcal{K}}$ | 模型 $f_\theta$ 显式声明的必需与可选状态白名单（**未声明一律保守默认 $\mathcal{R}=\mathcal{O}=\varnothing$，`P8`**） | `required_states`, `optional_states` |
| $\mathcal{P}_{\mathcal{A}}(\mathcal{S}_b)$ | $\mathcal{S} \to \mathcal{S}\rvert_{\mathcal{A}}$ | 任务边界白名单正交投影算子（仅保留 $k \in \mathcal{A}$ 的状态子集） | `state.project(admitted_states)` |
| $(\hat{\mathbf{Y}},\, \mathbf{F},\, \{\mathcal{L}_{\mathrm{aux}}^{(r)}\}_{r=1}^{M})$ | 无状态输出空间 | 任意模型统一封装的主预测张量、可选中间表征与可选模型内生正则损失字典 | `ModelOutput` (不可变) |

### 1.3 解除三处历史耦合以释放任意组件组合自由度

| 历史耦合痛点 | 阻碍模块化组合的原因 | 解耦后的通用契约 |
| :--- | :--- | :--- |
| 模型接收 `file_id` 反查全局 `metadata` 表 | 模型强绑定特定数据集表格结构，且文件序号常编码故障类别造成捷径泄漏 | 物理量在 `DataFactory` 装入 $\mathcal{S}_b$，$\boldsymbol{\eta}_b$（含 `file_id`）严格止步于 `Task` 评估器（`P9`） |
| `[B, L, C]` / `[B, C, L]` 混用并靠固定 `in_channels` 启发式猜轴 | 不同模型族串接或变通道混拼时猜轴失效，限制模型自由替换 | 全链路锁定唯一权威 `[B, L, C_max]` 与显式 $\mathbf{M}^{\mathrm{ch}}$，1D 卷积子模块在自身出入口执行确定性 `.transpose(1, 2)` 闭环（`P11`） |
| 同批锁死单一 `Dataset_id`；靠 `return_feature` 切元组及有状态方法取辅助 Loss | `Task` 需针对特定模型写元组类型判断与特殊分支，无法任意混搭 `Model` 与 `Loss` | 模型无状态返回 `ModelOutput`（纯张量输出自动提升封装）；`Task` 按样本级 `dataset_id` 更新指标（`P7`） |

## 2. 四阶无回流数据流：`Setting` $\to$ `SplitPlan` $\to$ `Optional Scaler` $\to$ `DataLoader`

`Data Factory` 彻底剥离对模型类型与损失函数的感知，按配置驱动四个正交阶段单向流转：

```mermaid
flowchart LR
  S1["1. SplitPlan (物理个体互斥切分)"] --> S2["2. Reader & Ontology (SI量纲对齐与四槽封装)"]
  S2 --> S3["3. Optional StateScaler (仅挂载源训练统计矩，不覆写原SI值)"]
  S3 --> S4["4. Collate & Sampler ([B,L,C_max]零NaN成批)"]
  S4 --> S5["5. Preflight (保守默认与静态集合代数门禁)"]
  S5 --> S6["6. Task Firewall (剥离Y/ID与白名单分派)"]
  S6 --> S7["7. Pluggable Model (零基类无状态/变通道/状态感知任意模型)"]
  S7 --> S8["8. Pluggable Loss & Estimator (配置驱动损失与分组评估)"]
```

### 2.1 物理资产组互斥划分与分区内滑窗（`Setting & SplitPlan`）

设记录 $i$ 所属的物理部件个体（或独立采集记录组）为 $g(i)$。无论实验设定 $\Pi$ 为标准独立同分布、跨工况域泛化（`DG`）、跨系统迁移（`CDDG`）、少样本（`FS`）还是测试时自适应（`TTA`），切分器必须**先按物理组完成互不相交的 `train/val/test` 总体划界，再于各分区内独立滑窗（`P9`）**：

$$
\mathcal{G}_{u} \cap \mathcal{G}_{v} = \varnothing \quad (\forall\, u \neq v \in \{\mathrm{tr}, \mathrm{val}, \mathrm{te}\}), \qquad \mathcal{W}_{u} = \bigl\{(i,\, t_0,\, t_0 + L) \;\big|\; g(i) \in \mathcal{G}_{u}\bigr\} \tag{2}
$$

批次采样逻辑（常规 mini-batch、域均衡、`N-way K-shot` Episode、有序 `TTA` 流）完全内聚于可插拔 `Sampler / BatchSampler`，不侵入 `Reader` 与 `Dataset`。

### 2.2 四槽位全局互斥异构状态空间（`StateBundle`）

样本伴随的异构工况与系统状态统一封装进键集两两互斥的四槽位不可变容器：

$$
\mathcal{S}_b = \bigl(\mathcal{S}_b^{\mathrm{temp}},\, \mathcal{S}_b^{\mathrm{scal}},\, \mathcal{S}_b^{\mathrm{cat}},\, \mathcal{S}_b^{\mathrm{sem}}\bigr), \qquad \mathcal{K}_{u} \cap \mathcal{K}_{v} = \varnothing \quad (\forall\, u \neq v \in \{\mathrm{temp}, \mathrm{scal}, \mathrm{cat}, \mathrm{sem}\}) \tag{3}
$$

- $\mathcal{S}^{\mathrm{temp}}$：承载不同采样率的同步连续状态流（保留原生采样率 $f_{s,b,k}$）及稀疏脉冲事件流（如键相过零相对时间戳 $\boldsymbol{\tau}_{b,k} \in \mathbb{R}^{L_k}$）。
- $\mathcal{S}^{\mathrm{scal}}$：承载窗口级原始 SI 物理连续量（采集率 $f_s$ [Hz]、额定转速 $\omega_{\mathrm{nom}}$ [RPM]、负载 $\tau_{\mathrm{load}}$ [N·m]、轴承阶次向量 $\mathbf{o}_{\mathrm{brg}}$ 等）。
- $\mathcal{S}^{\mathrm{cat}}$：承载样本级离散设备类别及逐通道传感器模态/节点编码 $\mathbf{c}_b^{\mathrm{mod}} \in \mathbb{Z}_{\ge 0}^{C_{\max}}$。
- $\mathcal{S}^{\mathrm{sem}}$：承载测点与工况的结构化键值或自然语言描述。

### 2.3 原始 SI 量纲只读保真、可选 `StateScaler` 描述符与 `[B, L, C_max]` 成批（`P10`, `P11`）

**原始 SI 物理量纲为 `StateBundle` 不可破坏的只读不变量，且 `StateScaler` 为显式可选组件（默认 $\mathcal{K}_{\mathrm{scale}} = \varnothing$）**：
1. `ScalarState.values` 全链路永远存储经缺失掩码归零后的原始国际单位制物理量 $s_{b,k}^{\mathrm{raw}} = m_{b,k} s_{b,k}$（严禁填 `NaN` 或原地覆写为 z-score），保证前端确定性物理算子（如 `E_01_HSE` 时间步网格 $\Delta t_b = f_{s,b}^{-1}$、角域阶次重采样）在任意 `Data × Model` 组合下始终读取真实物理单位。
2. 当配置显式启用可选 `StateScaler`（$k \in \mathcal{K}_{\mathrm{scale}}$）时，`DataFactory` 严格**仅在源训练集有效观测子集（$i \in \mathcal{I}_{\mathrm{tr}} \land m_{i,k}=1$）**上无泄漏拟合统计矩 $(\mu_k, \sigma_k)$ 并作为只读描述符挂载于该状态条目；神经网络原子状态编码器按需调用标准化视图 $\tilde{s}_{b,k}^{\mathrm{norm}}$，从而让同一批次内的物理前端与神经调制后端安全共享同一状态键而无需派生双键：

$$
s_{b,k}^{\mathrm{raw}} = m_{b,k}\, s_{b,k}, \qquad \tilde{s}_{b,k}^{\mathrm{norm}} = \begin{cases} s_{b,k}^{\mathrm{raw}}, & k \notin \mathcal{K}_{\mathrm{scale}}, \\[6pt] m_{b,k}\,\dfrac{g_k(s_{b,k}) - \mu_k}{\sigma_k}, & k \in \mathcal{K}_{\mathrm{scale}}, \;\; \mu_k = \dfrac{\sum_{i \in \mathcal{I}_{\mathrm{tr}}} m_{i,k} g_k(s_{i,k})}{\sum_{i \in \mathcal{I}_{\mathrm{tr}}} m_{i,k}} \end{cases} \tag{4}
$$

对于变通道（$C_b \le C_{\max}$）跨系统批次，主信号严格锁定 `[B, L, C_max]` 权威轴序，沿末维通道轴右侧补零并生成通道掩码（显式传感器图的有效边掩码由其布尔外积直接导出）：

$$
\mathbf{X} \in \mathbb{R}^{B \times L \times C_{\max}}, \qquad M_{b,c}^{\mathrm{ch}} = \mathbb{I}(c \le C_b), \qquad M_{b,i,j}^{\mathrm{edge}} = M_{b,i}^{\mathrm{ch}} \wedge M_{b,j}^{\mathrm{ch}} \tag{5}
$$

## 3. 静态兼容性门禁与模型无关的 `Task` 自适应分派

### 3.1 保守无状态默认与零 GPU 开销 `Preflight` 静态集合代数判据（`P8`）

任意原生 `nn.Module` 无需继承私有基类：未显式声明 `required_states` / `optional_states` 属性的模型**一律保守判定为纯波形无状态模型（$\mathcal{R}(f_\theta) = \varnothing, \mathcal{O}(f_\theta) = \varnothing$）**，即使其 `forward` 含 `**kwargs` 或裸 `state` 形参也绝不自动放行状态透传。在启动前 `preflight` 阶段，直接校验配置准入集 $\mathcal{A}$ 与协议禁入集 $\mathcal{F}(\Pi)$、模型显式白名单集之间的兼容性：

$$
\underbrace{\mathcal{A} \cap \mathcal{F}(\Pi) = \varnothing}_{\text{防标签与域泄漏}} \;\wedge\; \underbrace{\mathcal{R}(f_{\theta}) \subseteq \mathcal{A}}_{\text{模型必需状态完备}} \;\wedge\; \underbrace{\mathcal{A} \subseteq \mathcal{R}(f_{\theta}) \cup \mathcal{O}(f_{\theta})}_{\text{零幽灵状态（防误配静默丢弃）}} \tag{6}
$$

### 3.2 任务边界剥离与三档自适应模型分派契约

批次元组 $\mathcal{B}_b = (\mathbf{X}_b, \mathbf{M}_b^{\mathrm{ch}}, \mathcal{S}_b, \mathbf{Y}_b, \boldsymbol{\eta}_b)$ 到达 `Task` 后，防火墙算子剥离监督真值 $\mathbf{Y}_b$ 与身份 $\boldsymbol{\eta}_b$，执行白名单投影 $\mathcal{P}_{\mathcal{A}}(\mathcal{S}_b)$，并根据模型显式能力声明自动路由，**不对模型内部结构施加任何限制**：

$$
\mathcal{P}_{\mathcal{A}}(\mathcal{S}_b) = \bigl\{k \mapsto \mathcal{S}_{b,k} \;\big|\; k \in \mathcal{A}\bigr\}, \qquad \hat{\mathcal{O}}_b = \begin{cases} \mathrm{Wrap}\bigl(f_{\theta}(\mathbf{X}_b)\bigr), & \text{纯波形模型 } (\mathcal{R} \cup \mathcal{O} = \varnothing,\; \mathbf{M}_b^{\mathrm{ch}}=\mathbf{1}), \\[4pt] \mathrm{Wrap}\bigl(f_{\theta}(\mathbf{X}_b,\, \mathbf{M}_b^{\mathrm{ch}})\bigr), & \text{变通道无状态模型 } (\mathcal{R} \cup \mathcal{O} = \varnothing), \\[4pt] f_{\theta}\bigl(\mathbf{X}_b,\, \mathbf{M}_b^{\mathrm{ch}},\, \mathcal{P}_{\mathcal{A}}(\mathcal{S}_b)\bigr), & \text{显式状态感知模型 } (\mathcal{R} \cup \mathcal{O} \neq \varnothing) \end{cases} \tag{7}
$$

其中 $\mathrm{Wrap}(\cdot)$ 将单一张量返回值透明提升为标准 `ModelOutput(pred=...)`，使仓库内全部存量 `[B, L, C]` 模型与新型基础模型在同一套 `Task` 下无缝切换。

## 4. 可组合状态算子库（供状态感知模型按需选配）

对于需要融合异构状态 $\mathcal{P}_{\mathcal{A}}(\mathcal{S}_b)$ 的模型，框架提供解耦的原子算子组件供不同模型家族自由拼装，而非绑定单一骨干网络：

### 4.1 `Gather-Encode-Scatter` 零梯度污染状态编码器（`P10`）

处理跨数据集部分缺失状态（$m_{b,k} \in \{0,1\}$）时，原子 `ScalarEncoder` 从状态条目读取标准化视图 $\tilde{\mathbf{s}}_{b,k}^{\mathrm{norm}}$（若挂载了 `scaler_stats` 则按式 (4) 归一化，否则读取原始值），并采用切片-编码-散射算子避免缺失行占位值污染统计矩或在反向传播中引入耦合梯度（配合可选训练期 `State Dropout` 学习无条件缺失先验 $\mathbf{e}_k^{\mathrm{miss}} \in \mathbb{R}^d$）：

$$
\tilde{m}_{b,k} = m_{b,k}\xi_{b,k}, \;\; \xi_{b,k} \sim \mathrm{Bernoulli}(1 - p_{\mathrm{drop}}), \qquad \mathbf{z}_{b,k} = \begin{cases} \phi_k\bigl(\tilde{\mathbf{s}}_{b,k}^{\mathrm{norm}};\, \theta_k\bigr), & \tilde{m}_{b,k} = 1, \\[4pt] \mathbf{e}_k^{\mathrm{miss}}, & \tilde{m}_{b,k} = 0 \end{cases} \tag{8}
$$

其中单样本非线性映射 $\phi_k$ 不含跨样本统计耦合（如 `Linear + SiLU + LayerNorm`，严禁 `BatchNorm`）。记有效观测子集 $\mathcal{M}_k = \{b \mid \tilde{m}_{b,k}=1\}$，编码器参数与缺失先验嵌入的反向梯度严格正交隔离：

$$
\nabla_{\theta_k}\mathcal{L} = \sum_{b \in \mathcal{M}_k} \mathbf{J}_{\theta_k}^{\top}(\tilde{\mathbf{s}}_{b,k}^{\mathrm{norm}})\,\nabla_{\mathbf{z}_{b,k}}\mathcal{L}, \qquad \nabla_{\mathbf{e}_k^{\mathrm{miss}}}\mathcal{L} = \sum_{b \notin \mathcal{M}_k} \nabla_{\mathbf{z}_{b,k}}\mathcal{L}, \qquad \frac{\partial \mathbf{z}_{b,k}}{\partial \tilde{\mathbf{s}}_{b^{\prime},k}^{\mathrm{norm}}} = \mathbf{0} \;\; (\forall\, b^{\prime} \notin \mathcal{M}_k) \tag{9}
$$

### 4.2 四种可选正交物理注入插件

不同架构家族（`CNN`、`MLP`、`Neural Operator`、`Transformer`、生成网络）可按自身归纳偏置任选一种或多种正交注入插件：

$$
\Delta t_b = \bigl(s_{b, f_s}^{\mathrm{raw}}\bigr)^{-1}, \qquad A_{b,c,c^{\prime}} = \frac{\mathbf{q}_{b,c}^{\top}\mathbf{k}_{b,c^{\prime}}}{\sqrt{d}} + \log M_{b,c^{\prime}}^{\mathrm{ch}}, \qquad \mathbf{H}_b^{(\ell+1)} = (\mathbf{1} + \boldsymbol{\gamma}_b) \odot \mathcal{N}\bigl(\mathbf{H}_b^{(\ell)}\bigr) + \boldsymbol{\beta}_b \tag{10}
$$

1. **前端物理重采样/频带算子**（适用于任意骨干网前端）：直读未缩放的原始 SI `values`（$s_{b, f_s}^{\mathrm{raw}}$、键相脉冲 $\boldsymbol{\tau}_{\mathrm{kp}}$ 或轴承阶次 $\mathbf{o}_{\mathrm{brg}}$）执行采样周期网格生成、角域等角度重采样或包络滤波，完全不受同一批次是否挂载 `StateScaler` 影响。
2. **通道角色嵌入与通道掩码屏蔽**（适用于多传感器卷积、池化或注意力模型）：叠加传感器模态编码，并用 $M_{b,c}^{\mathrm{ch}}$ 屏蔽补零通道的池化分母或注意力权重（$\log 0 = -\infty$）。
3. **零初始化仿射特征调制（`FiLM / AdaLN-Zero`）**（适用于 `ResNet`、`TCN`、`UNet`、`DiT`、`MLP` 等任意层，1D 卷积层内部自行执行确定性 `.transpose(1, 2)` 闭环）：末端投影零初始化保证加载无状态预训练权重热启动时第 0 步恒等（$\boldsymbol{\gamma}_b = \boldsymbol{\beta}_b = \mathbf{0}$）。
4. **原生采样率多模态上下文融合**（适用于序列或交叉注意力架构）：将多采样率序列 $\mathcal{S}^{\mathrm{temp}}$ 携带相对物理时间编码直接作为上下文输入，免除高频重采样开销。

## 5. 模块化任务损失、优化器装配与因果控制探针（`Task` $\times$ `Loss` $\times$ `Optimizer`）

### 5.1 配置驱动的可插拔损失与跨库物理组等权估计量

主任务损失函数 $\mathcal{L}_{\mathrm{task}}$ 由配置键 `task.loss` 从损失注册表独立选取（如分类交叉熵 `CE` / `Focal`、寿命回归 `MSE` / `MAE` / `GaussianNLL`、对比预训练 `InfoNCE`、条件流匹配 `CFM` 或变分下界 `ELBO`），与模型返回的 `ModelOutput` 解耦组合；若模型（如 `MoE` 或变分编码器）在 `aux_losses` 中返回内生正则项，则由 `Task` 按配置权重 $\lambda_r$ 纯函数求和：

$$
\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{task}}\bigl(\hat{\mathbf{Y}},\, \mathbf{Y}\bigr) + \sum_{r=1}^{M} \lambda_r \mathcal{L}_{\mathrm{aux}}^{(r)}, \qquad \widehat{R}_{d} = \frac{1}{|\mathcal{G}_{\mathrm{te}, d}|} \sum_{g \in \mathcal{G}_{\mathrm{te}, d}} \frac{1}{|\mathcal{I}_{g}|} \sum_{i \in \mathcal{I}_{g}} \ell_{\mathrm{eval}}\bigl(\hat{\mathbf{y}}_i,\, \mathbf{y}_i\bigr) \tag{11}
$$

优化器与学习率调度器同样通过 `task.optimizer` / `task.scheduler` 模块化装配，支持按模块角色声明参数组（例如骨干网络冻结或低学习率微调、任务头独立学习率，以及自动将 `missing_token` 与归一化偏置划入 `weight_decay = 0` 组）。

### 5.2 数据集捷径审计与反事实因果探针

对任意选配了状态输入的模型，任务层统一支持两项无需修改模型代码的控制探针：

$$
\hat{\mathbf{y}}_b^{\mathrm{so}} = f_{\theta}\bigl(\mathbf{0},\, \mathbf{M}_b^{\mathrm{ch}},\, \mathcal{P}_{\mathcal{A}}(\mathcal{S}_b)\bigr), \qquad \Delta_{\mathrm{CF}}(k;\, b) = D_{\mathrm{KL}}\!\Bigl(p_{\theta}\bigl(\mathbf{y} \mid \mathbf{X}_b, \mathcal{P}_{\mathcal{A}}(\mathcal{S}_b)\bigr) \;\Big\|\; p_{\theta}\bigl(\mathbf{y} \mid \mathbf{X}_b, \mathcal{P}_{\mathcal{A} \setminus \{k\}}(\mathcal{S}_b)\bigr)\Bigr) \tag{12}
$$

## 6. 通用协议参考实现与六项反脆弱不变性命题

### 6.1 模型无关的自适应边界分派与只读 SI 量纲可选缩放骨架

```python
from __future__ import annotations
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping
import inspect
import torch
import torch.nn as nn

@dataclass(frozen=True)
class ScalerStats:
    """Read-only train-split normalization descriptor (never overwrites raw SI values)."""
    mean: torch.Tensor
    std: torch.Tensor

@dataclass(frozen=True)
class ScalarState:
    values: torch.Tensor                   # [B] or [B, D_k] ALWAYS raw SI physical units (missing -> 0.0, never NaN)
    present_mask: torch.Tensor             # [B] torch.bool
    scaler_stats: ScalerStats | None = None

    def normalized_values(self) -> torch.Tensor:
        """On-demand normalized view for neural encoders; physics operators read .values directly."""
        if self.scaler_stats is None:
            return self.values
        mask = self.present_mask.unsqueeze(-1) if self.values.ndim > 1 else self.present_mask
        mean = self.scaler_stats.mean.to(self.values.device)
        std = self.scaler_stats.std.to(self.values.device)
        return torch.where(mask, (self.values - mean) / std, torch.zeros_like(self.values))

@dataclass(frozen=True)
class TemporalState:
    values: torch.Tensor                    # [B, L_s, C_s] at native sampling rate
    mask: torch.Tensor                      # [B, L_s] torch.bool
    present_mask: torch.Tensor              # [B] torch.bool
    fs: torch.Tensor | None = None
    timestamps: torch.Tensor | None = None  # [B, L_s] sparse event relative timestamps (s)

@dataclass(frozen=True)
class CategoricalState:
    ids: torch.Tensor           # [B] or [B, C_max] int64
    present_mask: torch.Tensor  # [B] or [B, C_max] torch.bool

@dataclass(frozen=True)
class SemanticState:
    payloads: tuple[Any, ...]
    present_mask: torch.Tensor  # [B] torch.bool

@dataclass(frozen=True)
class StateBundle:
    """Four-slot immutable state container (never holds discriminative label y or file_id)."""
    batch_size: int
    temporal: Mapping[str, TemporalState] = field(default_factory=dict)
    scalars: Mapping[str, ScalarState] = field(default_factory=dict)
    categorical: Mapping[str, CategoricalState] = field(default_factory=dict)
    semantic: Mapping[str, SemanticState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        seen: dict[str, str] = {}
        for slot in ("temporal", "scalars", "categorical", "semantic"):
            mapping = dict(getattr(self, slot))
            for k in mapping:
                if k in seen:
                    raise ValueError(f"Duplicate state key {k!r} across {seen[k]} and {slot}")
                seen[k] = slot
            object.__setattr__(self, slot, MappingProxyType(mapping))

    def get_present_mask(self, key: str) -> torch.Tensor | None:
        for slot in (self.temporal, self.scalars, self.categorical, self.semantic):
            if key in slot:
                return slot[key].present_mask
        return None

    def project(self, admitted_states: tuple[str, ...]) -> StateBundle:
        allow = frozenset(admitted_states)
        return StateBundle(
            batch_size=self.batch_size,
            temporal={k: v for k, v in self.temporal.items() if k in allow},
            scalars={k: v for k, v in self.scalars.items() if k in allow},
            categorical={k: v for k, v in self.categorical.items() if k in allow},
            semantic={k: v for k, v in self.semantic.items() if k in allow},
        )

class OptionalStateScaler:
    """Opt-in train-only descriptor fitter (Eq. 4, P10). Preserves raw SI entry.values unchanged."""
    def __init__(self, scaled_keys: tuple[str, ...] = (), eps: float = 1e-6) -> None:
        self.scaled_keys = frozenset(scaled_keys)
        self.eps = eps
        self.stats: dict[str, ScalerStats] = {}

    def fit_train_only(self, train_scalars: Mapping[str, ScalarState]) -> None:
        self.stats.clear()
        for key in self.scaled_keys:
            if key not in train_scalars:
                continue
            entry = train_scalars[key]
            obs = entry.values[entry.present_mask]
            if obs.numel() > 0:
                mean = obs.mean(dim=0).detach().clone()
                std = obs.std(dim=0, unbiased=obs.shape[0] > 1).clamp_min(self.eps).detach().clone()
                self.stats[key] = ScalerStats(mean=mean, std=std)

    def attach_entry(self, key: str, entry: ScalarState) -> ScalarState:
        mask = entry.present_mask.unsqueeze(-1) if entry.values.ndim > 1 else entry.present_mask
        raw_masked = torch.where(mask, entry.values, torch.zeros_like(entry.values))
        descriptor = self.stats.get(key) if key in self.scaled_keys else None
        return ScalarState(values=raw_masked, present_mask=entry.present_mask, scaler_stats=descriptor)

@dataclass(frozen=True)
class ModelOutput:
    pred: torch.Tensor
    features: torch.Tensor | None = None
    aux_losses: Mapping[str, torch.Tensor] = field(default_factory=lambda: MappingProxyType({}))

def dispatch_modular_forward(
    network: nn.Module,
    batch: Mapping[str, Any],
    admitted_states: tuple[str, ...],
) -> ModelOutput:
    """Model-agnostic Task firewall (Eq. 7, P7-P9, P11): canonical x is [B, L, C_max], conservative stateless default."""
    x: torch.Tensor = batch["x"]  # [B, L, C_max]
    channel_mask: torch.Tensor | None = batch.get("channel_mask")  # [B, C_max]
    raw_state: StateBundle | None = batch.get("state")

    req = frozenset(getattr(network, "required_states", ()))
    opt = frozenset(getattr(network, "optional_states", ()))
    declared_states = req | opt
    sig_params = inspect.signature(network.forward).parameters
    accepts_ch_mask = ("channel_mask" in sig_params) or bool(getattr(network, "accepts_variable_channels", False))

    if channel_mask is not None and not accepts_ch_mask and not bool(channel_mask.all()):
        raise ValueError(f"{type(network).__name__} does not accept padded variable-channel batches")

    if not declared_states:
        if admitted_states:
            raise ValueError(f"{type(network).__name__} declares no state whitelist; refusing ghost states {admitted_states}")
        out = network(x, channel_mask=channel_mask) if "channel_mask" in sig_params else network(x)
        return out if isinstance(out, ModelOutput) else ModelOutput(pred=out)

    unknown = frozenset(admitted_states) - declared_states
    if unknown:
        raise ValueError(f"Admitted states {sorted(unknown)} are not consumed by {type(network).__name__}")

    projected = raw_state.project(admitted_states) if raw_state is not None else StateBundle(batch_size=x.shape[0])
    for key in req:
        pmask = projected.get_present_mask(key)
        if pmask is None or not bool(pmask.all()):
            raise ValueError(f"Required state {key!r} is missing in batch")

    kwargs: dict[str, Any] = {"state": projected}
    if "channel_mask" in sig_params:
        kwargs["channel_mask"] = channel_mask
    out = network(x, **kwargs)
    return out if isinstance(out, ModelOutput) else ModelOutput(pred=out)
```

### 6.2 六项反脆弱契约单测（Formal Invariance Propositions）

| 命题编号与单测标识 | 扰动构造与实验操作 | 严格形式化不变性断言 |
| :--- | :--- | :--- |
| **Proposition T1**（标签/身份隔离与未准入状态不变性，`P9`） | 固定 $\mathcal{A} = \{f_s\}$，随机置换 `batch["y"]`、`batch["meta"]` 并对未准入键 $k \notin \mathcal{A}$ 注入任意扰动 $\boldsymbol{\delta}_{\overline{\mathcal{A}}}$ | $f_\theta(\mathbf{X}, \mathbf{M}^{\mathrm{ch}}, \mathcal{P}_{\mathcal{A}}(\mathcal{S} + \boldsymbol{\delta}_{\overline{\mathcal{A}}})) \equiv f_\theta(\mathbf{X}, \mathbf{M}^{\mathrm{ch}}, \mathcal{P}_{\mathcal{A}}(\mathcal{S}))$（模型输出严格独立于 `batch["y"]` 与未准入状态） |
| **Proposition T2**（缺失模态反向梯度正交隔离，`P10`） | 构造 $\tilde{m}_{b,k} \in \{1, 0, 1, 0\}$，将缺失行（$\tilde{m}_{b,k}=0$）底层占位值由 $0$ 替换为任意常数 $C \in \mathbb{R}$ | $\bigl(\partial \nabla_{\theta_k}\mathcal{L} / \partial \tilde{\mathbf{s}}_{b,k}^{\mathrm{norm}}\bigr)\rvert_{\tilde{m}_{b,k}=0} = \mathbf{0}$ 且 $\nabla_{\mathbf{e}_k^{\mathrm{miss}}}\mathcal{L} = \sum_{b:\,\tilde{m}_{b,k}=0} \partial \mathcal{L} / \partial \mathbf{z}_{b,k}$ |
| **Proposition T3**（保守默认与静态集合校验阻断，`P8`） | 注入三类违规组合：① 含 `**kwargs` 但未声明白名单的模型误配 $f_s$；② 状态必需模型漏配 $f_s$；③ 盲域 `DG` 误配 $d_{\mathrm{dom}}$ | $\mathrm{Pass}_{\mathrm{pre}}(\Pi, \mathcal{A}, f_\theta) = 1 \iff (\mathcal{A} \cap \mathcal{F}(\Pi) = \varnothing) \wedge (\mathcal{R} \subseteq \mathcal{A} \subseteq \mathcal{R} \cup \mathcal{O})$ |
| **Proposition T4**（`[B, L, C_max]` 变通道补零等价与定通道保护，`P11`） | $C_b=2$ 样本单跑对比末维补零至 $C_{\max}=6$ 送入变通道模型；同时送入未声明 `channel_mask` 的定通道模型 | $\|f_\theta(\mathbf{X}_{:,:,1:C_b}) - f_\theta([\mathbf{X}_{:,:,1:C_b},\, \mathbf{0}], \mathbf{M}^{\mathrm{ch}})\|_\infty \le 10^{-6}$；定通道模型遇 $M_{b,c}^{\mathrm{ch}}=0$ 必抛 `ValueError` |
| **Proposition T5**（原始 SI 量纲只读保真与训练集缩放隔离，`P10`） | 设 $\mathcal{K}_{\mathrm{scale}} = \{f_s, \omega_{\mathrm{nom}}\}$，同时在同一批次读取前端物理 $\Delta t_b = (s_{b,f_s}^{\mathrm{raw}})^{-1}$ 并放大测试集 $\omega_{\mathrm{nom}}$ $100$ 倍 | 即使 $f_s \in \mathcal{K}_{\mathrm{scale}}$，原始值恒满足 $s_{b,f_s}^{\mathrm{raw}} \equiv f_{s,b}$；缩放矩对测试集导数 $\partial \mu_k / \partial s_{j,k} = 0\; (\forall j \in \mathcal{I}_{\mathrm{te}})$ |
| **Proposition T6**（纯状态捷径探针主波形独立性） | 启用 `fusion="state_only"`，将主波形 $\mathbf{X}$ 分别置为 $\mathbf{0}$ 与高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ | $\forall\, \boldsymbol{\epsilon} \in \mathbb{R}^{B \times L \times C_{\max}}:\; f_\theta^{\mathrm{so}}(\mathbf{0}, \mathbf{M}^{\mathrm{ch}}, \mathcal{P}_{\mathcal{A}}(\mathcal{S})) \equiv f_\theta^{\mathrm{so}}(\boldsymbol{\epsilon}, \mathbf{M}^{\mathrm{ch}}, \mathcal{P}_{\mathcal{A}}(\mathcal{S}))$ |
