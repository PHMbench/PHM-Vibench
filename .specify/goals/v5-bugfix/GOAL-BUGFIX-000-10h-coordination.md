# GOAL-BUGFIX-000: 10小时Bug修复项目整体协调

## 项目概述

### 目标
基于所有Bug审查报告，系统化修复66个已识别Bug，提升PHM-Vibench仓库的稳定性、可维护性和论文级完整性。

### 时间预算
- 总时间: 10小时
- 分配: Phase 1 (4h) + Phase 2 (2h) + Phase 3 (2h) + Phase 4 (2h)

### 优先级策略
- **P0 (Critical)**: 阻塞核心功能或论文提交，0-4小时优先处理
- **P1 (High)**: 重要功能缺陷，4-6小时处理
- **P2 (Medium)**: 中等优先级问题，6-8小时处理

### Bug分类概览

#### P0 Critical Bugs (20个)
1. GPU CUDA可见性问题 (6个相关Bug)
2. M2-003真实运行证据链不完整 (8个相关Bug)
3. 论文提交就绪状态NOT_SUBMISSION_READY (6个相关Bug)

#### P1 High Priority Bugs (24个)
1. 目标状态一致性缺陷 (5个相关Bug)
2. 验证门控覆盖不全 (7个相关Bug)
3. SpecKit工作流程不完整 (6个相关Bug)
4. 文档状态不同步 (6个相关Bug)

#### P2 Medium Priority Bugs (22个)
1. 治理和命名规范问题 (8个相关Bug)
2. 测试覆盖间隙 (7个相关Bug)
3. 文档和注释完善 (7个相关Bug)

---

## 执行计划

### Phase 1: P0 Critical Bug修复 (0-4小时)

#### 目标
解决阻塞GPU运行、论文证据链和提交状态的关键问题。

#### 1.1 GPU CUDA可见性修复 (0-1.5小时)

**问题**: GPU 6/7在默认沙盒环境中无法访问NVIDIA驱动

**根因分析**:
- `/dev/nvidia*`设备节点缺失
- 需要提升权限的`nvidia-modprobe -u -c=0`恢复设备节点
- 默认沙盒环境无法执行提升权限操作

**解决方案**:
1. 在提升权限上下文中执行GPU预检
2. 为GPU 6/7分别验证CUDA可见性
3. 更新GPU运行手册，明确提升权限步骤

**验收标准**:
- `CUDA_VISIBLE_DEVICES=6`报告1个CUDA设备
- `CUDA_VISIBLE_DEVICES=7`报告1个CUDA设备
- `CUDA_VISIBLE_DEVICES=6,7`报告至少2个CUDA设备
- `gpu_preflight_report.json`显示`passed: true`

**相关Bug**: GPU-001至GPU-006

#### 1.2 M2-003真实运行证据链完成 (1.5-3小时)

**问题**: 六数据集训练/采样/评估/paperpack链路不完整

**当前状态**:
- 8个训练完成记录 (train_result_0.csv)
- 9个检查点
- 6个CWRU训练清单
- 缺失: samples.pt, generative_eval_metrics.csv, paperpack manifest

**解决方案**:
1. 使用`--skip-existing --max-runs N`恢复训练
2. 执行采样阶段生成synthetic_data_manifest
3. 执行评估阶段生成metrics.json
4. 执行paperpack阶段生成manifest_index.json

**验收标准**:
- `results/paper/phm_generative/six_dataset_submission_v1/runs`包含完整证据
- 每个运行目录包含: train_result_0.csv, samples.pt, metrics.json, synthetic_data_manifest.json
- 至少6个数据集的完整证据链

**相关Bug**: M2-003-001至M2-003-008

#### 1.3 论文提交就绪状态修复 (3-4小时)

**问题**: PAPER_DRAFT.md保持NOT_SUBMISSION_READY状态

**根因分析**:
- 缺失benchmark_effect_summary.csv
- 缺失benchmark_effect_manifest.json
- 零个benchmark-valid质量/效用行

**解决方案**:
1. 完成M2-002聚合真实运行目录
2. 从真实证据生成表格和图源数据
3. 重新运行`--require-submission-ready`草稿生成

**验收标准**:
- `submission_readiness.md`显示SUBMISSION_READY
- `evidence_gaps.md`无关键缺失
- PAPER_DRAFT.md包含完整benchmark表格

**相关Bug**: PAPER-001至PAPER-006

---

### Phase 2: P1 High Priority修复 (4-6小时)

#### 目标
修复状态一致性、验证门控和工作流程问题。

#### 2.1 目标状态一致性修复 (4-4.5小时)

**问题**: M2目标ID在账本中不标准化

**当前问题**:
- 部分状态行使用短ID (GOAL-GEN-M2-003)
- 合约使用规范全ID (GOAL-GEN-M2-003-REAL-RUNS-EVIDENCE)

**解决方案**:
1. 在所有状态账本中使用规范全ID
2. 短ID仅保留为显示别名
3. 分离`artifact_status`和`evidence_status`字段

**验收标准**:
- 所有机器可读状态账本使用规范全ID
- 新字段结构: `artifact_status`和`evidence_status`
- tasks.md包含T048-T051下游任务

**相关Bug**: STATUS-001至STATUS-005

#### 2.2 验证门控覆盖完善 (4.5-5小时)

**问题**: 部分验证门控缺失或不完整

**缺失门控**:
- M2-003阶段验证命令镜像恢复路径
- 聚合命令和阻塞状态措辞检查
- 无CPU重新路由规则执行

**解决方案**:
1. 更新`scripts.validate_docs`执行所有M2验证命令
2. 添加源报告自一致性检查
3. 强化阻塞源账本镜像一致性

**验收标准**:
- `python -m scripts.validate_docs`通过所有新增检查
- 测试覆盖execute-preflight-failure安全停止路径
- 目标文件包含分阶段验证命令

**相关Bug**: VALID-001至VALID-007

#### 2.3 SpecKit工作流程标准化 (5-6小时)

**问题**: 工作流程YAML只编码狭窄实现路径

**当前状态**:
- 完整治理顺序: constitution -> specify -> clarify -> plan -> checklist -> tasks -> analyze -> implement
- 工作流程YAML: specify -> review-spec -> plan -> review-plan -> tasks -> implement

**解决方案**:
1. 明确工作流程YAML为实现路径
2. 将clarify、checklist、analyze保留为治理侧件
3. 更新文档说明两层次工作流程

**验收标准**:
- 工作流程文档清晰区分治理和实现路径
- 所有侧件在适当位置引用
- 无预期步骤的实际缺失

**相关Bug**: SPECKIT-001至SPECKIT-006

---

### Phase 3: P2 Medium优先级修复 (6-8小时)

#### 目标
处理治理规范、测试覆盖和文档完善问题。

#### 3.1 治理和命名规范 (6-6.5小时)

**问题**: 多项治理和命名不一致问题

**主要问题**:
- `staus`目录拼写保留但易出错
- 执行摘要数值正确但可隐藏下游不完整性
- 不同日期快照使用不同标签分类法

**解决方案**:
1. 保留`staus`路径但明确文档说明
2. 在执行摘要中添加下游不完整性警告
3. 标准化跨日期快照标签分类法

**验收标准**:
- `staus`路径在文档中明确说明为故意的
- 执行摘要包含不完整性声明
- 新快照使用一致分类法

**相关Bug**: GOV-001至GOV-008

#### 3.2 测试覆盖间隙填补 (6.5-7小时)

**问题**: 部分关键功能缺少测试覆盖

**缺失测试**:
- GPU提升权限恢复路径
- 阻塞运行状态账本处理
- 提交就绪状态门控

**解决方案**:
1. 添加GPU恢复上下文测试
2. 添加阻塞账本解析测试
3. 添加提交就绪门控测试

**验收标准**:
- 新测试覆盖所有关键恢复路径
- `pytest test/generative -q`通过
- `pytest test/smoke -q`通过

**相关Bug**: TEST-001至TEST-007

#### 3.3 文档和注释完善 (7-8小时)

**问题**: 部分关键路径缺少文档或注释不清晰

**需完善文档**:
- GPU提升权限操作手册
- M2恢复路径验证命令
- 下游任务T048-T051依赖关系

**解决方案**:
1. 更新GPU运行手册包含提升权限步骤
2. 在README中镜像LQ_signal和GPU探测指导
3. 明确T048-T051任务依赖和完成条件

**验收标准**:
- GPU手册包含完整恢复路径
- 所有README包含一致的LQ_signal指导
- tasks.md清晰标注T048-T051依赖

**相关Bug**: DOC-001至DOC-007

---

### Phase 4: 测试验证 (8-10小时)

#### 目标
执行全面测试验证，确保所有修复有效且无回归。

#### 4.1 回归测试执行 (8-9小时)

**测试矩阵**:

| 测试类别 | 命令 | 预期结果 |
|---|---|---|
| 文档验证 | `python -m scripts.validate_docs` | 通过，120文件扫描 |
| 配置验证 | `python -m scripts.validate_configs` | 22/22通过 |
| 烟雾测试 | `python -m pytest test/smoke -q` | 98通过 |
| 生成测试 | `python -m pytest test/generative -q` | 105通过，1警告 |
| 完整测试 | `conda activate LQ_signal && python -m pytest test/ -q` | 220通过，1警告 |

**验收标准**: 所有测试类别通过预期结果

#### 4.2 GPU运行验证 (9-9.5小时)

**验证步骤**:
1. 单GPU探测: `CUDA_VISIBLE_DEVICES=6` torch探测
2. 单GPU探测: `CUDA_VISIBLE_DEVICES=7` torch探测
3. 双GPU探测: `CUDA_VISIBLE_DEVICES=6,7` torch探测
4. GPU预检: `--preflight-gpu --dry-run`
5. 分阶段执行: train -> sample -> eval -> paperpack

**验收标准**:
- 所有torch探测报告正确的CUDA设备数量
- GPU预检报告显示`passed: true`
- 所有阶段完成且生成预期产物

#### 4.3 论文证据链验证 (9.5-10小时)

**验证清单**:

| 证据类型 | 路径 | 存在性 | 完整性 |
|---|---|---|---|
| 真实运行目录 | `results/paper/phm_generative/six_dataset_submission_v1/runs` | 是 | 6数据集 |
| 效果摘要 | `.../effect/benchmark_effect_summary.csv` | 是 | benchmark-valid行>0 |
| 效果清单 | `.../effect/benchmark_effect_manifest.json` | 是 | 无input_gaps |
| 提交草稿 | `specs/002-phm-genbench-frontier/paper/PAPER_DRAFT.md` | 是 | 包含完整表格 |
| 提交就绪 | `specs/.../paper/submission_readiness.md` | 是 | SUBMISSION_READY |

**验收标准**: 所有证据类型存在且完整

---

## 里程碑和验收标准

### Milestone 1: Phase 1完成 (4小时)

**完成标准**:
- GPU 6/7 CUDA可见性恢复
- M2-003证据链至少4个数据集完整
- 提交状态从NOT_SUBMISSION_READY进展到SUBMISSION_READY候选

**阻塞问题处理**:
- 如GPU恢复失败，记录详细诊断并联系基础设施团队
- 如训练阶段失败，使用`--skip-existing`恢复机制
- 如聚合失败，检查输入目录完整性

### Milestone 2: Phase 2完成 (6小时)

**完成标准**:
- 所有状态账本使用规范全ID
- 验证门控执行通过
- SpecKit工作流程文档化

**阻塞问题处理**:
- 如ID标准化影响现有脚本，更新脚本适配
- 如验证失败，记录具体失败项并修复
- 如工作流程不清晰，添加示例和注释

### Milestone 3: Phase 3完成 (8小时)

**完成标准**:
- 治理规范文档化
- 测试覆盖间隙填补
- 关键文档完善

**阻塞问题处理**:
- 如规范冲突，优先采用更严格的规范
- 如测试失败，修复或标记为已知限制
- 如文档不完整，添加缺失部分

### Milestone 4: Phase 4完成 (10小时)

**完成标准**:
- 所有测试类别通过
- GPU运行验证成功
- 论文证据链完整

**最终验收**:
- `submission_readiness.md`显示SUBMISSION_READY
- 66个Bug中至少60个修复
- 剩余6个为非阻塞低优先级问题

---

## 风险管理

### 潜在风险识别

| 风险ID | 风险描述 | 可能性 | 影响 | 风险等级 |
|---|---|---|---|---|
| RISK-001 | GPU恢复权限问题 | 高 | 高 | 严重 |
| RISK-002 | 训练阶段超时/失败 | 中 | 高 | 高 |
| RISK-003 | 测试环境不稳定 | 中 | 中 | 中 |
| RISK-004 | 文档更新遗漏 | 低 | 中 | 低 |
| RISK-005 | 时间预算超支 | 中 | 中 | 中 |

### 缓解策略

#### RISK-001: GPU恢复权限问题
**缓解措施**:
1. 在开始前验证基础设施状态
2. 准备备用GPU分配方案
3. 与基础设施团队建立快速响应渠道

#### RISK-002: 训练阶段超时/失败
**缓解措施**:
1. 使用`--skip-existing --max-runs N`分块执行
2. 监控训练进度，及时调整
3. 准备检查点恢复机制

#### RISK-003: 测试环境不稳定
**缓解措施**:
1. 隔离测试环境
2. 使用固定依赖版本
3. 记录测试环境配置

#### RISK-004: 文档更新遗漏
**缓解措施**:
1. 使用文档验证脚本
2. 创建文档更新清单
3. 交叉检查相关文档

#### RISK-005: 时间预算超支
**缓解措施**:
1. 优先级动态调整
2. 时间监控和预警
3. 准备Phase间缓冲时间

### 回归测试通过标准

**基本标准**:
- 所有当前通过的测试继续通过
- 新增测试覆盖率不低于现有水平
- 无新的阻塞问题引入

**完整标准**:
- 文档验证: 120文件扫描通过
- 配置验证: 22/22通过
- 烟雾测试: 98通过
- 生成测试: 105通过，1警告
- 完整测试: 220通过，1警告

---

## 项目交付物

### 主要交付物

1. **修复后的代码库**
   - 66个Bug中至少60个修复
   - 所有P0 Bug修复
   - 大部分P1 Bug修复

2. **验证证据**
   - GPU预检报告 (gpu_preflight_report.json)
   - 运行状态账本 (blocked_run_status_ledger.csv)
   - 测试结果报告 (pytest输出)

3. **论文证据包**
   - 完整六数据集运行证据
   - benchmark效果摘要和清单
   - SUBMISSION_READY提交草稿

4. **文档更新**
   - 更新的GPU运行手册
   - 标准化的状态账本
   - 完善的SpecKit工作流程文档

### 验收流程

1. **自我验收**: 项目负责人执行所有验收标准
2. **交叉验证**: 另一团队成员验证关键路径
3. **文档审查**: 文档团队确认文档完整性
4. **最终批准**: 项目经理批准交付

---

## 项目团队和责任

### 核心团队

| 角色 | 职责 | 时间分配 |
|---|---|---|
| 项目经理 | 整体协调、风险管理、最终决策 | 2小时 |
| GPU工程师 | GPU恢复、训练执行 | 3小时 |
| 测试工程师 | 测试执行、验证 | 2小时 |
| 文档工程师 | 文档更新、标准化 | 2小时 |
| DevOps工程师 | 基础设施支持、环境配置 | 1小时 |

### 沟通计划

- **每日同步**: 30分钟站立会议，进度和阻塞汇报
- **里程碑评审**: 每Phase结束进行评审
- **风险管理**: 每日更新风险状态
- **文档同步**: 实时更新项目文档

---

## 成功标准

### 量化标准

- 66个Bug中至少60个修复 (90%完成率)
- 所有P0 Bug修复 (100%完成率)
- 至少80% P1 Bug修复
- 所有测试类别通过
- GPU预检报告显示`passed: true`
- 提交状态达到SUBMISSION_READY

### 质性标准

- 代码库稳定性提升
- 文档一致性改善
- 工作流程清晰化
- 论文证据链完整性
- 团队对系统理解加深

### 项目完成定义

项目完成当且仅当:
1. 所有P0 Bug修复并验证
2. 至少80% P1 Bug修复并验证
3. 所有测试通过
4. 提交状态SUBMISSION_READY
5. 交付物文档化并移交
6. 风险日志更新
7. 项目总结报告完成
