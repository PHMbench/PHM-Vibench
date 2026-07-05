# Bug Fix 10-Hour Sprint Goals

**目录**: `.specify/goals/v3.1/`
**创建日期**: 2026-06-25
**状态**: Ready for execution

---

## 概述

基于全面代码审查 (`.env/素材/5-4/review/6-24/`) 识别的66个Bug，本目录包含10小时系统化修复计划。

## 文件结构

```
v3.1/
├── README.md                           # 本文件
├── GOAL_REGISTRY.yaml                  # Goal注册表和执行顺序
├── GOAL-BUGFIX-10H-COMPLETE.md         # 完整10小时修复计划
└── tasks/                              # (可选) 详细任务分解
```

---

## 执行指南

### 1. 读取顺序
```
1. README.md (本文件)
2. GOAL_REGISTRY.yaml (了解整体结构)
3. GOAL-BUGFIX-10H-COMPLETE.md (详细执行计划)
```

### 2. 执行原则
- **严格按Phase顺序执行**: Phase 1 → Phase 2 → Phase 3 → Phase 4
- **每Phase完成后验证**: 运行对应的验证命令
- **阻塞时停止**: 遇到BLOCKING问题立即停止
- **文档先行**: 修复前先阅读相关Bug报告

### 3. 验证命令

#### 快速验证 (每个Phase后运行)
```bash
# Phase 1 完成后
python .env/素材/5-4/review/6-24/verify_p0_fixes.sh

# Phase 2 完成后
python -m pytest test/trainer_factory/ -v

# Phase 3 完成后
python -m scripts.validate_configs

# Phase 4 完成后
python -m pytest test/ -v
```

#### 烟雾测试 (每次修改后)
```bash
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1
```

---

## Phase 概览

| Phase | 名称 | 时长 | 目标 | 验收标准 |
|-------|------|------|------|---------|
| 1 | P0 Critical Bug修复 | 4h | 12个P0 Bug | 烟雾测试通过 |
| 2 | P1 High Priority修复 | 2h | 14+ P1 Bug | 多GPU测试通过 |
| 3 | 资源管理 | 2h | Pipeline/Config | 配置验证通过 |
| 4 | 测试验证 | 2h | 单元/集成测试 | 回归测试通过 |

---

## 关键Bug (P0)

### 必须修复 (阻塞性)
1. **剪枝回调返回None** - 训练崩溃
2. **GroupedIdBatchSampler变量名错误** - 运行时错误
3. **数据泄漏** - 所有实验结果不可信 ⚠️ **最严重**
4. **L2正则化计算错误** - 模型过度正则化
5. **InfoNCE Loss NaN** - 梯度爆炸

### 立即修复 (高影响)
6. **设备不一致** - 多GPU训练崩溃
7. **多GPU检测失败** - 分布式训练失效
8. **GradCAM钩子泄漏** - 内存泄漏
9. **跨域评估逻辑错误** - 评估结果错误

---

## 完成报告模板

执行完成后请提供：

```markdown
## Bug Fix 10-Hour Sprint 完成报告

### 执行摘要
- 执行时间: [X] 小时
- Phase完成度: [X]/4
- Bug修复数量: [X]/66 (P0: [X]/12, P1: [X]/18, P2: [X]/22)

### 修复清单
- [ ] BUGFIX-P0-001: 剪枝回调修复 ✅/❌
- [ ] BUGFIX-P0-002: GroupedIdBatchSampler修复 ✅/❌
- [ ] BUGFIX-P0-003: L2正则化修复 ✅/❌
- [ ] BUGFIX-P0-004: InfoNCE Loss修复 ✅/❌
- [ ] BUGFIX-P0-005: 数据泄漏修复 ✅/❌
- [ ] BUGFIX-P0-006: 设备不一致修复 ✅/❌

### 测试结果
- 烟雾测试: ✅/❌
- 单元测试: ✅/❌ ([X]% 通过)
- 集成测试: ✅/❌
- 回归测试: ✅/❌

### 性能影响
- 训练时间: [+/- X%]
- 推理时间: [+/- X%]
- 模型精度: [基准修复前 vs 修复后]

### 遗留问题
- [未修复的Bug列表]
- [原因分析]

### 下一步
- [建议的后续工作]
```

---

## 参考资料

### Bug审查报告
- **执行摘要**: `.env/素材/5-4/review/6-24/summary.md`
- **Model Factory**: `.env/素材/5-4/review/6-24/model_factory/`
- **Task Factory**: `.env/素材/5-4/review/6-24/task_factory/`
- **Trainer Factory**: `.env/素材/5-4/review/6-24/trainer_factory/`
- **Data Factory**: `.env/素材/5-4/review/6-24/data_factory/`
- **Pipeline**: `.env/素材/5-4/review/6-24/pipeline/`
- **Config System**: `.env/素材/5-4/review/6-24/config_system/`

### 代码规范
- **通用规则**: `AGENTS.md`
- **项目指南**: `CLAUDE.md`
- **提交流程**: 参见 CLAUDE.md Git提交规则

---

## 快速启动

```bash
# 1. 进入项目目录
cd /mnt/e/2_work/LQQL_OS/lqql_06_工作与项目/03_论文流水线/R00-phmfactory

# 2. 切换到工作分支
git checkout Feature_factory-update

# 3. 开始执行
# 参考 GOAL-BUGFIX-10H-COMPLETE.md 中的 Phase 1
```

---

**注意**: 本Goal基于2026-06-25的代码审查。如有新的代码变更，请重新运行审查。
