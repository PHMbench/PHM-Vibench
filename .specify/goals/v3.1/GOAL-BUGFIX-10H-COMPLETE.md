# GOAL-BUGFIX-10H: 全面Bug修复10小时冲刺

**目标ID**: BUGFIX-10H-001
**优先级**: P0 (Critical)
**预估时间**: 10 小时
**创建日期**: 2026-06-25
**执行分支**: Feature_factory-update

---

## 执行摘要

基于全面的代码审查（`.env/素材/5-4/review/6-24/`），识别出 **66个Bug**，其中12个P0级别需立即修复。本Goal制定10小时系统化修复计划。

### Bug统计

| 严重程度 | 数量 | 占比 | 目标修复率 |
|---------|------|------|-----------|
| P0 - Critical | 12 | 18% | 100% |
| P1 - High | 18 | 27% | 80% |
| P2 - Medium | 22 | 33% | 50% |
| P3 - Low | 14 | 22% | 20% |
| **总计** | **66** | **100%** | **~60%** |

---

## 时间规划

### Phase 1: P0 Critical Bug 修复 (0-4小时)

#### 1.1 剪枝回调修复 (30分钟)
**文件**: `src/trainer_factory/Default_trainer.py:154-161`

```python
# 修复前
def compute_amount(epoch):
    if epoch == args.num_epochs // 4:
        return args.pruning[0]
    elif epoch == args.num_epochs // 2:
        return args.pruning[1]
    elif 3 * args.num_epochs // 4 < epoch:
        return args.pruning[2]
    # ❌ 缺少返回值

# 修复后
def compute_amount(epoch):
    if epoch == args.num_epochs // 4:
        return args.pruning[0]
    elif epoch == args.num_epochs // 2:
        return args.pruning[1]
    elif 3 * args.num_epochs // 4 < epoch:
        return args.pruning[2]
    else:
        return 0.0  # ✅ 默认无剪枝
```

**验证**:
```python
# 测试所有epoch返回有效值
for epoch in range(100):
    amount = compute_amount(epoch)
    assert amount is not None, f"Epoch {epoch} returned None"
    assert isinstance(amount, (int, float)), f"Epoch {epoch} invalid type"
```

---

#### 1.2 GroupedIdBatchSampler修复 (30分钟)
**文件**: `src/data_factory/samplers/Sampler.py:252`

```python
# 修复前
ids_to_process = list(self.id_list)  # ❌ AttributeError

# 修复后
ids_to_process = list(self.file_id_list)  # ✅
```

---

#### 1.3 L2正则化修复 (45分钟)
**文件**: `src/task_factory/Components/regularization.py:42`

```python
# 修复前
current_reg_loss += torch.norm(p, 2).pow(2)  # ❌ ||p||⁴

# 修复后
current_reg_loss += p.pow(2).sum()  # ✅ ||p||²
```

---

#### 1.4 InfoNCE Loss修复 (45分钟)
**文件**: `src/task_factory/Components/contrastive_losses.py:121-122`

```python
# 修复前
log_prob = torch.log(positive_similarities[valid_samples].sum(dim=1) / 
                   sum_exp_similarity[valid_samples].squeeze())

# 修复后
numerator = positive_similarities[valid_samples].sum(dim=1)
denominator = sum_exp_similarity[valid_samples].squeeze()
log_prob = torch.log(
    (numerator + 1e-8) / (denominator + 1e-8)
).clamp(min=-20, max=20)
```

---

#### 1.5 数据泄漏修复 (1.5小时)
**文件**: `src/data_factory/dataset_task/Default_dataset.py:139-145, 194-211`

**修复策略**:
1. 重构 `_process_single_data`: 只进行窗口切分，移除归一化
2. 修改 `_split_data_for_mode`: 先分割，后归一化
3. 添加独立的归一化参数计算

```python
# 新流程
def prepare_data(self, metadata=None):
    self._process_single_data(self.data)  # 仅窗口切分
    if self.mode in ["train", "valid"]:
        self._split_data_for_mode()        # 先分割
        self._normalize_data()             # 后归一化
```

**验证**:
```python
# 验证归一化参数独立性
assert train_mean != val_mean, "归一化参数应该独立"
```

---

#### 1.6 设备不一致修复 (30分钟)
**文件**: `src/model_factory/ISFM/backbone/B_03_FITS.py:24`

```python
# 修复前
self.freq_upsampler.append(nn.Linear(...).to(torch.cfloat))

# 修复后
layer = nn.Linear(...)
layer.weight.data = layer.weight.data.to(torch.cfloat)
if layer.bias is not None:
    layer.bias.data = layer.bias.data.to(torch.cfloat)
self.freq_upsampler.append(layer)
```

---

### Phase 2: P1 High Priority 修复 (4-6小时)

#### 2.1 多GPU检测修复 (30分钟)
**文件**: `src/trainer_factory/Default_trainer.py:71`

```python
# 修复后
multi_device = (
    (isinstance(trainer_devices, int) and trainer_devices > 1) or
    (isinstance(trainer_devices, (list, tuple)) and len(trainer_devices) > 1)
)
```

#### 2.2 检查点配置完善 (30分钟)
**文件**: `src/trainer_factory/Default_trainer.py:101-107`

```python
checkpoint_callback = ModelCheckpoint(
    monitor=getattr(args, "monitor", "val_loss"),
    save_last=True,                              # 新增
    save_weights_only=True,                      # 新增
    every_n_train_epochs=getattr(args, 'checkpoint_interval', 10),  # 新增
    # ...
)
```

#### 2.3 GradCAM钩子管理 (45分钟)
**文件**: `src/explain_factory/explainers/gradcam_xfd.py:24-36`

```python
class GradCAM1D:
    def __init__(self, model, target_layer):
        self.forward_hook_handle = None
        self.backward_hook_handle = None
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                self.forward_hook_handle = module.register_forward_hook(...)
                self.backward_hook_handle = module.register_full_backward_hook(...)
                return

    def remove_hooks(self):
        if self.forward_hook_handle:
            self.forward_hook_handle.remove()
        if self.backward_hook_handle:
            self.backward_hook_handle.remove()

    def __del__(self):
        self.remove_hooks()
```

#### 2.4 跨域评估修复 (1小时)
**文件**: `src/task_factory/Components/metric_loss_cross_domainv2.py:200-206`

```python
# all_to_all修复 - 真正的leave-one-out
elif cfg.pairing == "all_to_all":
    for d_query in range(cfg.num_domains):
        support_indices = []
        for d_support in range(cfg.num_domains):
            if d_support != d_query:
                support_indices.append(_collect(d_support, True))
        
        combined_support = torch.cat(support_indices)
        query_idx = _collect(d_query, False)
        episodes.append((combined_support, query_idx))
```

#### 2.5 参数命名统一 (45分钟)
- 统一 `output_dim` vs `d_model` vs `hidden_dim`
- 修改所有 `H_*.py` 和 `E_*.py` 文件
- 添加参数别名兼容

#### 2.6 边界情况处理 (1小时)
- 空支持集处理
- 设备一致性检查
- 除零保护

---

### Phase 3: 资源管理和Config (6-8小时)

#### 3.1 Pipeline清理统一 (45分钟)
**文件**: `src/Pipeline_02_pretrain_fewshot.py`, `src/Pipeline_03_multitask_pretrain_finetune.py`

```python
# 添加清理逻辑
try:
    orchestrator.run_complete()
finally:
    data_factory.data.close()
```

#### 3.2 Config类型转换修复 (1小时)
**文件**: `src/utils/config_utils.py:685-744`

```python
def _auto_convert_type(value: str) -> Any:
    value = value.strip()
    
    # 优先级1: 布尔值
    if value.lower() in ('true', 'yes'):
        return True
    elif value.lower() in ('false', 'no'):
        return False
    
    # 优先级2: 列表
    if ',' in value:
        return [_auto_convert_type(item) for item in value.split(',')]
    
    # 优先级3: 科学计数法
    try:
        return float(value)
    except ValueError:
        pass
    
    # 优先级4: 整数
    try:
        return int(value)
    except ValueError:
        pass
    
    return value
```

#### 3.3 HDF5资源管理 (30分钟)
**文件**: `src/data_factory/H5DataDict.py:34-43`

添加并发安全保护和完善异常处理

---

### Phase 4: 测试和验证 (8-10小时)

#### 4.1 单元测试编写 (1.5小时)

```python
# test/data_factory/test_default_dataset_leakage.py
class TestDataLeakage:
    def test_normalization_independence(self):
        """验证train/val归一化参数独立"""
        # ...

# test/task_factory/test_cross_domain_metrics.py
class TestCrossDomainEvaluation:
    def test_all_to_all_leave_one_out(self):
        """验证all_to_all实现正确"""
        # ...

# test/trainer_factory/test_pruning_callback.py
class TestPruningCallback:
    def test_compute_amount_no_none(self):
        """验证所有epoch返回有效值"""
        # ...
```

#### 4.2 集成测试 (30分钟)

```bash
# 烟雾测试
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1

# 多GPU测试 (如果有)
CUDA_VISIBLE_DEVICES=0,1 python main.py --config configs/demo/00_smoke/dummy_dg.yaml

# 配置验证
python -m scripts.validate_configs
```

#### 4.3 回归测试 (30分钟)

```bash
python -m pytest test/ -v
```

---

## 验收标准

### 必须达成 (MUST)
- [ ] 所有12个P0 Bug修复完成
- [ ] 烟雾测试通过
- [ ] 不引入新的P0/P1 Bug
- [ ] 数据泄漏测试通过

### 应该达成 (SHOULD)
- [ ] 至少14个P1 Bug修复 (80%)
- [ ] 单元测试覆盖率 > 70%
- [ ] 所有现有测试通过

### 可以达成 (MAY)
- [ ] 至少11个P2 Bug修复 (50%)
- [ ] 文档更新完整
- [ ] 性能回归 < 5%

---

## 验证命令

### 快速验证
```bash
# P0 Bug验证
python .env/素材/5-4/review/6-24/verify_p0_fixes.sh

# 烟雾测试
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1

# 配置验证
python -m scripts.config_inspect --config configs/demo/00_smoke/dummy_dg.yaml
```

### 完整验证
```bash
# 单元测试
python -m pytest test/data_factory/ -v
python -m pytest test/task_factory/ -v
python -m pytest test/trainer_factory/ -v

# 集成测试
python -m pytest test/integration/ -v

# 回归测试
python -m pytest test/ -v
```

---

## 风险管理

| 风险 | 影响 | 缓解策略 |
|------|------|---------|
| 数据泄漏修复影响模型性能 | 高 | 重新训练基线模型 |
| GPU资源不足 | 中 | 使用CPU模式运行测试 |
| 测试环境不稳定 | 低 | 使用固定随机种子 |
| 修复引入新Bug | 中 | 代码审查 + 回归测试 |

---

## 完成报告

修复完成后，请提供：

1. **修复清单**: 每个Bug的修复状态
2. **测试结果**: 所有测试的输出
3. **性能影响**: 修复前后的模型性能对比
4. **遗留问题**: 未修复的Bug列表及原因

---

## 附录

### 参考文档
- Bug审查报告: `.env/素材/5-4/review/6-24/summary.md`
- 代码规范: `AGENTS.md`
- 提交规范: `CLAUDE.md`

### 相关Goal
- GOAL-DF-P0-001: 数据泄漏修复
- GOAL-TF-P0-007: 跨域评估修复
- GOAL-OPS-001: XAI和设备管理
