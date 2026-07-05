# GOAL-FFU-P1-007: Pipeline 资源管理与边界情况处理

## Goal ID
GOAL-FFU-P1-007-PIPELINE-RESOURCE-MANAGEMENT

## Objective

统一 Pipeline 资源清理机制，确保 HDF5 文件句柄正确释放，改进配置验证和边界情况处理，防止资源泄漏和数据验证失败。

## Scope

### 允许的修改
- 在 Pipeline_02, Pipeline_03, Pipeline_04, Pipeline_ID 中添加 `data_factory.data.close()` 调用
- 在 TwoStageOrchestrator 的 `run_pretrain()` 和 `run_adapt()` 方法中添加 try-finally 清理逻辑
- 改进 stages 配置验证和错误消息
- 添加数据集有效性验证（空数据集、单一类别、数据长度不足）
- 添加归一化参数验证

### 不允许的修改
- 不修改 core factory 注册机制
- 不改变 Pipeline 入口签名
- 不修改 trainer_factory 或 task_factory 的核心逻辑

## Required Behavior

### 1. 资源清理统一 (P1)

所有 Pipeline 必须在以下场景调用 `data_factory.data.close()`：

1. **单阶段 Pipeline 完成**:
   - `trainer.test()` 之后
   - 或者训练完成且没有测试阶段时

2. **多阶段 Pipeline**:
   - 每个阶段的训练和测试完成后
   - 使用 try-finally 确保异常时也能清理

3. **TwoStageOrchestrator**:
   - `run_pretrain()` 方法：在训练和测试完成后
   - `run_adapt()` 方法：在训练和测试完成后
   - 使用 try-finally 确保 `close_lab()` 和 `data_factory.data.close()` 都执行

**修改位置**:

- `src/Pipeline_02_pretrain_fewshot.py`:
  - `_run_single_stage_from_cfg()` 函数
  - `run_stage()` 函数

- `src/Pipeline_03_multitask_pretrain_finetune.py`:
  - `run_pretraining_stage()` 相关逻辑
  - `run_finetuning_stage()` 相关逻辑

- `src/Pipeline_04_unified_metric.py`:
  - Stage 1 完成后（unified training）
  - Stage 2 每个数据集 fine-tuning 完成后

- `src/utils/training/two_stage_orchestrator.py`:
  - `run_pretrain()` 方法添加 try-finally
  - `run_adapt()` 方法添加 try-finally

- `src/Pipeline_ID.py`:
  - 确认继承的 Pipeline_01 逻辑已包含清理（已验证：Pipeline_01_default.py Line 137）

**清理模式示例**:

```python
# 单阶段清理
try:
    trainer.fit(task, train_loader, val_loader)
    task = load_best_model_checkpoint(task, trainer)
    result = trainer.test(task, test_loader)
finally:
    if hasattr(data_factory, 'data') and data_factory.data:
        data_factory.data.close()
    close_lab()
```

```python
# TwoStageOrchestrator 清理
def run_pretrain(self, stage_cfg, iteration=0):
    data_factory = None
    try:
        # ... 构建和训练逻辑
        data_factory = build_data(data, task)
        # ... 训练代码
    finally:
        if data_factory and hasattr(data_factory, 'data') and data_factory.data:
            data_factory.data.close()
        close_lab()
```

### 2. 配置处理改进 (P1)

#### 2.1 stages 配置验证

在 `Pipeline_02_pretrain_fewshot.py` 和 `Pipeline_03_multitask_pretrain_finetune.py` 中：

- 检查 `stages` 是否为非空列表
- 验证每个 stage 包含必需的 `data`, `model`, `task`, `trainer`, `environment` 键
- 提供清晰的错误消息，指出缺少的字段和 stage 索引

**错误消息改进**:

```python
if 'stages' in cfg_dict:
    if not isinstance(cfg_dict['stages'], list) or len(cfg_dict['stages']) == 0:
        raise ValueError(
            "Pipeline 'stages' 配置必须是非空列表。"
            f"当前类型: {type(cfg_dict['stages']).__name__}, "
            f"长度: {len(cfg_dict['stages']) if isinstance(cfg_dict['stages'], list) else 'N/A'}"
        )
    
    for idx, stage in enumerate(cfg_dict['stages']):
        required_keys = ['data', 'model', 'task', 'trainer', 'environment']
        missing = [k for k in required_keys if k not in stage]
        if missing:
            raise ValueError(
                f"Stage {idx} 缺少必需配置键: {missing}. "
                f"请检查配置文件中的 'stages[{idx}]' 定义。"
            )
```

### 3. 边界情况处理 (P2)

#### 3.1 空数据集检测

在 `src/data_factory/dataset_task/Default_dataset.py` 中：

- 检测 `processed_data` 为空的情况
- 在 `__len__()` 返回 0 时记录警告
- 在 DataLoader 创建前验证数据集大小

**修改位置**:

```python
# Default_dataset.py __init__ 结束处
if len(self.processed_data) == 0:
    print(f"[WARNING] 数据集 {self.key} 处理后为空。"
          f"原始数据长度: {data_length}, 窗口大小: {self.window_size}")
```

#### 3.2 归一化参数验证

在 `_normalize_window()` 方法中：

- 验证 `norm` 参数是否为支持的值
- 检查输入数据有效性（非空、非 NaN）
- 处理全零或常数信号的边界情况

**改进示例**:

```python
def _normalize_window(self, window: np.ndarray) -> np.ndarray:
    norm = getattr(self.args_data, 'normalization', 'standardization')
    
    # 输入验证
    if window.size == 0:
        raise ValueError("归一化窗口不能为空")
    if np.any(np.isnan(window)):
        raise ValueError("归一化窗口包含 NaN 值")
    
    if norm == 'minmax':
        min_vals = np.min(window, axis=0)
        max_vals = np.max(window, axis=0)
        denominator = max_vals - min_vals
        denominator[denominator == 0] = 1  # 处理常数信号
        return (window - min_vals) / denominator
    elif norm == 'standardization':
        mean_vals = np.mean(window, axis=0)
        std_vals = np.std(window, axis=0)
        std_vals[std_vals == 0] = 1  # 处理常数信号
        return (window - mean_vals) / (std_vals + 1e-8)
    elif norm == 'none':
        return window
    else:
        raise ValueError(
            f"不支持的归一化方法: {norm}. "
            f"支持的选项: 'minmax', 'standardization', 'none'"
        )
```

### 4. 两阶段 Pipeline 清理 (P1)

#### 4.1 TwoStageOrchestrator 清理保证

在 `src/utils/training/two_stage_orchestrator.py` 中：

- `run_pretrain()` 方法：添加完整的 try-finally 块
- `run_adapt()` 方法：添加完整的 try-finally 块
- 确保 `data_factory`, `pl_trainer`, `lightning_task` 在 finally 中被处理

## Acceptance Criteria

1. **资源清理**:
   - 所有 Pipeline 在训练/测试完成后都调用 `data_factory.data.close()`
   - TwoStageOrchestrator 的每个阶段结束后都释放资源
   - 异常情况下也能正确清理（try-finally）

2. **配置验证**:
   - stages 配置格式错误时提供清晰错误消息
   - 缺少必需字段时指出具体位置和缺失键名

3. **边界情况**:
   - 空数据集时记录警告而不是静默失败
   - 归一化参数无效时抛出有意义的错误
   - 常数信号归一化不会导致除零错误

4. **向后兼容**:
   - 不破坏现有配置格式
   - 不改变 Pipeline 入口 API
   - 不影响现有测试

## Validation Commands

```bash
# 烟雾测试：验证 Pipeline_01 仍然正常工作
python main.py --config configs/demo/00_smoke/dummy_dg.yaml

# 测试 Pipeline_02 资源清理
python main.py --config configs/demo/05_pretrain_fewshot/unified_pretrain_fewshot.yaml --override trainer.num_epochs=1

# 测试 Pipeline_03 资源清理
python main.py --config configs/demo/06_pretrain_cddg/multitask_pretrain_cddg.yaml --override trainer.num_epochs=1

# 测试 TwoStageOrchestrator 清理
python -c "
from src.utils.training.two_stage_orchestrator import TwoStageOrchestrator
from src.configs.config_utils import load_config

cfg = load_config('configs/demo/05_pretrain_fewshot/unified_pretrain_fewshot.yaml')
orchestrator = TwoStageOrchestrator(cfg)
# 验证清理逻辑已添加
import inspect
source = inspect.getsource(orchestrator.run_pretrain)
assert 'finally' in source, 'run_pretrain 应该包含 finally 块'
assert 'data.close()' in source, 'run_pretrain 应该调用 data.close()'
print('✅ TwoStageOrchestrator 清理逻辑验证通过')
"

# 配置验证测试
python -c "
import yaml
with open('configs/demo/05_pretrain_fewshot/unified_pretrain_fewshot.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
    
# 验证 stages 格式
assert 'stages' in cfg, '配置应包含 stages'
assert isinstance(cfg['stages'], list), 'stages 应该是列表'
assert len(cfg['stages']) > 0, 'stages 不能为空'

for idx, stage in enumerate(cfg['stages']):
    required = ['data', 'model', 'task', 'trainer', 'environment']
    missing = [k for k in required if k not in stage]
    assert not missing, f'Stage {idx} 缺少: {missing}'
    
print('✅ 配置验证测试通过')
"

# 数据集边界情况测试
python -c "
import numpy as np
from types import SimpleNamespace
from src.data_factory.dataset_task.Default_dataset import Default_dataset

# 测试空数据处理
args_data = SimpleNamespace(
    window_size=1024,
    normalization='standardization',
    window_sampling_strategy='sequential'
)
args_task = SimpleNamespace()

try:
    # 空数据应该产生警告
    dataset = Default_dataset(
        data=np.array([]), 
        metadata={}, 
        args_data=args_data, 
        args_task=args_task
    )
    assert len(dataset) == 0, '空数据集长度应为 0'
    print('✅ 空数据集边界情况测试通过')
except Exception as e:
    print(f'⚠️  空数据集处理: {e}')
"

# 归一化验证测试
python -c "
import numpy as np
from types import SimpleNamespace
from src.data_factory.dataset_task.Default_dataset import Default_dataset

# 测试无效归一化参数
args_data = SimpleNamespace(
    window_size=10,
    normalization='invalid_method',
    window_sampling_strategy='sequential'
)
args_task = SimpleNamespace()

try:
    dataset = Default_dataset(
        data=np.random.randn(100, 1),
        metadata={},
        args_data=args_data,
        args_task=args_task
    )
    # 应该在 _normalize_window 中抛出错误
    print('❌ 应该捕获无效归一化方法')
except ValueError as e:
    if '不支持的归一化方法' in str(e) or 'Unknown normalization' in str(e):
        print('✅ 归一化参数验证测试通过')
    else:
        print(f'⚠️  错误消息不清晰: {e}')
"

# 完整的单元测试
python -m pytest test/test_pipeline_resource_management.py -v
```

## Expected Results

1. **成功条件**:
   - 所有 validation commands 通过
   - 长时间运行后内存占用稳定（没有持续增长）
   - 异常情况下 HDF5 文件句柄被正确释放
   - 配置错误时提供清晰的错误消息

2. **验证方法**:
   - 使用 `lsof` 或类似工具检查进程打开的文件句柄数
   - 运行多次迭代后验证内存占用是否稳定
   - 故意触发异常验证 finally 块是否执行

## Notes

- **优先级**: P1（资源清理）和 P2（边界情况）
- **预估工作量**: 1-1.5 小时
- **风险**: 低（修改主要是添加清理逻辑，不改变核心流程）
- **依赖**: 无（独立修复）
- **审查报告来源**: `.env/素材/5-4/review/6-24/pipeline/orchestration_bugs.md`

## Related Issues

- Bug #1: data_factory.close() 调用不一致（P1）
- Bug #2: stages 配置解析不完整（P1）
- Bug #3: 空数据集和单一类别情况处理不足（P2）
- Bug #4: 归一化方法缺少验证（P2）
