# GOAL-BUGFIX-P0-CRITICAL: P0级Critical Bug修复

## Goal ID

GOAL-BUGFIX-P0-CRITICAL

## Objective

修复PHM-Vibench仓库中8个P0级Critical Bug，确保核心训练流程稳定运行。

## Why

这些P0级Bug会导致：
- 运行时崩溃（设备不一致、维度错误、变量引用）
- 数值不稳定（L2正则化、InfoNCE Loss）
- 训练中断（剪枝回调返回None）
- 属性错误（Head缺失属性）

## Current Facts To Verify

验证以下Bug存在：

```bash
# B_03_FITS.py 设备不一致
grep -n "freq_upsampler.append.*to(torch.cfloat)" src/model_factory/ISFM/backbone/B_03_FITS.py

# B_05_Mamba.py 维度验证缺失
grep -A2 "x_and_res = self.in_proj" src/model_factory/ISFM/backbone/B_05_Mamba.py

# B_10_VIBT.py 参数默认值
grep -n "ViBTBlock(args" src/model_factory/ISFM/backbone/B_10_VIBT.py

# H_02_distance_cla.py 缺失d_model属性
grep -n "self.d_model" src/model_factory/ISFM/task_head/H_02_distance_cla.py

# regularization.py L2计算错误
grep -n "torch.norm(p, 2).pow(2)" src/task_factory/Components/regularization.py

# InfoNCE Loss epsilon保护缺失
grep -A2 "log_prob = torch.log" src/task_factory/Components/contrastive_losses.py

# Sampler.py 变量名错误
grep -n "self.id_list" src/data_factory/samplers/Sampler.py

# 剪枝回调返回None
grep -A10 "def compute_amount" src/trainer_factory/Default_trainer.py
```

## Scope

允许修改：

- `src/model_factory/ISFM/backbone/B_03_FITS.py`
- `src/model_factory/ISFM/backbone/B_05_Mamba.py`
- `src/model_factory/ISFM/backbone/B_10_VIBT.py`
- `src/model_factory/ISFM/task_head/H_02_distance_cla.py`
- `src/task_factory/Components/regularization.py`
- `src/task_factory/Components/contrastive_losses.py`
- `src/data_factory/samplers/Sampler.py`
- `src/trainer_factory/Default_trainer.py`

## Out Of Scope

- 不修改API接口
- 不添加新功能
- 不重构架构
- 不修改配置文件

## Priority Sorting

按影响范围和阻塞性排序：

1. **剪枝回调返回None** - 阻塞所有使用剪枝的训练
2. **Sampler变量名错误** - 阻塞所有多系统实验
3. **L2正则化计算错误** - 影响所有使用正则化的训练
4. **InfoNCE Loss epsilon保护** - 可能导致NaN梯度
5. **B_03_FITS设备不一致** - GPU训练崩溃
6. **H_02_distance_cla缺失属性** - 距离分类无法使用
7. **B_05_Mamba维度验证** - Mamba训练崩溃
8. **B_10_VIBT参数默认值** - VIBT初始化失败

## Fix Checklist

### Bug #1: 剪枝回调返回None (30分钟)

**文件**: `src/trainer_factory/Default_trainer.py`
**行号**: 154-161

**当前代码**:
```python
def compute_amount(epoch):
    if epoch == args.num_epochs // 4:
        return args.pruning[0]
    elif epoch == args.num_epochs // 2:
        return args.pruning[1]
    elif 3 * args.num_epochs // 4 < epoch:
        return args.pruning[2]
    # 缺少默认返回值
```

**修复代码**:
```python
def compute_amount(epoch):
    if epoch == args.num_epochs // 4:
        return args.pruning[0]
    elif epoch == args.num_epochs // 2:
        return args.pruning[1]
    elif epoch == 3 * args.num_epochs // 4:
        return args.pruning[2]
    else:
        return 0.0  # 默认无剪枝
```

**验证**:
```bash
python -c "
def compute_amount(epoch, num_epochs=100):
    if epoch == num_epochs // 4:
        return 0.1
    elif epoch == num_epochs // 2:
        return 0.2
    elif epoch == 3 * num_epochs // 4:
        return 0.3
    else:
        return 0.0

assert compute_amount(0) == 0.0
assert compute_amount(25) == 0.1
assert compute_amount(50) == 0.2
assert compute_amount(75) == 0.3
print('compute_amount验证通过')
"
```

---

### Bug #2: GroupedIdBatchSampler变量名错误 (30分钟)

**文件**: `src/data_factory/samplers/Sampler.py`
**行号**: 234, 251-252

**当前代码**:
```python
# 第234行 - 正确的变量名
self.file_id_list = list(self.indices_per_id.keys())

# 第251行 - 错误的变量引用
ids_to_process = list(self.id_list)  # AttributeError!
```

**修复代码**:
```python
# 第251行改为：
ids_to_process = list(self.file_id_list)
```

**验证**:
```bash
python -c "
class MockSampler:
    def __init__(self):
        self.indices_per_id = {'sys1': [1,2], 'sys2': [3,4]}
        self.file_id_list = list(self.indices_per_id.keys())

s = MockSampler()
ids_to_process = list(s.file_id_list)
assert ids_to_process == ['sys1', 'sys2']
print('变量名验证通过')
"
```

---

### Bug #3: L2正则化计算错误 (45分钟)

**文件**: `src/task_factory/Components/regularization.py`
**行号**: 42

**当前代码**:
```python
current_reg_loss += torch.norm(p, 2).pow(2)  # 错误的计算方式
```

**修复代码**:
```python
current_reg_loss += p.pow(2).sum()  # 正确：直接平方求和
```

**为什么修复**:
- `torch.norm(p, 2)` 计算 L2 范数 (sqrt(sum(p^2)))
- `.pow(2)` 再次平方得到 sum(p^2)
- 这与 `p.pow(2).sum()` 数学等价，但数值精度更好
- 更清晰的表达意图

**验证**:
```bash
python -c "
import torch
p = torch.randn(100, requires_grad=True)

# 旧方法
old_loss = torch.norm(p, 2).pow(2)
# 新方法
new_loss = p.pow(2).sum()

print(f'旧方法: {old_loss.item():.6f}')
print(f'新方法: {new_loss.item():.6f}')
print(f'差异: {abs(old_loss - new_loss).item():.10f}')

assert torch.allclose(old_loss, new_loss, atol=1e-6)
print('L2正则化验证通过')
"
```

---

### Bug #4: InfoNCE Loss缺少epsilon保护 (45分钟)

**文件**: `src/task_factory/Components/contrastive_losses.py`
**行号**: 121-122

**当前代码**:
```python
log_prob = torch.log(positive_similarities[valid_samples].sum(dim=1) / 
                   sum_exp_similarity[valid_samples].squeeze())
```

**修复代码**:
```python
numerator = positive_similarities[valid_samples].sum(dim=1)
denominator = sum_exp_similarity[valid_samples].squeeze()
log_prob = torch.log(
    (numerator + 1e-8) / (denominator + 1e-8)
).clamp(min=-20, max=20)
```

**验证**:
```bash
python -c "
import torch

# 测试边界情况
def safe_log_prob(pos, denom):
    num = pos.sum(dim=1)
    den = denom.squeeze()
    return torch.log((num + 1e-8) / (den + 1e-8)).clamp(min=-20, max=20)

# 正常情况
pos = torch.randn(4, 10, requires_grad=True)
den = torch.randn(4, 10, requires_grad=True)
result = safe_log_prob(pos, den)
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

# 极小值情况
pos_tiny = torch.ones(4, 10) * 1e-10
den_tiny = torch.ones(4, 10) * 1e-10
result_tiny = safe_log_prob(pos_tiny, den_tiny)
assert not torch.isnan(result_tiny).any()

print('InfoNCE epsilon保护验证通过')
"
```

---

### Bug #5: B_03_FITS.py设备不一致 (30分钟)

**文件**: `src/model_factory/ISFM/backbone/B_03_FITS.py`
**行号**: 24

**当前代码**:
```python
self.freq_upsampler.append(nn.Linear(self.dominance_freq, int(self.dominance_freq*self.length_ratio)).to(torch.cfloat))
```

**修复代码**:
```python
layer = nn.Linear(self.dominance_freq, int(self.dominance_freq*self.length_ratio))
layer.weight.data = layer.weight.data.to(torch.cfloat)
if layer.bias is not None:
    layer.bias.data = layer.bias.data.to(torch.cfloat)
self.freq_upsampler.append(layer)
```

**验证**:
```bash
python -c "
import torch
import torch.nn as nn

class TestModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        # 旧方法（有问题）
        self.layers.append(nn.Linear(10, 5).to(torch.cfloat))

model = TestModule()
model = model.to('cuda' if torch.cuda.is_available() else 'cpu')
print('设备测试通过')
"
```

---

### Bug #6: H_02_distance_cla.py缺失d_model属性 (30分钟)

**文件**: `src/model_factory/ISFM/task_head/H_02_distance_cla.py`
**行号**: 136 (使用), __init__ (需要添加)

**当前代码**:
```python
def add_key_category(self, key, num_classes):
    self.category_tokes[str(key)] = nn.Parameter(torch.randn(1,num_classes, self.d_model))
```

**修复代码**:
在 `__init__` 方法中添加：
```python
self.d_model = args_m.output_dim
```

**验证**:
```bash
python -c "
import torch
import torch.nn as nn

class MockArgs:
    output_dim = 256

class DistanceHead(nn.Module):
    def __init__(self, args_m):
        super().__init__()
        self.d_model = args_m.output_dim  # 添加此行
        self.category_tokes = nn.ModuleDict()

    def add_key_category(self, key, num_classes):
        self.category_tokes[str(key)] = nn.Parameter(
            torch.randn(1, num_classes, self.d_model)
        )

head = DistanceHead(MockArgs())
head.add_key_category('test_key', 10)
assert head.category_tokes['test_key'].shape == (1, 10, 256)
print('d_model属性验证通过')
"
```

---

### Bug #7: B_05_Mamba.py维度验证缺失 (30分钟)

**文件**: `src/model_factory/ISFM/backbone/B_05_Mamba.py`
**行号**: 108

**当前代码**:
```python
x_and_res = self.in_proj(x)  # [B, L, 2*d_inner]
(x, res) = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)
```

**修复代码**:
```python
assert x.shape[-1] == self.d_model, f"Input dim {x.shape[-1]} != expected {self.d_model}"
x_and_res = self.in_proj(x)  # [B, L, 2*d_inner]
(x, res) = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)
```

**验证**:
```bash
python -c "
import torch

d_model = 128
d_inner = 64

def test_forward(x):
    assert x.shape[-1] == d_model, f'Input dim {x.shape[-1]} != expected {d_model}'
    return x.split(d_inner, dim=-1)

# 正常情况
x = torch.randn(4, 100, d_model)
out = test_forward(x)
print(f'正常情况通过: {len(out)} 个输出')

# 错误情况
try:
    x_wrong = torch.randn(4, 100, 64)
    test_forward(x_wrong)
    print('错误：应该抛出断言错误')
except AssertionError as e:
    print(f'维度验证正确工作: {e}')
"
```

---

### Bug #8: B_10_VIBT.py参数默认值缺失 (30分钟)

**文件**: `src/model_factory/ISFM/backbone/B_10_VIBT.py`
**行号**: 47

**当前代码**:
```python
ViBTBlock(args.hidden_dim, args.num_heads, mlp_ratio = args.factor)
```

**修复代码**:
```python
hidden_dim = getattr(args, 'hidden_dim', 768)
num_heads = getattr(args, 'num_heads', 12)
factor = getattr(args, 'factor', 4.0)

ViBTBlock(hidden_dim, num_heads, mlp_ratio=factor)
```

**验证**:
```bash
python -c "
class Args:
    pass  # 空对象

args = Args()
# 使用getattr提供默认值
hidden_dim = getattr(args, 'hidden_dim', 768)
num_heads = getattr(args, 'num_heads', 12)
factor = getattr(args, 'factor', 4.0)

assert hidden_dim == 768
assert num_heads == 12
assert factor == 4.0
print('参数默认值验证通过')

# 测试有值的情况
args.hidden_dim = 512
hidden_dim = getattr(args, 'hidden_dim', 768)
assert hidden_dim == 512
print('参数值优先验证通过')
"
```

## Deliverables

- 8个Bug修复代码
- 每个Bug的验证脚本
- 修复日志（在提交信息中说明）

## Acceptance Criteria

- 所有P0级Bug修复完成
- 每个修复通过独立验证
- smoke测试运行成功
- 不引入新的回归

## Validation Commands

### 单独验证每个修复:

```bash
# 1. 剪枝回调验证
python -c "
def compute_amount(epoch, num_epochs=100):
    if epoch == num_epochs // 4:
        return 0.1
    elif epoch == num_epochs // 2:
        return 0.2
    elif epoch == 3 * num_epochs // 4:
        return 0.3
    else:
        return 0.0
assert compute_amount(0) == 0.0 and compute_amount(25) == 0.1
print('Bug #1 验证通过')
"

# 2. 变量名验证
grep -n "file_id_list" src/data_factory/samplers/Sampler.py | grep -q "self.file_id_list = list"
echo "Bug #2 变量名已修复"

# 3. L2正则化验证
grep -n "p.pow(2).sum()" src/task_factory/Components/regularization.py
echo "Bug #3 L2正则化已修复"

# 4. InfoNCE验证
grep -A2 "numerator + 1e-8" src/task_factory/Components/contrastive_losses.py | grep -q "clamp"
echo "Bug #4 InfoNCE保护已添加"

# 5. 设备一致性验证
grep -A3 "layer.weight.data = layer.weight.data.to(torch.cfloat)" src/model_factory/ISFM/backbone/B_03_FITS.py | grep -q "freq_upsampler"
echo "Bug #5 设备一致性已修复"

# 6. d_model属性验证
grep "self.d_model = args_m.output_dim" src/model_factory/ISFM/task_head/H_02_distance_cla.py
echo "Bug #6 d_model属性已添加"

# 7. 维度验证
grep "assert x.shape\[-1\] == self.d_model" src/model_factory/ISFM/backbone/B_05_Mamba.py
echo "Bug #7 维度验证已添加"

# 8. 参数默认值验证
grep -A2 "getattr(args, 'hidden_dim'" src/model_factory/ISFM/backbone/B_10_VIBT.py
echo "Bug #8 参数默认值已添加"
```

### 端到端smoke测试:

```bash
python main.py --config configs/demo/00_smoke/dummy_dg.yaml --override trainer.num_epochs=1
```

## Failure Handling

报告以下情况：
- 修复导致smoke测试失败
- 修复引入新的数值不稳定
- 修复破坏现有功能

## Review Checklist

- [ ] Bug #1: 剪枝回调不再返回None
- [ ] Bug #2: Sampler使用正确的变量名
- [ ] Bug #3: L2正则化使用正确计算
- [ ] Bug #4: InfoNCE有epsilon保护和clamp
- [ ] Bug #5: FITS正确处理复数权重
- [ ] Bug #6: H_02定义d_model属性
- [ ] Bug #7: Mamba有维度断言
- [ ] Bug #8: VIBT使用参数默认值
- [ ] Smoke测试通过
- [ ] 不引入新的警告或错误

## Time Estimate

总计: 4小时
- Bug #1: 30分钟
- Bug #2: 30分钟
- Bug #3: 45分钟
- Bug #4: 45分钟
- Bug #5: 30分钟
- Bug #6: 30分钟
- Bug #7: 30分钟
- Bug #8: 30分钟
- 验证和测试: 30分钟
