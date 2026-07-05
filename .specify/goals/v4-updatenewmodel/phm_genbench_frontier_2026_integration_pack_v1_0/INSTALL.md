# 安装指南

## 前提

目标仓库应至少包含：

```text
main.py
src/Pipeline_06_generative.py
src/task_factory/
src/model_factory/
configs/demo/10_generative/
```

## Dry run

```bash
python install_into_vibench.py --repo /path/to/PHM-Vibench --dry-run
```

Dry run 只显示新增路径，不修改仓库。

## Apply

```bash
python install_into_vibench.py --repo /path/to/PHM-Vibench --apply
```

默认不会覆盖现有文件。若同路径存在且内容不同，安装器会停止并报告冲突。

只有在你已经 review 差异后才使用：

```bash
python install_into_vibench.py --repo /path/to/PHM-Vibench --apply --force
```

## 安装后验证

```bash
python validate_package.py --repo /path/to/PHM-Vibench
cd /path/to/PHM-Vibench
python -m scripts.validate_docs
python main.py --config configs/demo/10_generative/dummy_generative_cfm.yaml --preflight-only
```

## 回滚

安装器会在仓库根目录写入：

```text
.phm_frontier_2026_install_manifest.json
```

只删除该 manifest 中 `created=true` 的文件。不要自动删除 `overwritten=true` 的文件，应使用 git 恢复。
