# 推荐执行顺序

## Phase A：安装与边界冻结

```text
GEN26-000  Method/Loss cards
GEN26-001  Frontier registry
GEN26-002  Shared one-step map interface
```

## Phase B：可落地 one-step / few-step pilot

```text
GEN26-003  OT-NFM
GEN26-004  Transition + cumulative flow
GEN26-005  Euler Mean Flow
```

## Phase C：高风险 exploratory

```text
GEN26-006  W-Flow / Drifting toy-only
GEN26-007  Equivariant latent flow
GEN26-008  DiM-TS / real SSM claim audit
```

## Phase D：项目分流与证据门

```text
GEN26-009  CoGenCast / physical-field project cards
GEN26-010  Frontier promotion gate
GEN26-011  Stage-aware frontier pilot runner
```

## Phase E：最终可运行 smoke 闭环

```text
GEN26-012  Frontier E2E dummy pilot
```

最终目标不是“10 个方法都进入主表”，而是：

```text
10 个方法都有明确集成级别；
至少 OT-NFM、Transition Flow、EMF 能完成 dummy train/sample/eval/paperpack；
W-Flow/Drifting 有 toy evidence；
CoGenCast/physical-field 有隔离 project card；
所有 claim 被 promotion gate 约束。
```
