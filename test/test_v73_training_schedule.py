"""v7.3 G1 training schedule: scheduler string form, cosine warmup, label smoothing."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.task_factory.Components.loss import get_loss_fn
from src.task_factory.Default_task import Default_task


def _task(scheduler, warmup=0, smoothing=0.0, max_epochs=20, lr=0.1):
    task = Default_task(
        network=nn.Linear(3, 4),
        args_data=SimpleNamespace(),
        args_model=SimpleNamespace(),
        args_task=SimpleNamespace(
            name="classification",
            loss="CE",
            metrics=["acc"],
            optimizer="sgd",
            lr=lr,
            scheduler=scheduler,
            warmup_epochs=warmup,
            label_smoothing=smoothing,
            max_epochs=max_epochs,
        ),
        args_trainer=SimpleNamespace(gpus=0),
        args_environment=SimpleNamespace(),
        metadata={
            1: {"Name": "Dummy_Data", "Label": 0},
            2: {"Name": "Dummy_Data", "Label": 1},
        },
    )
    # configure_optimizers reads trainer.max_epochs first; attach a detached
    # stub because the LightningModule.trainer property raises while detached.
    task._trainer = SimpleNamespace(max_epochs=max_epochs)
    return task


def _lr_curve(task, epochs):
    optimizers, schedulers = task.configure_optimizers()
    optimizer = optimizers[0]
    scheduler = schedulers[0]["scheduler"]
    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(epochs):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])
    return lrs


def test_scheduler_absent_keeps_plain_optimizer() -> None:
    result = _task(None).configure_optimizers()
    assert isinstance(result, torch.optim.Optimizer)


def test_cosine_string_matches_mapping_form() -> None:
    string_lrs = _lr_curve(_task("cosine"), 6)
    mapping_lrs = _lr_curve(_task({"name": "cosine", "options": {}}), 6)
    assert string_lrs == mapping_lrs
    base, span = 0.1, 20
    assert string_lrs == pytest.approx(
        [base * 0.5 * (1 + math.cos(math.pi * e / span)) for e in range(7)]
    )


def test_cosine_warmup_curve_is_linear_then_continuous_cosine() -> None:
    lrs = _lr_curve(_task("cosine", warmup=5), 12)
    base, warmup, horizon = 0.1, 5, 20
    warmup_phase = [base * (1 / warmup + (1 - 1 / warmup) * e / warmup) for e in range(warmup)]
    cosine_phase = [
        base * 0.5 * (1 + math.cos(math.pi * (e - warmup) / (horizon - warmup)))
        for e in range(warmup, 13)
    ]
    assert lrs == pytest.approx(warmup_phase + cosine_phase)
    # The handoff is continuous: the epoch before and after the milestone differ,
    # while the milestone itself starts the annealing from the full base lr.
    assert lrs[4] == pytest.approx(base * (1 / warmup + (1 - 1 / warmup) * 4 / warmup))
    assert lrs[5] == pytest.approx(base)
    optimizers, schedulers = _task("cosine", warmup=5).configure_optimizers()
    assert isinstance(schedulers[0]["scheduler"], torch.optim.lr_scheduler.SequentialLR)


def test_warmup_rejects_invalid_requests() -> None:
    with pytest.raises(ValueError, match="cosine epoch"):
        _task("cosine", warmup=20).configure_optimizers()
    with pytest.raises(ValueError, match="non-negative integer"):
        _task("cosine", warmup=2.5).configure_optimizers()
    with pytest.raises(ValueError, match="cosine scheduler only"):
        _task({"name": "step", "options": {}}, warmup=1).configure_optimizers()
    with pytest.raises(ValueError, match="non-empty scheduler name"):
        _task("  ").configure_optimizers()
    with pytest.raises(ValueError, match="requires task.scheduler"):
        _task(None, warmup=1).configure_optimizers()


def test_label_smoothing_ce_matches_manual_formula() -> None:
    torch.manual_seed(3)
    logits = torch.randn(6, 4)
    labels = torch.randint(0, 4, (6,))
    smoothing = 0.1
    smoothed = get_loss_fn("CE", label_smoothing=smoothing)(logits, labels)
    log_probs = torch.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(1, labels[:, None]).squeeze(1)
    spread = -log_probs.mean(dim=-1)
    assert smoothed.item() == pytest.approx(
        ((1 - smoothing) * nll + smoothing * spread).mean().item(), rel=1e-6
    )
    # On confidently correct predictions smoothing strictly raises the floor:
    # the uniform tail contributes a positive term where plain CE is ~0.
    confident = 6.0 * torch.nn.functional.one_hot(labels, num_classes=4).float()
    assert get_loss_fn("CE", label_smoothing=smoothing)(confident, labels).item() > (
        torch.nn.functional.cross_entropy(confident, labels).item()
    )


def test_label_smoothing_contract_failures() -> None:
    with pytest.raises(ValueError, match=r"task.loss=CE only"):
        get_loss_fn("MSE", label_smoothing=0.1)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        get_loss_fn("CE", label_smoothing=1.0)
    task = _task(None, smoothing=0.1)
    assert task.loss_fn.label_smoothing == pytest.approx(0.1)
