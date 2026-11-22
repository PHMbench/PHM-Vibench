from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torchmetrics import Metric

from phmfactory.task_semantics import (
    normalize_loss_name,
    validate_loss_metric_contract,
)
from src.task_factory import register_task

from .Components.gradient_constraints import FisherGradientConstraint
from .Components.loss import compute_task_loss, get_loss_fn
from .Components.metrics import get_metrics, prepare_metric_inputs
from .Components.regularization import calculate_regularization


def _metric_log_key(metric_key: str, data_name: str) -> str:
    """Use the same Name-level key for metric logging and publication checks."""
    return f"{metric_key}_{data_name}"


@register_task("Default_task", "Default_task")
class Default_task(pl.LightningModule):
    """General Lightning task with explicit objective and metric semantics."""

    def __init__(
        self,
        network: nn.Module,
        args_data: Any,
        args_model: Any,
        args_task: Any,
        args_trainer: Any,
        args_environment: Any,
        metadata: Any,
    ):
        super().__init__()

        # Device placement belongs exclusively to Trainer Factory. Task
        # construction preserves the model returned by Model Factory.
        self.network = network
        self.args_task = args_task
        self.args_model = args_model
        self.args_data = args_data
        self.metadata = metadata
        self.args_trainer = args_trainer
        self.args_environment = args_environment

        configured_task_id = getattr(
            args_task,
            "model_task_id",
            getattr(args_task, "name", None),
        )
        if not isinstance(configured_task_id, str) or not configured_task_id.strip():
            raise ValueError(
                "task.model_task_id or task.name must explicitly identify the "
                "model task head"
            )
        self.model_task_id = configured_task_id.strip()

        gradient_constraint = getattr(self.args_task, "gradient_constraint", None)
        self.gradient_constraint = None
        if gradient_constraint:
            if isinstance(gradient_constraint, dict):
                constraint_name = gradient_constraint.get("name")
                epsilon = gradient_constraint.get("epsilon", 2.0)
            else:
                constraint_name = getattr(gradient_constraint, "name", None)
                epsilon = getattr(gradient_constraint, "epsilon", 2.0)
            if str(constraint_name).lower() != "fic":
                raise ValueError(
                    f"unsupported task.gradient_constraint.name {constraint_name!r}"
                )
            if str(getattr(self.args_task, "loss", "")).upper() != "CE":
                raise ValueError("FIC gradient_constraint currently requires task.loss=CE")
            self.gradient_constraint = FisherGradientConstraint(epsilon=float(epsilon))

        self.loss_name = normalize_loss_name(self.args_task.loss)
        self.label_smoothing = float(getattr(self.args_task, "label_smoothing", 0.0) or 0.0)
        self.metric_names = validate_loss_metric_contract(
            self.loss_name,
            self.args_task.metrics,
        )
        self.loss_fn = get_loss_fn(self.loss_name, label_smoothing=self.label_smoothing)
        self.metrics = get_metrics(
            self.metric_names,
            self.metadata,
            loss_name=self.loss_name,
        )

        hparams_dict = {
            **vars(self.args_task),
            **vars(self.args_model),
            **vars(self.args_data),
            **vars(self.args_trainer),
            **vars(self.args_environment),
        }
        self.save_hyperparameters(hparams_dict, ignore=["network", "metadata"])

    def expected_evaluation_metric_keys(
        self,
        dataset_names: tuple[str, ...],
    ) -> set[str]:
        """Require configured estimators for every population declared before test."""
        if not dataset_names:
            raise ValueError("Evaluation requires a non-empty selected test population.")
        return {
            _metric_log_key(f"test_{metric_name}", data_name)
            for data_name in dataset_names
            for metric_name in self.metric_names
        }

    def _resolve_model_task_id(self, batch: Mapping[str, Any]) -> str:
        """Return the configured task head and reject batch-level overrides."""

        if "task_id" not in batch:
            return self.model_task_id

        raw_task_id = batch["task_id"]
        if isinstance(raw_task_id, str):
            observed = [raw_task_id]
        elif isinstance(raw_task_id, (list, tuple)):
            observed = list(raw_task_id)
        else:
            raise TypeError(
                "batch['task_id'] must be a string or a sequence of strings, "
                f"got {type(raw_task_id).__name__}"
            )

        if not observed or any(not isinstance(value, str) for value in observed):
            raise TypeError("batch['task_id'] must contain non-empty string values")
        unique = {value.strip() for value in observed if value.strip()}
        if len(unique) != 1:
            raise ValueError(
                f"one batch cannot mix model task IDs, observed={sorted(unique)}"
            )
        observed_task_id = next(iter(unique))
        if observed_task_id != self.model_task_id:
            raise ValueError(
                "batch task identity conflicts with the configured Task Factory "
                f"semantics: configured={self.model_task_id!r}, "
                f"observed={observed_task_id!r}"
            )
        return self.model_task_id

    def forward(self, batch):
        """Forward one batch through the explicitly configured model task head."""

        if not isinstance(batch, Mapping):
            raise TypeError(f"task batch must be a mapping, got {type(batch).__name__}")
        x = batch["x"]
        file_id = batch["file_id"]
        task_id = self._resolve_model_task_id(batch)
        if getattr(self.network, "requires_physical_metadata", False):
            canonical_fields = (
                "sample_rate_hz",
                "rotation_speed_rpm",
                "load_hp",
            )
            explicit_metadata = {
                field: batch[field] for field in canonical_fields if field in batch
            }
            return self.network(
                x,
                file_id,
                task_id,
                physical_metadata=explicit_metadata or None,
            )
        return self.network(x, file_id, task_id)

    def _compute_loss(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return compute_task_loss(
            self.loss_fn,
            self.loss_name,
            y_hat,
            y,
        )

    def _compute_metrics(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        data_name: str,
        stage: str,
    ) -> Dict[str, Metric]:
        """Update every requested metric over the full stage population.

        TorchMetrics objects remain registered in ``self.metrics``.  Each batch updates
        their state with the estimator-specific prediction representation, while
        Lightning computes and resets the logged objects at the epoch boundary.  This
        avoids averaging batch F1/AUROC values into a different estimator.
        """

        if data_name not in self.metrics:
            available = sorted(self.metrics.keys())
            raise KeyError(
                f"No metric lifecycle exists for dataset Name={data_name!r}; "
                f"available={available}. The batch cannot be evaluated with a "
                "different dataset's metrics."
            )

        metric_values: Dict[str, Metric] = {}
        stage_prefix = f"{stage}_"
        for metric_key, metric_fn in self.metrics[data_name].items():
            if not metric_key.startswith(stage_prefix):
                continue
            metric_name = metric_key[len(stage_prefix) :]
            metric_predictions, metric_target = prepare_metric_inputs(
                metric_name,
                y_hat,
                y,
                loss_name=self.loss_name,
            )
            metric_fn.update(metric_predictions, metric_target)
            metric_values[_metric_log_key(metric_key, data_name)] = metric_fn
        return metric_values

    def _compute_regularization(self) -> Dict[str, torch.Tensor]:
        return calculate_regularization(
            getattr(self.args_task, "regularization", {}),
            self.parameters(),
        )

    @staticmethod
    def _file_id_values(raw_file_ids: Any) -> list[Any]:
        if isinstance(raw_file_ids, torch.Tensor):
            return [value.item() for value in raw_file_ids.view(-1)]
        if isinstance(raw_file_ids, (list, tuple)):
            return list(raw_file_ids)
        return [raw_file_ids]

    def _resolve_batch_identity(
        self,
        batch: Mapping[str, Any],
        batch_size: int,
    ) -> tuple[str, Any, list[Any]]:
        """Require one metadata dataset identity for the complete batch."""

        file_ids = self._file_id_values(batch["file_id"])
        if len(file_ids) not in (1, batch_size):
            raise ValueError(
                "batch['file_id'] must contain one ID or one ID per sample: "
                f"received {len(file_ids)} IDs for batch_size={batch_size}."
            )

        names: list[Any] = []
        dataset_ids: list[Any] = []
        for current_file_id in file_ids:
            try:
                row = self.metadata[current_file_id]
                names.append(row["Name"])
                dataset_ids.append(row["Dataset_id"])
            except (KeyError, IndexError, TypeError) as exc:
                raise KeyError(
                    "Unable to resolve metadata Name and Dataset_id for "
                    f"file_id={current_file_id!r}."
                ) from exc

        unique_names = {str(name) for name in names}
        unique_dataset_ids = {str(dataset_id) for dataset_id in dataset_ids}
        if len(unique_names) != 1 or len(unique_dataset_ids) != 1:
            raise ValueError(
                "one batch cannot mix dataset identities because model heads and "
                "metric states would be ambiguous: "
                f"Names={sorted(unique_names)}, "
                f"Dataset_ids={sorted(unique_dataset_ids)}. Use a "
                "dataset-homogeneous sampler."
            )
        return str(names[0]), dataset_ids[0], file_ids

    def _shared_step(
        self,
        batch: Tuple,
        stage: str,
        task_id=False,
    ) -> Dict[str, Any]:
        del task_id
        if not isinstance(batch, Mapping):
            raise TypeError(f"task batch must be a mapping, got {type(batch).__name__}")

        batch_size = int(batch["x"].shape[0])
        data_name, _, _ = Default_task._resolve_batch_identity(
            self,
            batch,
            batch_size,
        )

        # Preserve the original per-sample file IDs. The task does not rewrite
        # the batch or inject an implicit classification task.
        y_hat = self.forward(batch)

        y = batch["y"]
        loss = self._compute_loss(y_hat, y)

        step_metrics: Dict[str, Any] = {
            f"{stage}_loss": loss,
            f"{stage}_{data_name}_loss": loss,
        }
        step_metrics.update(
            self._compute_metrics(y_hat, y, data_name, stage)
        )

        reg_dict = self._compute_regularization()
        for reg_type, reg_loss_val in reg_dict.items():
            if reg_type != "total":
                step_metrics[f"{stage}_{reg_type}_reg_loss"] = reg_loss_val

        model_auxiliary = {}
        consume_auxiliary = getattr(self.network, "consume_auxiliary_losses", None)
        if callable(consume_auxiliary):
            model_auxiliary = consume_auxiliary()
            if not isinstance(model_auxiliary, dict):
                raise TypeError("network.consume_auxiliary_losses() must return a dict")
            for name, value in model_auxiliary.items():
                if not isinstance(value, torch.Tensor) or value.ndim != 0:
                    raise ValueError(
                        f"model auxiliary loss {name!r} must be a scalar tensor"
                    )
                if not torch.isfinite(value):
                    raise ValueError(f"model auxiliary loss {name!r} is not finite")
                step_metrics[f"{stage}_{name}_loss"] = value

        auxiliary_total = sum(
            model_auxiliary.values(),
            torch.tensor(0.0, device=loss.device),
        )
        total_loss = (
            loss
            + reg_dict.get("total", torch.tensor(0.0, device=loss.device))
            + auxiliary_total
        )
        step_metrics[f"{stage}_total_loss"] = total_loss
        return step_metrics

    def training_step(self, batch: dict, *args, **kwargs) -> torch.Tensor:
        metrics = self._shared_step(batch, "train")
        self._log_metrics(metrics, "train")
        return metrics["train_total_loss"]

    def validation_step(self, batch: dict, *args, **kwargs) -> None:
        metrics = self._shared_step(batch, "val")
        self._log_metrics(metrics, "val")

    def test_step(self, batch: dict, *args, **kwargs) -> None:
        metrics = self._shared_step(batch, "test")
        self._log_metrics(metrics, "test")

    def _log_metrics(self, metrics: Mapping[str, Any], stage: str) -> None:
        metric_objects: dict[str, Metric] = {}
        scalar_values: dict[str, Any] = {}
        for key, value in metrics.items():
            if not key.startswith(stage) or "batch_size" in key:
                continue
            if isinstance(value, Metric):
                metric_objects[key] = value
            else:
                scalar_values[key] = value

        for key, metric in metric_objects.items():
            self.log(
                key,
                metric,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=False,
            )
        if scalar_values:
            self.log_dict(
                scalar_values,
                on_step=stage == "train",
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )

    def configure_optimizers(self):
        optimizer_name = self.args_task.optimizer.lower()
        lr = self.args_task.lr
        weight_decay = getattr(self.args_task, "weight_decay", 0.0)

        # Selective decoupled weight decay: when the network exposes
        # weight_decay_groups and encoder_weight_decay>0, AdamW consumes the
        # model-declared parameter groups (encoders/heads decayed, physical
        # phi/gate/routers at zero). This is the factory's first param-group
        # path; every other configuration takes the historical branches below.
        encoder_weight_decay = float(getattr(self.args_task, "encoder_weight_decay", 0.0) or 0.0)
        f1_star = getattr(self.network, "enable_f1_star", False)
        ext_weight_decay = float(getattr(self.args_task, "v72_ext_weight_decay", 0.01 if f1_star else 0.0))
        if f1_star:
            if optimizer_name != "adamw" or ext_weight_decay != 0.01 or encoder_weight_decay or weight_decay:
                raise ValueError("F1* requires AdamW with v72_ext_weight_decay=0.01 and other decay disabled.")
            groups = self.network.v72_extension_weight_decay_groups(ext_weight_decay)
        elif ext_weight_decay != 0.0:
            raise ValueError("v72_ext_weight_decay requires an F1* model.")
        elif encoder_weight_decay > 0.0:
            groups_fn = getattr(self.network, "weight_decay_groups", None)
            if optimizer_name != "adamw" or not callable(groups_fn):
                raise ValueError("encoder_weight_decay requires AdamW and model parameter groups")
            groups = groups_fn(encoder_weight_decay)
        else:
            groups = None
        if groups is not None:
            grouped = [id(p) for group in groups for p in group["params"]]
            if len(grouped) != len(set(grouped)) or set(grouped) != {id(p) for p in self.parameters()}:
                raise ValueError("Selective weight decay groups must partition the Task parameters")
            optimizer = torch.optim.AdamW(groups, lr=lr)
        elif optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                self.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_name == "sgd":
            momentum = getattr(self.args_task, "momentum", 0.9)
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
            )
        else:
            raise ValueError(f"不支持的优化器: {optimizer_name}")

        scheduler_config = getattr(self.args_task, "scheduler", None)
        if isinstance(scheduler_config, str):
            # v7.3 G1 contract form: `scheduler: "cosine"` selects the same
            # registration as the historical {"name": ..., "options": ...}
            # mapping with empty options; an empty string is a config error.
            if not scheduler_config.strip():
                raise ValueError(
                    "task.scheduler must be a non-empty scheduler name or a "
                    "mapping with a name"
                )
            scheduler_config = {"name": scheduler_config, "options": {}}
        has_scheduler = bool(scheduler_config) and isinstance(scheduler_config, dict) \
            and bool(scheduler_config.get("name"))

        # Per-epoch linear warmup is defined for the cosine schedule only; a
        # fractional, negative, or scheduler-less request fails here instead of
        # being rounded or silently dropped.
        raw_warmup = getattr(self.args_task, "warmup_epochs", 0) or 0
        warmup_epochs = int(raw_warmup)
        if warmup_epochs < 0 or warmup_epochs != raw_warmup:
            raise ValueError(
                f"task.warmup_epochs must be a non-negative integer, got {raw_warmup!r}."
            )
        if warmup_epochs and not has_scheduler:
            raise ValueError("task.warmup_epochs requires task.scheduler to name a scheduler.")
        if not has_scheduler:
            return optimizer

        scheduler_name = scheduler_config["name"].lower()
        scheduler_options = scheduler_config.get("options", {})
        if warmup_epochs and scheduler_name != "cosine":
            raise ValueError(
                f"task.warmup_epochs is defined for the cosine scheduler only, got {scheduler_name!r}."
            )

        if scheduler_name == "reduceonplateau":
            monitor_metric = getattr(self.args_task, "monitor", "val_total_loss")
            patience = scheduler_options.get(
                "patience",
                getattr(self.args_task, "patience", 10) // 2
                if hasattr(self.args_task, "patience")
                else 5,
            )
            factor = scheduler_options.get("factor", 0.1)
            mode = scheduler_options.get("mode", "min")
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=mode,
                factor=factor,
                patience=patience,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": monitor_metric,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        if scheduler_name == "cosine":
            max_epochs = getattr(self.trainer, "max_epochs", None) or getattr(
                self.args_task,
                "max_epochs",
                100,
            )
            horizon = int(scheduler_options.get("T_max", max_epochs) or max_epochs)
            eta_min = scheduler_options.get("eta_min", 0)
            if warmup_epochs >= horizon:
                raise ValueError(
                    f"task.warmup_epochs={warmup_epochs} must leave at least one cosine epoch "
                    f"below the annealing horizon T_max={horizon}."
                )
            if warmup_epochs == 0:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=horizon,
                    eta_min=eta_min,
                )
            else:
                # Linear warmup from base_lr / warmup_epochs to base_lr over the
                # first warmup_epochs epochs, then the unchanged cosine annealing
                # over the remaining horizon; LinearLR reaches 1.0 exactly at the
                # milestone, so the composite curve is continuous there.
                warmup = torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=1.0 / warmup_epochs,
                    total_iters=warmup_epochs,
                )
                anneal = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=horizon - warmup_epochs,
                    eta_min=eta_min,
                )
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    [warmup, anneal],
                    milestones=[warmup_epochs],
                )
        elif scheduler_name == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=scheduler_options.get("step_size", 10),
                gamma=scheduler_options.get("gamma", 0.1),
            )
        else:
            raise ValueError(f"不支持的调度器: {scheduler_name}")

        return [optimizer], [
            {"scheduler": scheduler, "interval": "epoch", "frequency": 1}
        ]

    def on_before_optimizer_step(self, optimizer) -> None:
        del optimizer
        if self.gradient_constraint is None:
            return
        result = self.gradient_constraint.apply(self.parameters())
        self.log(
            "train_fic_norm",
            result.norm,
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "train_fic_scale",
            result.scale,
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
        )
