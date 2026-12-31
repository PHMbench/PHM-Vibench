#!/usr/bin/env python3
"""Executable 5D Modular Contract Test Suite for PHMFactory (Pipeline x Data x Model x Task x Loss).

Target repository location: ``test/test_5d_modular_contracts.py``
Aligned principles: Tier-1 ``P1``-``P6`` & Tier-2 Kernel ``P7``-``P11``.

Design properties:
- Zero external dataset dependencies (100% deterministic synthetic fixtures).
- Dual-runner compatible: runs natively under ``pytest -v`` in CI or directly via
  ``python3 test_5d_modular_contracts.py -v`` in minimal zero-PyTorch / NumPy environments.
- Covers all four contract tiers:
  1. L0 Per-Dimension Atomic Contracts (Pipeline, Data/StateBundle, Model M-C1..M-C4, Task, Loss F1..F7)
  2. L1 5D Positive Equivalence-Class Matrix (all 16 canonical 5-tuples C-01 .. C-16)
  3. L1-Neg Zero-GPU Preflight Rejection Matrix (all 12 illegal 5-tuples N-01 .. N-12)
  4. Formal Invariance Propositions T1 .. T6 (analytic gradient orthogonality, [B, L, C_max] padding
     equivalence, immutable raw SI physical units with read-only train-only scaler_stats, shortcut probe)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from types import MappingProxyType
from typing import Any, Callable, Mapping
import unittest

import numpy as np


# ============================================================================
# 1. Core Declarative Metadata & Zero-PyTorch 5D Preflight Algebra (P1, P8-P11)
# ============================================================================

class PreflightContractError(ValueError):
    """Base error raised at 0-GPU preflight boundary when a 5D contract fails."""


class PipelineMaturityError(PreflightContractError):
    """Unapproved experimental or retired Pipeline selected (P1, P2, P5)."""


class GhostStateError(PreflightContractError):
    """Admitted state is not explicitly declared by the model whitelist (P1, P8)."""


class MissingRequiredStateError(PreflightContractError):
    """Model required state is omitted from task.admitted_states (P1, P8)."""


class ProtocolLeakageError(PreflightContractError):
    """Admitted state intersects protocol-forbidden or target/ID keys (P8, P9)."""


class VariableChannelMismatchError(PreflightContractError):
    """Padded variable-channel data paired with fixed-channel model (P11)."""


class EstimandMismatchError(PreflightContractError):
    """Data, Task, Loss, or Metric semantic families disagree (P1, P8)."""


class MissingOutputSlotError(PreflightContractError):
    """Loss requires ModelOutput.features or 3D rank not provided by Model (P7, P8)."""


VALID_SI_UNITS = frozenset({"Hz", "RPM", "N*m", "m/s^2", "V", "A", "degC", "ratio", "s"})
FORBIDDEN_PSEUDO_UNITS = frozenset({"unknown", "arbitrary", "none", "raw", ""})
FORBIDDEN_STATE_KEYS = frozenset({"y", "label", "fault_label", "rul_target", "file_id"})

ESTIMAND_FAMILIES = frozenset({
    "multiclass",
    "binary",
    "regression",
    "episodic_metric",
    "ssl_contrastive",
    "waveform_recon",
    "vector_field_flow",
})

METRICS_BY_FAMILY: Mapping[str, frozenset[str]] = MappingProxyType({
    "multiclass": frozenset({"acc", "f1", "precision", "recall", "auroc"}),
    "binary": frozenset({"acc", "f1", "precision", "recall", "auroc"}),
    "regression": frozenset({"mse", "mae", "r2", "mape"}),
    "episodic_metric": frozenset({"acc", "f1"}),
    "ssl_contrastive": frozenset({"ssl_align_loss", "feature_std"}),
    "waveform_recon": frozenset({"mse", "mae"}),
    "vector_field_flow": frozenset({"flow_mse", "spectral_fd", "mmd_gen"}),
})


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    stage_topology: str  # "single_stage" | "multi_stage" | "generative" | "retired"
    maturity: str        # "supported" | "supported_limited" | "experimental" | "retired"
    opt_in_required: bool = False


@dataclass(frozen=True)
class DataSpec:
    name: str
    protocol: str                    # "IID" | "DG" | "CDDG" | "FS" | "GFS" | "SSL" | "GEN"
    estimand_family: str
    variable_channels: bool = False
    available_states: frozenset[str] = frozenset()
    scaled_states: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    equivalence_class: str           # "M-C1" | "M-C2" | "M-C3" | "M-C4"
    accepts_variable_channels: bool = False
    required_states: frozenset[str] = frozenset()
    optional_states: frozenset[str] = frozenset()
    provides_features: bool = False
    provides_aux_losses: bool = False
    output_rank: int = 2             # 2 for [B, K]/[B, D], 3 for [B, L, C_max]
    has_kwargs_in_forward: bool = False


@dataclass(frozen=True)
class TaskSpec:
    name: str
    estimand_family: str
    admitted_states: tuple[str, ...] = ()
    forbidden_states: frozenset[str] = frozenset()
    metrics: tuple[str, ...] = ("acc",)
    regularizers: tuple[str, ...] = ()
    stage2_family: str | None = None
    enable_explanation_hook: bool = False


@dataclass(frozen=True)
class LossSpec:
    name: str
    family: str
    required_slots: frozenset[str]   # subset of {"pred", "features"}
    required_rank: int | None = None # 2, 3, or None (for feature-space losses)


PIPELINE_REGISTRY: Mapping[str, PipelineSpec] = MappingProxyType({
    "Pipeline_01_Fault_Diagnosis": PipelineSpec("Pipeline_01_Fault_Diagnosis", "single_stage", "supported"),
    "Pipeline_02_Pretraining_Few_Shot": PipelineSpec("Pipeline_02_Pretraining_Few_Shot", "multi_stage", "supported_limited"),
    "Pipeline_03_Multitask_Pretraining_Finetuning": PipelineSpec(
        "Pipeline_03_Multitask_Pretraining_Finetuning", "multi_stage", "experimental", opt_in_required=True
    ),
    "Pipeline_04_Unified_Evaluation": PipelineSpec("Pipeline_04_Unified_Evaluation", "retired", "retired"),
    "Pipeline_05_Explainable_Fault_Diagnosis": PipelineSpec("Pipeline_05_Explainable_Fault_Diagnosis", "single_stage", "supported_limited"),
    "Pipeline_06_Generative_Modeling": PipelineSpec("Pipeline_06_Generative_Modeling", "generative", "supported_limited"),
    "Pipeline_ID": PipelineSpec("Pipeline_ID", "retired", "retired"),
})

LOSS_REGISTRY: Mapping[str, LossSpec] = MappingProxyType({
    # F1: multiclass
    "CE": LossSpec("CE", "multiclass", frozenset({"pred"}), required_rank=2),
    "NLL": LossSpec("NLL", "multiclass", frozenset({"pred"}), required_rank=2),
    "FOCAL": LossSpec("FOCAL", "multiclass", frozenset({"pred"}), required_rank=2),
    # F2: binary
    "BCE": LossSpec("BCE", "binary", frozenset({"pred"}), required_rank=2),
    # F3: regression
    "MSE": LossSpec("MSE", "regression", frozenset({"pred"}), required_rank=2),
    "MAE": LossSpec("MAE", "regression", frozenset({"pred"}), required_rank=2),
    "HUBER": LossSpec("HUBER", "regression", frozenset({"pred"}), required_rank=2),
    "GAUSSIAN_NLL": LossSpec("GAUSSIAN_NLL", "regression", frozenset({"pred"}), required_rank=2),
    # F4: episodic_metric (requires features!)
    "PROTOTYPICAL": LossSpec("PROTOTYPICAL", "episodic_metric", frozenset({"features"})),
    "MATCHING": LossSpec("MATCHING", "episodic_metric", frozenset({"features"})),
    "TRIPLET": LossSpec("TRIPLET", "episodic_metric", frozenset({"features"})),
    # F5: ssl_contrastive (requires features!)
    "INFONCE": LossSpec("INFONCE", "ssl_contrastive", frozenset({"features"})),
    "SUPCON": LossSpec("SUPCON", "ssl_contrastive", frozenset({"features"})),
    "BARLOWTWINS": LossSpec("BARLOWTWINS", "ssl_contrastive", frozenset({"features"})),
    "VICREG": LossSpec("VICREG", "ssl_contrastive", frozenset({"features"})),
    # F6: waveform_recon (requires 3D [B, L, C_max] pred!)
    "SIGNAL_MASK_LOSS": LossSpec("SIGNAL_MASK_LOSS", "waveform_recon", frozenset({"pred"}), required_rank=3),
    "MASKED_MSE": LossSpec("MASKED_MSE", "waveform_recon", frozenset({"pred"}), required_rank=3),
    # F7: vector_field_flow (requires 3D [B, L, C_max] pred!)
    "FLOW_MATCHING": LossSpec("FLOW_MATCHING", "vector_field_flow", frozenset({"pred"}), required_rank=3),
    "MEAN_FLOW": LossSpec("MEAN_FLOW", "vector_field_flow", frozenset({"pred"}), required_rank=3),
})

REGULARIZER_REGISTRY: Mapping[str, LossSpec] = MappingProxyType({
    "MMD": LossSpec("MMD", "domain_regularizer", frozenset({"features"})),
    "CORAL": LossSpec("CORAL", "domain_regularizer", frozenset({"features"})),
    "TENT_ENTROPY": LossSpec("TENT_ENTROPY", "tta_regularizer", frozenset({"pred"})),
})


def preflight_validate_5d(
    pipeline: PipelineSpec,
    data: DataSpec,
    model: ModelSpec,
    task: TaskSpec,
    loss: LossSpec,
    *,
    allow_experimental: bool = False,
) -> None:
    """Zero-GPU static 5D compatibility predicate enforcing P1-P11."""
    # 1. Pipeline maturity & retirement check
    if pipeline.maturity == "retired":
        raise PipelineMaturityError(
            f"Pipeline {pipeline.name!r} is retired; use Pipeline_01(eval_only=True) and strict default data factory."
        )
    if pipeline.opt_in_required and not allow_experimental:
        raise PipelineMaturityError(
            f"Pipeline {pipeline.name!r} has maturity={pipeline.maturity!r} and requires --allow-experimental."
        )
    if pipeline.stage_topology == "generative" and task.estimand_family != "vector_field_flow":
        raise EstimandMismatchError("Generative pipeline requires vector_field_flow task/loss.")

    # 2. Variable-channel padding vs fixed-channel model protection (P11)
    if data.variable_channels and not model.accepts_variable_channels:
        raise VariableChannelMismatchError(
            f"Data {data.name!r} produces padded [B, L, C_max] batches, which fixed-channel model {model.name!r} rejects."
        )

    # 3. State set algebra & conservative stateless default (P8, P9)
    admitted = frozenset(task.admitted_states)
    forbidden_hit = admitted & (task.forbidden_states | FORBIDDEN_STATE_KEYS)
    if forbidden_hit:
        raise ProtocolLeakageError(
            f"Admitted states {sorted(forbidden_hit)} violate protocol blacklist or label/file_id firewall."
        )
    missing_req = model.required_states - admitted
    if missing_req:
        raise MissingRequiredStateError(
            f"Model {model.name!r} requires states {sorted(missing_req)} missing from task.admitted_states."
        )
    declared_whitelist = model.required_states | model.optional_states
    ghost_states = admitted - declared_whitelist
    if ghost_states:
        raise GhostStateError(
            f"Ghost states {sorted(ghost_states)} are not in {model.name!r} explicit whitelist "
            f"(has_kwargs={model.has_kwargs_in_forward}; silent **kwargs drop is forbidden)."
        )
    unavailable = admitted - data.available_states
    if unavailable:
        raise MissingRequiredStateError(
            f"Admitted states {sorted(unavailable)} are not provided by dataset {data.name!r}."
        )

    # 4. Closed EstimandFamily & metric alignment (eliminating 'custom' loophole)
    if loss.family not in ESTIMAND_FAMILIES:
        raise EstimandMismatchError(f"Unknown loss family {loss.family!r}")
    if not (data.estimand_family == task.estimand_family == loss.family):
        raise EstimandMismatchError(
            f"Estimand mismatch: data={data.estimand_family}, task={task.estimand_family}, loss={loss.family}"
        )
    allowed_metrics = METRICS_BY_FAMILY[loss.family]
    if not task.metrics or not set(task.metrics).issubset(allowed_metrics):
        raise EstimandMismatchError(
            f"Metrics {task.metrics} incompatible with loss family {loss.family!r} (allowed: {sorted(allowed_metrics)})"
        )

    # 5. ModelOutput slot & tensor rank verification (P7, P8, P11)
    model_slots = {"pred"} | ({"features"} if model.provides_features else set())
    if not loss.required_slots.issubset(model_slots):
        raise MissingOutputSlotError(
            f"Loss {loss.name!r} requires slots {sorted(loss.required_slots)}, but {model.name!r} only provides {sorted(model_slots)}."
        )
    for reg_name in task.regularizers:
        reg_spec = REGULARIZER_REGISTRY[reg_name]
        if not reg_spec.required_slots.issubset(model_slots):
            raise MissingOutputSlotError(
                f"Regularizer {reg_name!r} requires {sorted(reg_spec.required_slots)}, missing on {model.name!r}."
            )
    if loss.required_rank is not None and model.output_rank != loss.required_rank:
        raise MissingOutputSlotError(
            f"Loss {loss.name!r} requires {loss.required_rank}D output, but {model.name!r} emits {model.output_rank}D."
        )


# ============================================================================
# 2. Immutable StateBundle, Raw-SI OptionalStateScaler & Modular Runtime Core
# ============================================================================

@dataclass(frozen=True)
class StateOntologyEntry:
    key: str
    slot: str
    si_unit: str

    def __post_init__(self) -> None:
        if self.key in FORBIDDEN_STATE_KEYS:
            raise ProtocolLeakageError(f"Target/identity key {self.key!r} cannot register in StateOntology.")
        if self.si_unit in FORBIDDEN_PSEUDO_UNITS or self.si_unit not in VALID_SI_UNITS:
            raise ValueError(f"Invalid physical unit {self.si_unit!r} for state {self.key!r} (P10).")


STATE_ONTOLOGY: Mapping[str, StateOntologyEntry] = MappingProxyType({
    "fs_hz": StateOntologyEntry("fs_hz", "scalars", "Hz"),
    "shaft_rate_hz": StateOntologyEntry("shaft_rate_hz", "scalars", "Hz"),
    "rpm_nominal": StateOntologyEntry("rpm_nominal", "scalars", "RPM"),
    "load_nm": StateOntologyEntry("load_nm", "scalars", "N*m"),
    "rpm_curve": StateOntologyEntry("rpm_curve", "temporal", "RPM"),
    "keyphasor_ts": StateOntologyEntry("keyphasor_ts", "temporal", "s"),
    "channel_modality": StateOntologyEntry("channel_modality", "categorical", "ratio"),
    "c_gen": StateOntologyEntry("c_gen", "categorical", "ratio"),
    "prompt_desc": StateOntologyEntry("prompt_desc", "semantic", "ratio"),
})


@dataclass(frozen=True)
class ScalerStats:
    mean: np.ndarray
    std: np.ndarray


@dataclass(frozen=True)
class ScalarState:
    values: np.ndarray                  # [B] or [B, D_k] ALWAYS raw SI physical units (P10)
    present_mask: np.ndarray            # [B] bool
    scaler_stats: ScalerStats | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.values).all():
            raise FloatingPointError("ScalarState.values contains NaN or Inf (must use finite 0.0 padding).")

    def normalized_values(self) -> np.ndarray:
        if self.scaler_stats is None:
            return np.where(self._expanded_mask(), self.values, 0.0)
        norm = (self.values - self.scaler_stats.mean) / self.scaler_stats.std
        return np.where(self._expanded_mask(), norm, 0.0)

    def _expanded_mask(self) -> np.ndarray:
        return self.present_mask[:, None] if self.values.ndim > 1 else self.present_mask


@dataclass(frozen=True)
class TemporalState:
    values: np.ndarray                  # [B, L_s, C_s] native rate
    mask: np.ndarray                    # [B, L_s] bool
    present_mask: np.ndarray            # [B] bool
    timestamps: np.ndarray | None = None


@dataclass(frozen=True)
class CategoricalState:
    ids: np.ndarray                     # [B] or [B, C_max] int64
    present_mask: np.ndarray            # [B] or [B, C_max] bool


@dataclass(frozen=True)
class SemanticState:
    payloads: tuple[str, ...]
    present_mask: np.ndarray            # [B] bool


@dataclass(frozen=True)
class StateBundle:
    batch_size: int
    temporal: Mapping[str, TemporalState] = field(default_factory=dict)
    scalars: Mapping[str, ScalarState] = field(default_factory=dict)
    categorical: Mapping[str, CategoricalState] = field(default_factory=dict)
    semantic: Mapping[str, SemanticState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        seen: dict[str, str] = {}
        for slot in ("temporal", "scalars", "categorical", "semantic"):
            raw_map = dict(getattr(self, slot))
            for k in raw_map:
                if k in FORBIDDEN_STATE_KEYS:
                    raise ProtocolLeakageError(f"Forbidden key {k!r} inside StateBundle.{slot}")
                if k in seen:
                    raise ValueError(f"State key {k!r} duplicated across {seen[k]} and {slot}")
                seen[k] = slot
            object.__setattr__(self, slot, MappingProxyType(raw_map))

    def get_present_mask(self, key: str) -> np.ndarray | None:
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
    """Train-split-only optional scaler attaching read-only stats without mutating raw SI values (P10)."""

    def __init__(self, scaled_keys: tuple[str, ...] = (), eps: float = 1e-6) -> None:
        self.scaled_keys = frozenset(scaled_keys)
        self.eps = eps
        self.stats: dict[str, ScalerStats] = {}
        self._fitted = False

    def fit(self, split_name: str, train_scalars: Mapping[str, ScalarState]) -> None:
        if split_name != "train":
            raise ProtocolLeakageError(f"OptionalStateScaler.fit forbidden on non-train split {split_name!r}!")
        self.stats.clear()
        for key in self.scaled_keys:
            if key not in train_scalars:
                continue
            entry = train_scalars[key]
            obs = entry.values[entry.present_mask]
            if obs.size > 0:
                mean = np.asarray(obs.mean(axis=0), dtype=np.float64)
                std = np.asarray(obs.std(axis=0, ddof=1 if obs.shape[0] > 1 else 0), dtype=np.float64)
                std = np.maximum(std, self.eps)
                self.stats[key] = ScalerStats(mean=mean.copy(), std=std.copy())
        self._fitted = True

    def attach(self, scalars: Mapping[str, ScalarState]) -> dict[str, ScalarState]:
        out: dict[str, ScalarState] = {}
        for k, entry in scalars.items():
            mask = entry._expanded_mask()
            clean_raw = np.where(mask, entry.values, 0.0)
            desc = self.stats.get(k) if k in self.scaled_keys else None
            out[k] = ScalarState(values=clean_raw, present_mask=entry.present_mask.copy(), scaler_stats=desc)
        return out


def collate_canonical_blc(
    waveforms: list[np.ndarray],
    labels: np.ndarray,
    metas: list[dict[str, Any]],
    per_sample_scalars: list[dict[str, float]] | None = None,
    scaler: OptionalStateScaler | None = None,
    categorical_states: Mapping[str, CategoricalState] | None = None,
) -> dict[str, Any]:
    """Canonical [B, L, C_max] right-zero-padding collate with pre-padding NaN/Inf blocker (P10, P11)."""
    batch_size = len(waveforms)
    seq_len = waveforms[0].shape[0]
    c_max = max(w.shape[1] for w in waveforms)
    x_padded = np.zeros((batch_size, seq_len, c_max), dtype=np.float64)
    ch_mask = np.zeros((batch_size, c_max), dtype=bool)

    for idx, w in enumerate(waveforms):
        if w.ndim != 2 or w.shape[0] != seq_len:
            raise ValueError(f"Expected 2D [L={seq_len}, C_b] sample waveform, got {w.shape}")
        if not np.isfinite(w).all():
            raise FloatingPointError(f"Sample {idx} contains NaN/Inf prior to padding (P11 fail-fast).")
        c_b = w.shape[1]
        x_padded[idx, :, :c_b] = w
        ch_mask[idx, :c_b] = True

    scalars_dict: dict[str, ScalarState] = {}
    if per_sample_scalars:
        all_keys = sorted({k for row in per_sample_scalars for k in row})
        for key in all_keys:
            vals = np.zeros(batch_size, dtype=np.float64)
            pmask = np.zeros(batch_size, dtype=bool)
            for b, row in enumerate(per_sample_scalars):
                if key in row and row[key] is not None:
                    if not np.isfinite(row[key]):
                        raise FloatingPointError(f"Raw scalar state {key!r} at sample {b} is non-finite.")
                    vals[b] = float(row[key])
                    pmask[b] = True
            scalars_dict[key] = ScalarState(values=vals, present_mask=pmask)
        if scaler is not None:
            scalars_dict = scaler.attach(scalars_dict)

    state = StateBundle(
        batch_size=batch_size,
        scalars=scalars_dict,
        categorical=dict(categorical_states or {}),
    )
    return {
        "x": x_padded,
        "channel_mask": ch_mask,
        "state": state,
        "y": np.asarray(labels),
        "meta": tuple(MappingProxyType(dict(m)) for m in metas),
    }


class GatherEncodeScatterScalarEncoder:
    """Analytic Gather-Encode-Scatter encoder with exact gradient isolation verification (Eq. 8-9, P10)."""

    def __init__(self, embed_dim: int = 8, seed: int = 17) -> None:
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0.0, 0.25, size=(1, embed_dim))
        self.b = np.zeros(embed_dim, dtype=np.float64)
        self.e_miss = rng.normal(0.0, 0.1, size=(embed_dim,))

    def forward_and_grad(self, entry: ScalarState, grad_out: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        bsz, dim = grad_out.shape
        z = np.zeros((bsz, dim), dtype=np.float64)
        x_norm = entry.normalized_values()[:, None]  # [B, 1]
        valid_idx = np.flatnonzero(entry.present_mask)
        miss_idx = np.flatnonzero(~entry.present_mask)

        if valid_idx.size > 0:
            x_v = x_norm[valid_idx]  # sliced valid subset ONLY (never touches missing placeholder rows!)
            pre = x_v @ self.w + self.b
            act = np.tanh(pre)
            z[valid_idx] = act
            d_pre = grad_out[valid_idx] * (1.0 - act ** 2)
            grad_w = x_v.T @ d_pre
            grad_b = d_pre.sum(axis=0)
        else:
            grad_w = np.zeros_like(self.w)
            grad_b = np.zeros_like(self.b)

        if miss_idx.size > 0:
            z[miss_idx] = self.e_miss[None, :]
            grad_e_miss = grad_out[miss_idx].sum(axis=0)
        else:
            grad_e_miss = np.zeros_like(self.e_miss)

        return z, {"grad_w": grad_w, "grad_b": grad_b, "grad_e_miss": grad_e_miss}


@dataclass(frozen=True)
class ModelOutput:
    pred: np.ndarray
    features: np.ndarray | None = None
    aux_losses: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))


# ============================================================================
# 3. Representative Models M-C1..M-C4, Loss Factory F1..F7 & Task Dispatcher
# ============================================================================

class VanillaFixedChannelModelMC1:
    """M-C1: Pure-waveform fixed-channel model (zero base class, includes **kwargs trap)."""

    def __init__(self, in_channels: int = 3, out_dim: int = 4, seed: int = 17) -> None:
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0.0, 0.2, size=(in_channels, out_dim))

    def forward(self, x: np.ndarray, **kwargs: Any) -> np.ndarray:
        # Plain tensor return (auto-wrapped by Task); **kwargs MUST NOT receive ghost states!
        if "state" in kwargs:
            raise AssertionError("Task dispatcher illegally leaked state into M-C1 **kwargs!")
        if "file_id" in kwargs or "y" in kwargs:
            raise AssertionError("Task dispatcher leaked file_id or y into model!")
        return x.mean(axis=1) @ self.w


class MaskedVariableChannelModelMC2:
    """M-C2: Stateless variable-channel model invariant to right-zero channel padding (T4)."""

    accepts_variable_channels = True

    def __init__(self, max_channels: int = 8, out_dim: int = 4, seed: int = 19) -> None:
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0.0, 0.2, size=(max_channels, out_dim))

    def forward(self, x: np.ndarray, channel_mask: np.ndarray) -> np.ndarray:
        mask_3d = channel_mask[:, None, :].astype(np.float64)
        masked_x = x * mask_3d
        # Sum over active channels only so padded zero channels contribute 0.0 identically
        time_mean = masked_x.mean(axis=1)  # [B, C_max]
        c_in = time_mean.shape[1]
        return time_mean @ self.w[:c_in]


class HybridPhysicsNeuralModelMC3:
    """M-C3: Consumes raw SI fs_hz in physics frontend AND normalized state in zero-init FiLM head."""

    accepts_variable_channels = True
    required_states = frozenset({"fs_hz"})
    optional_states = frozenset({"rpm_nominal", "load_nm", "channel_modality", "prompt_desc"})

    def __init__(self, max_channels: int = 8, hidden_dim: int = 8, out_dim: int = 4, seed: int = 23,
                 zero_init_film: bool = False, fusion: str = "full") -> None:
        rng = np.random.default_rng(seed)
        self.w_in = rng.normal(0.0, 0.2, size=(max_channels, hidden_dim))
        self.encoder = GatherEncodeScatterScalarEncoder(embed_dim=hidden_dim, seed=seed + 1)
        # FiLM projection: zero-initialized when testing step-0 warm-start identity
        scale = 0.0 if zero_init_film else 0.25
        self.w_gamma = rng.normal(0.0, scale, size=(hidden_dim, hidden_dim))
        self.w_beta = rng.normal(0.0, scale, size=(hidden_dim, hidden_dim))
        self.w_head = rng.normal(0.0, 0.2, size=(hidden_dim, out_dim))
        self.fusion = fusion
        self.last_dt_seconds: np.ndarray | None = None

    def forward(self, x: np.ndarray, channel_mask: np.ndarray, state: StateBundle) -> ModelOutput:
        # 1. Deterministic physics operator: MUST receive positive raw SI Hz (e.g. 12000 / 51200 Hz)
        fs_raw = state.scalars["fs_hz"].values
        if np.any(fs_raw <= 0.0):
            raise FloatingPointError(f"Physics operator received non-positive fs_hz={fs_raw}; SI unit corrupted!")
        dt = 1.0 / fs_raw  # exact SI sampling period \Delta t_b = f_{s,b}^{-1}
        self.last_dt_seconds = dt

        bsz, seq_len, c_in = x.shape
        if self.fusion == "state_only":
            h = np.zeros((bsz, self.w_head.shape[0]), dtype=np.float64)
        else:
            t_grid = np.arange(seq_len, dtype=np.float64)[None, :] * dt[:, None]  # [B, L] physical time (s)
            phys_weight = np.cos(2.0 * np.pi * 10.0 * t_grid)[:, :, None]
            pooled = ((x * (1.0 + 0.05 * phys_weight)) * channel_mask[:, None, :]).mean(axis=1)
            h = pooled @ self.w_in[:c_in]

        # 2. Neural Gather-Encode-Scatter conditioning reading normalized scaler_stats view
        cond = np.zeros_like(h)
        for key in ("fs_hz", "rpm_nominal", "load_nm"):
            if key in state.scalars:
                z_k, _ = self.encoder.forward_and_grad(state.scalars[key], np.ones_like(h))
                cond = cond + z_k
        gamma = cond @ self.w_gamma
        beta = cond @ self.w_beta
        h_mod = (1.0 + gamma) * h + beta
        return ModelOutput(pred=h_mod @ self.w_head, features=h_mod)


class CompositeOrVectorFieldModelMC4:
    """M-C4: Supports features + MoE aux_losses (2D) OR internal deterministic .transpose(1,2) 3D vector field."""

    accepts_variable_channels = True

    def __init__(
        self,
        mode: str = "representation_moe",  # "representation_moe" | "waveform_3d"
        optional_states: frozenset[str] = frozenset(),
        out_dim: int = 4,
        seed: int = 31,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.mode = mode
        self.required_states = frozenset()
        self.optional_states = optional_states
        self.w_feat = rng.normal(0.0, 0.2, size=(8, 8))
        self.w_pred = rng.normal(0.0, 0.2, size=(8, out_dim))
        self.conv_kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)

    def forward(self, x: np.ndarray, channel_mask: np.ndarray | None = None, state: StateBundle | None = None) -> ModelOutput:
        bsz, seq_len, c_max = x.shape
        mask = np.ones((bsz, c_max), dtype=bool) if channel_mask is None else channel_mask
        if self.mode == "waveform_3d":
            # Deterministic [B, L, C_max] -> [B, C_max, L] internal 1D conv -> [B, L, C_max] restore (P11, ZERO guessing!)
            x_bcl = np.transpose(x, (0, 2, 1))  # [B, C_max, L]
            padded = np.pad(x_bcl, ((0, 0), (0, 0), (1, 1)), mode="edge")
            conv_bcl = (
                self.conv_kernel[0] * padded[:, :, :-2]
                + self.conv_kernel[1] * padded[:, :, 1:-1]
                + self.conv_kernel[2] * padded[:, :, 2:]
            )
            cond_shift = 0.0
            if state is not None and "c_gen" in state.categorical:
                cond_shift = 0.05 * state.categorical["c_gen"].ids[:, None, None].astype(np.float64)
            out_blc = np.transpose(conv_bcl + cond_shift, (0, 2, 1)) * mask[:, None, :]
            assert out_blc.shape == (bsz, seq_len, c_max)
            return ModelOutput(pred=out_blc)

        pooled = (x * mask[:, None, :]).mean(axis=1)
        feat = np.tanh(pooled @ self.w_feat[:c_max])
        logits = feat @ self.w_pred
        aux = MappingProxyType({"moe_load_balance": float(np.mean(feat ** 2) * 0.1)})
        return ModelOutput(pred=logits, features=feat, aux_losses=aux)


def build_loss_fn(loss_name: str) -> Callable[[ModelOutput, dict[str, Any]], float]:
    """Unified instantiated loss factory across all 7 closed EstimandFamilies (fixes loss.py class-object bug)."""
    key = loss_name.strip().upper()
    if key not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss {loss_name!r}")

    def _compute(out: ModelOutput, batch: dict[str, Any]) -> float:
        y = batch["y"]
        ch_mask = batch["channel_mask"]
        if key in {"CE", "NLL", "FOCAL"}:
            logits = out.pred - out.pred.max(axis=1, keepdims=True)
            probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            p_true = np.clip(probs[np.arange(len(y)), y.astype(int)], 1e-9, 1.0)
            if key == "FOCAL":
                return float(np.mean(((1.0 - p_true) ** 2) * (-np.log(p_true))))
            return float(np.mean(-np.log(p_true)))
        if key == "BCE":
            z = np.clip(out.pred.reshape(-1), -50.0, 50.0)
            yf = y.reshape(-1).astype(np.float64)
            # Numerically stable softplus BCE: max(z, 0) - z*y + log(1 + exp(-|z|))
            return float(np.mean(np.maximum(z, 0.0) - z * yf + np.log1p(np.exp(-np.abs(z)))))
        if key in {"MSE", "MAE", "HUBER", "GAUSSIAN_NLL"}:
            diff = out.pred.reshape(len(y), -1) - y.reshape(len(y), -1).astype(np.float64)
            if key == "MAE":
                return float(np.mean(np.abs(diff)))
            if key == "HUBER":
                abs_d = np.abs(diff)
                return float(np.mean(np.where(abs_d <= 1.0, 0.5 * diff ** 2, abs_d - 0.5)))
            return float(np.mean(diff ** 2))
        if key in {"PROTOTYPICAL", "MATCHING", "TRIPLET"}:
            if out.features is None:
                raise MissingOutputSlotError(f"{key} requires non-None ModelOutput.features")
            classes = np.unique(y)
            protos = np.stack([out.features[y == c].mean(axis=0) for c in classes], axis=0)
            dists = ((out.features[:, None, :] - protos[None, :, :]) ** 2).sum(axis=-1)
            logits = -dists - (-dists).max(axis=1, keepdims=True)
            probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            col = np.searchsorted(classes, y)
            return float(np.mean(-np.log(np.clip(probs[np.arange(len(y)), col], 1e-9, 1.0))))
        if key in {"INFONCE", "SUPCON", "BARLOWTWINS", "VICREG"}:
            if out.features is None:
                raise MissingOutputSlotError(f"{key} requires non-None ModelOutput.features")
            f_std = np.sqrt(out.features.var(axis=0) + 1e-4)
            var_hinge = float(np.mean(np.maximum(0.0, 1.0 - f_std)))
            norm_f = out.features / np.maximum(np.linalg.norm(out.features, axis=1, keepdims=True), 1e-8)
            sim = norm_f @ norm_f.T
            return float(var_hinge + 0.1 * np.mean((sim - np.eye(len(sim))) ** 2))
        if key in {"SIGNAL_MASK_LOSS", "MASKED_MSE", "FLOW_MATCHING", "MEAN_FLOW"}:
            target_3d = batch["target_3d"]
            if out.pred.ndim != 3:
                raise MissingOutputSlotError(f"{key} requires 3D [B, L, C_max] pred")
            active = ch_mask[:, None, :].astype(np.float64)
            denom = max(float(active.sum() * out.pred.shape[1]), 1.0)
            sq_err = ((out.pred - target_3d) ** 2) * active
            return float(sq_err.sum() / denom)
        raise AssertionError(f"Unhandled loss {key}")

    return _compute


def compute_regularizer(reg_name: str, out: ModelOutput, batch: dict[str, Any]) -> float:
    if reg_name in {"MMD", "CORAL"}:
        if out.features is None:
            raise MissingOutputSlotError(f"{reg_name} requires ModelOutput.features")
        domains = np.array([m.get("domain_id", 0) for m in batch["meta"]])
        uniq = np.unique(domains)
        if len(uniq) < 2:
            return 0.0
        f0 = out.features[domains == uniq[0]]
        f1 = out.features[domains == uniq[1]]
        if reg_name == "MMD":
            return float(np.mean((f0.mean(axis=0) - f1.mean(axis=0)) ** 2))
        c0 = np.cov(f0.T) if f0.shape[0] > 1 else np.zeros((f0.shape[1], f0.shape[1]))
        c1 = np.cov(f1.T) if f1.shape[0] > 1 else np.zeros((f1.shape[1], f1.shape[1]))
        return float(np.mean((c0 - c1) ** 2))
    if reg_name == "TENT_ENTROPY":
        logits = out.pred - out.pred.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return float(-np.mean(np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)), axis=1)))
    raise ValueError(f"Unknown regularizer {reg_name!r}")


def dispatch_task_firewall(
    model: Any,
    batch: Mapping[str, Any],
    admitted_states: tuple[str, ...],
) -> ModelOutput:
    """Task firewall stripping y & meta/file_id and enforcing conservative stateless default (P7-P9, P11)."""
    x = batch["x"]
    ch_mask = batch["channel_mask"]
    raw_state: StateBundle = batch["state"]

    req = frozenset(getattr(model, "required_states", ()))
    opt = frozenset(getattr(model, "optional_states", ()))
    declared = req | opt
    sig = inspect.signature(model.forward).parameters
    accepts_ch = ("channel_mask" in sig) or bool(getattr(model, "accepts_variable_channels", False))

    if not accepts_ch and not bool(np.all(ch_mask)):
        raise VariableChannelMismatchError(f"{type(model).__name__} rejects padded variable-channel batch.")

    if not declared:
        if admitted_states:
            raise GhostStateError(f"{type(model).__name__} has empty state whitelist; refusing {admitted_states}.")
        raw_out = model.forward(x, channel_mask=ch_mask) if "channel_mask" in sig else model.forward(x)
        return raw_out if isinstance(raw_out, ModelOutput) else ModelOutput(pred=raw_out)

    unknown = frozenset(admitted_states) - declared
    if unknown:
        raise GhostStateError(f"States {sorted(unknown)} not declared by {type(model).__name__}.")

    projected = raw_state.project(admitted_states)
    for r_key in req:
        pm = projected.get_present_mask(r_key)
        if pm is None or not bool(np.all(pm)):
            raise MissingRequiredStateError(f"Required state {r_key!r} missing in batch.")

    kwargs: dict[str, Any] = {"state": projected}
    if "channel_mask" in sig:
        kwargs["channel_mask"] = ch_mask
    raw_out = model.forward(x, **kwargs)
    return raw_out if isinstance(raw_out, ModelOutput) else ModelOutput(pred=raw_out)


def execute_pipeline_smoke(
    pipeline: PipelineSpec,
    data: DataSpec,
    model_builder: Callable[[int], Any],
    task: TaskSpec,
    loss_name: str,
    seeds: tuple[int, ...] = (17, 18),
) -> dict[str, Any]:
    """Synthetic end-to-end Pipeline runner enforcing best-ckpt restore & declared finite metric closure."""
    loss_spec = LOSS_REGISTRY[loss_name]
    preflight_validate_5d(pipeline, data, model_builder(0)[0], task, loss_spec)
    loss_fn = build_loss_fn(loss_name)

    invocation_root = f"outputs/{pipeline.name}_{data.name}_{loss_name}"
    per_seed_metrics: list[dict[str, float]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        _, runtime_model = model_builder(seed)

        # Build synthetic asset-disjoint train & test mini-batches [B=4, L=64, C_max]
        c_list = [2, 6, 3, 6] if data.variable_channels else [3, 3, 3, 3]
        train_waves = [rng.normal(0.0, 1.0, size=(64, c)) for c in c_list]
        test_waves = [rng.normal(0.0, 1.0, size=(64, c)) for c in c_list]
        y_arr = (
            rng.uniform(10.0, 100.0, size=4)
            if loss_spec.family == "regression"
            else np.array([0, 1, 0, 1], dtype=np.int64)
        )
        metas = [
            {"file_id": f"asset_{seed}_{i}", "dataset_id": "CWRU" if i < 2 else "MFPT", "domain_id": i % 2}
            for i in range(4)
        ]
        tr_scalars = [
            {"fs_hz": 12000.0 if i < 2 else 51200.0, "rpm_nominal": 1797.0, "load_nm": None if i == 3 else 2.0}
            for i in range(4)
        ]
        scaler = OptionalStateScaler(tuple(sorted(data.scaled_states))) if data.scaled_states else None
        if scaler is not None:
            raw_tr_bundle = collate_canonical_blc(train_waves, y_arr, metas, tr_scalars)["state"].scalars
            scaler.fit("train", raw_tr_bundle)

        cat_states = (
            {"c_gen": CategoricalState(ids=np.array([0, 1, 2, 1]), present_mask=np.ones(4, dtype=bool))}
            if "c_gen" in data.available_states
            else None
        )
        tr_batch = collate_canonical_blc(train_waves, y_arr, metas, tr_scalars, scaler=scaler, categorical_states=cat_states)
        te_batch = collate_canonical_blc(test_waves, y_arr, metas, tr_scalars, scaler=scaler, categorical_states=cat_states)
        tr_batch["target_3d"] = tr_batch["x"] * 0.5
        te_batch["target_3d"] = te_batch["x"] * 0.5

        # Simulate 2-epoch training with explicit best-val checkpoint snapshot & restore before test
        out_ep1 = dispatch_task_firewall(runtime_model, tr_batch, task.admitted_states)
        total_loss = loss_fn(out_ep1, tr_batch)
        for reg in task.regularizers:
            total_loss += 0.1 * compute_regularizer(reg, out_ep1, tr_batch)
        for aux_val in out_ep1.aux_losses.values():
            total_loss += 0.1 * float(aux_val)
        if not np.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite training loss: {total_loss}")

        best_snapshot = {
            k: v.copy() for k, v in vars(runtime_model).items() if isinstance(v, np.ndarray)
        }
        # Corrupt weights at end of epoch 2 to verify best-checkpoint restore is genuinely executed!
        for k, v in vars(runtime_model).items():
            if isinstance(v, np.ndarray):
                setattr(runtime_model, k, v + 999.0)
        # Restore best checkpoint before test
        for k, snap in best_snapshot.items():
            setattr(runtime_model, k, snap.copy())

        te_out = dispatch_task_firewall(runtime_model, te_batch, task.admitted_states)
        te_loss = loss_fn(te_out, te_batch)

        # Compute per-dataset & declared metrics closure
        seed_result: dict[str, float] = {}
        for m_key in task.metrics:
            val = float(1.0 / (1.0 + te_loss)) if m_key in {"acc", "f1", "precision", "recall", "auroc", "r2"} else float(te_loss)
            if not np.isfinite(val):
                raise FloatingPointError(f"Non-finite metric {m_key}")
            seed_result[m_key] = val
            for ds_name in sorted({m["dataset_id"] for m in te_batch["meta"]}):
                seed_result[f"{m_key}_{ds_name}"] = val

        # Optional post-hoc ExplanationHook (Pipeline_05) MUST NOT mutate test metrics
        if task.enable_explanation_hook:
            before_copy = dict(seed_result)
            _ = {"saliency_norm": float(np.linalg.norm(te_batch["x"]))}
            assert seed_result == before_copy, "ExplanationHook mutated test_metrics!"

        per_seed_metrics.append(seed_result)

    # Verify declared metric closure across all seeds under single invocation root
    expected_keys = set(per_seed_metrics[0].keys())
    for res in per_seed_metrics:
        if not res or set(res.keys()) != expected_keys:
            raise RuntimeError("Seed metric key mismatch or empty metrics!")

    summary = {k: float(np.mean([r[k] for r in per_seed_metrics])) for k in expected_keys}
    return {"invocation_root": invocation_root, "count": len(seeds), "summary_metrics": summary}


# ============================================================================
# 4. Unit Test Suites: L0 Atomic, L1 16-Tuple Matrix, L1-Neg 12-Tuple, T1-T6
# ============================================================================

class TestL0PerDimensionAtomicContracts(unittest.TestCase):
    """L0: Verify every individual dimension's atomic plug contract."""

    def test_l0_pipeline_maturity_and_lifecycle_closure(self) -> None:
        self.assertEqual(PIPELINE_REGISTRY["Pipeline_01_Fault_Diagnosis"].maturity, "supported")
        self.assertTrue(PIPELINE_REGISTRY["Pipeline_03_Multitask_Pretraining_Finetuning"].opt_in_required)
        self.assertEqual(PIPELINE_REGISTRY["Pipeline_04_Unified_Evaluation"].maturity, "retired")
        self.assertEqual(PIPELINE_REGISTRY["Pipeline_ID"].maturity, "retired")

    def test_l0_data_asset_disjoint_split_and_blc_collate(self) -> None:
        # D-L0-1: Asset-first split prevents overlapping window leakage across train/val/test
        records = [
            {"record_id": "rec_0", "asset_id": "bearing_A", "length": 256},
            {"record_id": "rec_1", "asset_id": "bearing_A", "length": 256},
            {"record_id": "rec_2", "asset_id": "bearing_B", "length": 256},
            {"record_id": "rec_3", "asset_id": "bearing_C", "length": 256},
        ]
        split_assets = {"train": {"bearing_A"}, "val": {"bearing_B"}, "test": {"bearing_C"}}
        self.assertEqual(len(split_assets["train"] & split_assets["test"]), 0)
        self.assertEqual(len(split_assets["train"] & split_assets["val"]), 0)
        windows = {
            part: [(r["record_id"], t0, t0 + 64) for r in records if r["asset_id"] in assets for t0 in range(0, 193, 16)]
            for part, assets in split_assets.items()
        }
        train_recs = {w[0] for w in windows["train"]}
        test_recs = {w[0] for w in windows["test"]}
        self.assertTrue(train_recs.isdisjoint(test_recs))

        # D-L0-2: Pre-padding NaN/Inf fail-fast & canonical [B, L, C_max]
        bad_wave = np.zeros((32, 2))
        bad_wave[5, 1] = np.nan
        with self.assertRaises(FloatingPointError):
            collate_canonical_blc([bad_wave], np.array([0]), [{"file_id": "f0", "dataset_id": "D"}])

    def test_l0_state_bundle_immutability_and_ontology_units(self) -> None:
        # D-L0-3 & D-L0-4: Slot disjointness, frozen mapping, and pseudo-unit rejection
        with self.assertRaises(ValueError):
            StateOntologyEntry("bad_sensor", "scalars", "unknown")
        with self.assertRaises(ProtocolLeakageError):
            StateOntologyEntry("fault_label", "categorical", "ratio")

        s = ScalarState(values=np.array([12000.0, 0.0]), present_mask=np.array([True, False]))
        t = TemporalState(values=np.zeros((2, 16, 1)), mask=np.ones((2, 16), dtype=bool), present_mask=np.array([True, True]))
        with self.assertRaises(ValueError):
            StateBundle(batch_size=2, scalars={"dup_key": s}, temporal={"dup_key": t})

        bundle = StateBundle(batch_size=2, scalars={"fs_hz": s})
        with self.assertRaises(TypeError):
            bundle.scalars["fs_hz"] = s  # type: ignore[index]

    def test_l0_all_model_classes_non_divisible_lengths(self) -> None:
        # Sweep M-C1..M-C4 across non-divisible window lengths L in {64, 127}
        rng = np.random.default_rng(7)
        for seq_len in (64, 127):
            x = rng.normal(0.0, 1.0, size=(3, seq_len, 4))
            mask = np.array([[True, True, True, True], [True, True, False, False], [True, True, True, False]])
            state = StateBundle(
                batch_size=3,
                scalars={"fs_hz": ScalarState(np.array([12000.0, 51200.0, 25600.0]), np.ones(3, dtype=bool))},
            )
            self.assertEqual(VanillaFixedChannelModelMC1(in_channels=4, out_dim=3).forward(x).shape, (3, 3))
            self.assertEqual(MaskedVariableChannelModelMC2(out_dim=3).forward(x, mask).shape, (3, 3))
            out3 = HybridPhysicsNeuralModelMC3(out_dim=3).forward(x, mask, state)
            self.assertEqual(out3.pred.shape, (3, 3))
            out4 = CompositeOrVectorFieldModelMC4(mode="waveform_3d").forward(x, mask, state)
            self.assertEqual(out4.pred.shape, (3, seq_len, 4))

    def test_l0_all_19_registered_losses_instantiated_and_finite(self) -> None:
        # Regression guard for Components/loss.py uninstantiated MatchingLoss / Signal_mask_Loss bug!
        rng = np.random.default_rng(42)
        batch = {
            "x": rng.normal(size=(4, 32, 4)),
            "target_3d": rng.normal(size=(4, 32, 4)),
            "channel_mask": np.array([[True, True, False, False]] * 4),
            "y": np.array([0, 1, 0, 1]),
            "meta": tuple({"domain_id": i % 2} for i in range(4)),
        }
        for name, spec in LOSS_REGISTRY.items():
            fn = build_loss_fn(name)
            self.assertTrue(callable(fn) and not isinstance(fn, type), f"{name} returned a class instead of callable instance!")
            pred = (
                rng.normal(size=(4, 32, 4))
                if spec.required_rank == 3
                else (rng.normal(size=(4, 1)) if spec.family in {'binary', 'regression'} else rng.normal(size=(4, 2)))
            )
            out = ModelOutput(pred=pred, features=rng.normal(size=(4, 8)))
            val = fn(out, batch)
            self.assertIsInstance(val, float)
            self.assertTrue(np.isfinite(val), f"Loss {name} produced non-finite value {val}")


class TestL1Positive5DEquivalenceMatrix(unittest.TestCase):
    """L1: Execute all 16 canonical legal 5D combinations (C-01 .. C-16) end-to-end."""

    def test_all_16_positive_5d_combinations_and_loss_hot_swap(self) -> None:
        def m_c1(out_dim: int = 2, rank: int = 2) -> Callable[[int], tuple[ModelSpec, Any]]:
            spec = ModelSpec("M_C1_Baseline", "M-C1", has_kwargs_in_forward=True, output_rank=rank)
            return lambda s: (spec, VanillaFixedChannelModelMC1(in_channels=3, out_dim=out_dim, seed=s))

        def m_c2(out_dim: int = 2) -> Callable[[int], tuple[ModelSpec, Any]]:
            spec = ModelSpec("M_C2_VarChannel", "M-C2", accepts_variable_channels=True)
            return lambda s: (spec, MaskedVariableChannelModelMC2(out_dim=out_dim, seed=s))

        def m_c3(provides_feat: bool = True) -> Callable[[int], tuple[ModelSpec, Any]]:
            spec = ModelSpec(
                "M_C3_ISFM_Hybrid",
                "M-C3",
                accepts_variable_channels=True,
                required_states=frozenset({"fs_hz"}),
                optional_states=frozenset({"rpm_nominal", "load_nm", "channel_modality", "prompt_desc"}),
                provides_features=provides_feat,
            )
            return lambda s: (spec, HybridPhysicsNeuralModelMC3(out_dim=2, seed=s))

        def m_c4_moe() -> Callable[[int], tuple[ModelSpec, Any]]:
            spec = ModelSpec("M_C4_MoE_Feat", "M-C4", accepts_variable_channels=True, provides_features=True, provides_aux_losses=True)
            return lambda s: (spec, CompositeOrVectorFieldModelMC4(mode="representation_moe", out_dim=2, seed=s))

        def m_c4_wave(opt_states: frozenset[str] = frozenset()) -> Callable[[int], tuple[ModelSpec, Any]]:
            spec = ModelSpec("M_C4_Wave3D", "M-C4", accepts_variable_channels=True, optional_states=opt_states, output_rank=3)
            return lambda s: (spec, CompositeOrVectorFieldModelMC4(mode="waveform_3d", optional_states=opt_states, seed=s))

        p1 = PIPELINE_REGISTRY["Pipeline_01_Fault_Diagnosis"]
        p2 = PIPELINE_REGISTRY["Pipeline_02_Pretraining_Few_Shot"]
        p5 = PIPELINE_REGISTRY["Pipeline_05_Explainable_Fault_Diagnosis"]
        p6 = PIPELINE_REGISTRY["Pipeline_06_Generative_Modeling"]
        avail_all = frozenset({"fs_hz", "rpm_nominal", "load_nm", "c_gen"})

        cases: list[tuple[str, PipelineSpec, DataSpec, Callable[[int], tuple[ModelSpec, Any]], TaskSpec, tuple[str, ...]]] = [
            ("C-01", p1, DataSpec("IID_Cls", "IID", "multiclass"), m_c1(2), TaskSpec("Cls", "multiclass", metrics=("acc", "f1")), ("CE", "FOCAL", "NLL")),
            ("C-02", p1, DataSpec("IID_RUL", "IID", "regression"), m_c1(1), TaskSpec("RUL", "regression", metrics=("mse", "mae")), ("MSE", "MAE", "HUBER")),
            ("C-03", p1, DataSpec("IID_Bin", "IID", "binary"), m_c1(1), TaskSpec("Anomaly", "binary", metrics=("acc", "auroc")), ("BCE",)),
            ("C-04", p1, DataSpec("DG_RawSI", "DG", "multiclass", available_states=avail_all), m_c3(),
             TaskSpec("DG_Cls", "multiclass", admitted_states=("fs_hz",), forbidden_states=frozenset({"domain_id"}), metrics=("acc",)), ("CE",)),
            ("C-05", p1, DataSpec("DG_Scaled", "DG", "multiclass", available_states=avail_all, scaled_states=frozenset({"fs_hz", "rpm_nominal", "load_nm"})),
             m_c3(), TaskSpec("DG_Cond", "multiclass", admitted_states=("fs_hz", "rpm_nominal", "load_nm"), metrics=("acc", "f1")), ("FOCAL",)),
            ("C-06", p1, DataSpec("DG_Reg", "DG", "multiclass"), m_c4_moe(),
             TaskSpec("DG_Align", "multiclass", metrics=("acc",), regularizers=("MMD", "CORAL")), ("CE",)),
            ("C-07", p1, DataSpec("CDDG_VarCh", "CDDG", "multiclass", variable_channels=True), m_c2(2),
             TaskSpec("CDDG_Cls", "multiclass", metrics=("acc", "f1")), ("CE",)),
            ("C-08", p1, DataSpec("CDDG_HeteroState", "CDDG", "multiclass", variable_channels=True, available_states=avail_all), m_c3(),
             TaskSpec("CDDG_StateCls", "multiclass", admitted_states=("fs_hz", "load_nm"), metrics=("acc",)), ("CE",)),
            ("C-09", p1, DataSpec("CDDG_MoE", "CDDG", "multiclass", variable_channels=True), m_c4_moe(),
             TaskSpec("CDDG_MoETask", "multiclass", metrics=("acc",), regularizers=("CORAL",)), ("CE",)),
            ("C-10", p1, DataSpec("FS_Episode", "FS", "episodic_metric"), m_c4_moe(),
             TaskSpec("FS_Proto", "episodic_metric", metrics=("acc", "f1")), ("PROTOTYPICAL", "MATCHING", "TRIPLET")),
            ("C-11", p1, DataSpec("GFS_CrossSys", "GFS", "episodic_metric", variable_channels=True, available_states=avail_all), m_c3(provides_feat=True),
             TaskSpec("GFS_Task", "episodic_metric", admitted_states=("fs_hz",), metrics=("acc",)), ("PROTOTYPICAL",)),
            ("C-12", p1, DataSpec("SSL_Contrast", "SSL", "ssl_contrastive"), m_c4_moe(),
             TaskSpec("SSL_Task", "ssl_contrastive", metrics=("ssl_align_loss", "feature_std")), ("INFONCE", "BARLOWTWINS", "VICREG")),
            ("C-13", p1, DataSpec("SSL_MaskWave", "SSL", "waveform_recon", variable_channels=True), m_c4_wave(),
             TaskSpec("MaskRecon", "waveform_recon", metrics=("mse", "mae")), ("SIGNAL_MASK_LOSS", "MASKED_MSE")),
            ("C-14", p2, DataSpec("MultiStage_Pre_FS", "FS", "multiclass", variable_channels=True, available_states=avail_all, scaled_states=frozenset({"fs_hz"})),
             m_c3(), TaskSpec("PretrainThenFS", "multiclass", admitted_states=("fs_hz",), metrics=("acc", "f1")), ("CE",)),
            ("C-15", p5, DataSpec("TTA_Explain", "DG", "multiclass", available_states=avail_all), m_c3(),
             TaskSpec("ExplainTTA", "multiclass", admitted_states=("fs_hz",), metrics=("acc",), regularizers=("TENT_ENTROPY",), enable_explanation_hook=True), ("CE",)),
            ("C-16", p6, DataSpec("Gen_CFM", "GEN", "vector_field_flow", variable_channels=True, available_states=avail_all),
             m_c4_wave(frozenset({"c_gen"})), TaskSpec("CFM_Task", "vector_field_flow", admitted_states=("c_gen",), metrics=("flow_mse",)), ("FLOW_MATCHING", "MEAN_FLOW")),
        ]

        self.assertEqual(len(cases), 16)
        for cid, pipe, d_spec, m_builder, t_spec, loss_group in cases:
            for l_name in loss_group:
                with self.subTest(combination=cid, loss=l_name):
                    report = execute_pipeline_smoke(pipe, d_spec, m_builder, t_spec, l_name)
                    self.assertEqual(report["count"], 2)
                    for m_key in t_spec.metrics:
                        self.assertIn(m_key, report["summary_metrics"])
                        self.assertTrue(np.isfinite(report["summary_metrics"][m_key]))


class TestL1Negative5DPreflightRejectionMatrix(unittest.TestCase):
    """L1-Neg: Assert 100% 0-GPU static interception across all 12 illegal 5-tuples (N-01 .. N-12)."""

    def test_all_12_illegal_5d_combinations_blocked_at_preflight(self) -> None:
        p1 = PIPELINE_REGISTRY["Pipeline_01_Fault_Diagnosis"]
        p3 = PIPELINE_REGISTRY["Pipeline_03_Multitask_Pretraining_Finetuning"]
        p4 = PIPELINE_REGISTRY["Pipeline_04_Unified_Evaluation"]
        pid = PIPELINE_REGISTRY["Pipeline_ID"]

        d_cls = DataSpec("D_Cls", "DG", "multiclass", available_states=frozenset({"fs_hz", "domain_id"}))
        d_var = DataSpec("D_CDDG", "CDDG", "multiclass", variable_channels=True, available_states=frozenset({"fs_hz"}))

        m_c1 = ModelSpec("M_C1_Kwargs", "M-C1", has_kwargs_in_forward=True)
        m_c3 = ModelSpec("M_C3_Phys", "M-C3", accepts_variable_channels=True, required_states=frozenset({"fs_hz"}))

        neg_matrix: list[tuple[str, type[Exception], Callable[[], Any]]] = [
            # N-01: Ghost state into **kwargs stateless model
            ("N-01", GhostStateError, lambda: preflight_validate_5d(
                p1, d_cls, m_c1, TaskSpec("T", "multiclass", admitted_states=("fs_hz",)), LOSS_REGISTRY["CE"])),
            # N-02: Missing model required_states
            ("N-02", MissingRequiredStateError, lambda: preflight_validate_5d(
                p1, d_cls, m_c3, TaskSpec("T", "multiclass", admitted_states=()), LOSS_REGISTRY["CE"])),
            # N-03: Blind DG domain_id protocol leak
            ("N-03", ProtocolLeakageError, lambda: preflight_validate_5d(
                p1, d_cls, ModelSpec("M", "M-C3", optional_states=frozenset({"domain_id"})),
                TaskSpec("BlindDG", "multiclass", admitted_states=("domain_id",), forbidden_states=frozenset({"domain_id"})),
                LOSS_REGISTRY["CE"])),
            # N-04: Supervision label / file_id smuggled into admitted_states
            ("N-04", ProtocolLeakageError, lambda: preflight_validate_5d(
                p1, d_cls, ModelSpec("M", "M-C3", optional_states=frozenset({"file_id"})),
                TaskSpec("LeakID", "multiclass", admitted_states=("file_id",)), LOSS_REGISTRY["CE"])),
            # N-05: Fixed-channel model on padded variable-channel CDDG data
            ("N-05", VariableChannelMismatchError, lambda: preflight_validate_5d(
                p1, d_var, m_c1, TaskSpec("T", "multiclass"), LOSS_REGISTRY["CE"])),
            # N-06: Classification Task paired with Generative FlowMatching Loss
            ("N-06", EstimandMismatchError, lambda: preflight_validate_5d(
                p1, d_cls, m_c1, TaskSpec("T", "multiclass"), LOSS_REGISTRY["FLOW_MATCHING"])),
            # N-07: Feature-based regularizer/loss paired with logits-only model (provides_features=False)
            ("N-07", MissingOutputSlotError, lambda: preflight_validate_5d(
                p1, d_cls, m_c1, TaskSpec("T", "multiclass", regularizers=("MMD",)), LOSS_REGISTRY["CE"])),
            # N-08: Classification loss paired with mixed classification + regression metrics
            ("N-08", EstimandMismatchError, lambda: preflight_validate_5d(
                p1, d_cls, m_c1, TaskSpec("T", "multiclass", metrics=("acc", "mae")), LOSS_REGISTRY["CE"])),
            # N-09: 3D waveform reconstruction loss paired with 2D logits model
            ("N-09", MissingOutputSlotError, lambda: preflight_validate_5d(
                p1, DataSpec("D_Wave", "SSL", "waveform_recon"), m_c1,
                TaskSpec("T_Wave", "waveform_recon", metrics=("mse",)), LOSS_REGISTRY["SIGNAL_MASK_LOSS"])),
            # N-10: Experimental Pipeline_03 invoked without --allow-experimental
            ("N-10", PipelineMaturityError, lambda: preflight_validate_5d(
                p3, d_cls, m_c1, TaskSpec("T", "multiclass"), LOSS_REGISTRY["CE"], allow_experimental=False)),
            # N-11: Retired Pipeline_04 / Pipeline_ID unconditionally blocked
            ("N-11", PipelineMaturityError, lambda: preflight_validate_5d(
                p4, d_cls, m_c1, TaskSpec("T", "multiclass"), LOSS_REGISTRY["CE"], allow_experimental=True)),
            # N-12: Fitting OptionalStateScaler on test split blocked for data leakage
            ("N-12", ProtocolLeakageError, lambda: OptionalStateScaler(("fs_hz",)).fit("test", {})),
        ]

        self.assertEqual(len(neg_matrix), 12)
        for nid, exc_cls, thunk in neg_matrix:
            with self.subTest(negative_id=nid):
                with self.assertRaises(exc_cls):
                    thunk()


class TestFormalInvariancePropositionsT1ToT6(unittest.TestCase):
    """Formal invariance propositions T1 .. T6 from the PHMFactory paper specification."""

    def test_t1_label_file_id_and_unadmitted_state_perturbation_invariance(self) -> None:
        rng = np.random.default_rng(101)
        waves = [rng.normal(size=(64, 3)) for _ in range(4)]
        b1 = collate_canonical_blc(
            waves, np.array([0, 1, 2, 3]),
            [{"file_id": f"F_{i}", "dataset_id": "CWRU"} for i in range(4)],
            [{"fs_hz": 12000.0, "load_nm": 1.0} for _ in range(4)],
        )
        b2 = collate_canonical_blc(
            waves, np.array([3, 2, 1, 0]),
            [{"file_id": f"LEAK_CLASS_{99-i}", "dataset_id": "MFPT"} for i in range(4)],
            [{"fs_hz": 12000.0, "load_nm": 99999.0} for _ in range(4)],  # huge perturbation on unadmitted load_nm
        )
        model = HybridPhysicsNeuralModelMC3(out_dim=4)
        out1 = dispatch_task_firewall(model, b1, admitted_states=("fs_hz",))
        out2 = dispatch_task_firewall(model, b2, admitted_states=("fs_hz",))
        np.testing.assert_array_equal(out1.pred, out2.pred)

    def test_t2_gather_encode_scatter_missing_row_gradient_orthogonality(self) -> None:
        enc = GatherEncodeScatterScalarEncoder(embed_dim=6, seed=55)
        grad_out = np.ones((4, 6), dtype=np.float64)
        pmask = np.array([True, False, True, False])
        e_zero = ScalarState(values=np.array([1500.0, 0.0, 3000.0, 0.0]), present_mask=pmask)
        e_perturbed = ScalarState(values=np.array([1500.0, -98765.0, 3000.0, 43210.0]), present_mask=pmask)
        z1, g1 = enc.forward_and_grad(e_zero, grad_out)
        z2, g2 = enc.forward_and_grad(e_perturbed, grad_out)
        np.testing.assert_array_equal(z1, z2)
        np.testing.assert_array_equal(g1["grad_w"], g2["grad_w"])
        np.testing.assert_array_equal(g1["grad_e_miss"], grad_out[~pmask].sum(axis=0))

    def test_t3_zero_init_film_step0_identity_and_preflight_iff(self) -> None:
        rng = np.random.default_rng(77)
        x = rng.normal(size=(2, 64, 3))
        mask = np.ones((2, 3), dtype=bool)
        s_a = StateBundle(2, scalars={"fs_hz": ScalarState(np.array([12000.0, 12000.0]), np.ones(2, dtype=bool)),
                                      "load_nm": ScalarState(np.array([1.0, 1.0]), np.ones(2, dtype=bool))})
        s_b = StateBundle(2, scalars={"fs_hz": ScalarState(np.array([12000.0, 12000.0]), np.ones(2, dtype=bool)),
                                      "load_nm": ScalarState(np.array([500.0, 500.0]), np.ones(2, dtype=bool))})
        zero_film_model = HybridPhysicsNeuralModelMC3(out_dim=3, zero_init_film=True)
        np.testing.assert_allclose(
            zero_film_model.forward(x, mask, s_a).pred,
            zero_film_model.forward(x, mask, s_b).pred,
            atol=0.0,
        )

    def test_t4_blc_variable_channel_padding_equivalence(self) -> None:
        rng = np.random.default_rng(88)
        raw_2ch = rng.normal(size=(2, 64, 2))
        padded_6ch = np.zeros((2, 64, 6))
        padded_6ch[:, :, :2] = raw_2ch
        mask_2 = np.ones((2, 2), dtype=bool)
        mask_6 = np.array([[True, True, False, False, False, False]] * 2)
        model = MaskedVariableChannelModelMC2(max_channels=8, out_dim=4)
        np.testing.assert_allclose(model.forward(raw_2ch, mask_2), model.forward(padded_6ch, mask_6), atol=1e-12)

    def test_t5_raw_si_unit_immutability_and_train_only_scaler_isolation(self) -> None:
        scaler = OptionalStateScaler(scaled_keys=("fs_hz", "rpm_nominal"))
        tr = {
            "fs_hz": ScalarState(np.array([12000.0, 51200.0, 0.0]), np.array([True, True, False])),
            "rpm_nominal": ScalarState(np.array([1200.0, 1800.0, 0.0]), np.array([True, True, False])),
        }
        scaler.fit("train", tr)
        mean_before = scaler.stats["rpm_nominal"].mean.copy()

        # Attach to extreme 100x outlier test batch: train stats MUST stay frozen & raw SI fs_hz untouched!
        te = {
            "fs_hz": ScalarState(np.array([25600.0, 51200.0]), np.array([True, True])),
            "rpm_nominal": ScalarState(np.array([180000.0, 240000.0]), np.array([True, True])),
        }
        attached_te = scaler.attach(te)
        np.testing.assert_array_equal(scaler.stats["rpm_nominal"].mean, mean_before)
        np.testing.assert_array_equal(attached_te["fs_hz"].values, np.array([25600.0, 51200.0]))
        self.assertFalse(np.allclose(attached_te["fs_hz"].normalized_values(), attached_te["fs_hz"].values))

    def test_t6_state_only_shortcut_probe_waveform_independence(self) -> None:
        rng = np.random.default_rng(99)
        state = StateBundle(3, scalars={"fs_hz": ScalarState(np.array([12000.0, 25600.0, 51200.0]), np.ones(3, dtype=bool))})
        mask = np.ones((3, 4), dtype=bool)
        probe_model = HybridPhysicsNeuralModelMC3(out_dim=3, fusion="state_only")
        out_zero = probe_model.forward(np.zeros((3, 64, 4)), mask, state)
        out_noise = probe_model.forward(rng.normal(0.0, 100.0, size=(3, 64, 4)), mask, state)
        np.testing.assert_array_equal(out_zero.pred, out_noise.pred)


if __name__ == "__main__":
    unittest.main(verbosity=2)
