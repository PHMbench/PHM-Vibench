"""MV-SPAN v5 package: named descriptors, feature gates and one width scale.

Install in the existing PHMFactory X_model directory. The shared signal maps
remain in TSPN_tf_operators.py and TSPN_fusion.py; no data loader or trainer is
implemented here. `forward` returns ordinary classification logits.

This is a new model, not a checkpoint-compatible replacement for TSPN_fusion.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


VIEW_NAMES = (
    "identity", "hilbert", "wavefilter", "envelope", "stft_short",
    "morlet", "stft_long", "mexican_hat", "stockwell", "chirplet_up",
)
TF_ROWS = {"stft_short": 65, "morlet": 4, "stft_long": 65,
           "mexican_hat": 4, "stockwell": 5, "chirplet_up": 4}


def expected_feature_dims(channels: int, mode: str = "fine", bins: int = 16) -> OrderedDict:
    """Dimensions for the supplied, explicit seven-view transform configuration."""
    if channels < 1 or bins < 1 or mode not in {"fine", "coarse"}:
        raise ValueError("Require positive channels/bins and fine or coarse readout.")
    if mode == "fine":
        segments = bins + 1  # one global interval, followed by ordered local bins
        result = OrderedDict((name, channels * segments * 10) for name in VIEW_NAMES[:3])
        # Two carrier envelopes: ten segment statistics plus nine global extras.
        result["envelope"] = channels * (2 * segments * 10 + 2 * 9)
        for name, rows in TF_ROWS.items():
            result[name] = channels * rows * segments * 4
    else:
        result = OrderedDict((name, channels * 3) for name in VIEW_NAMES[:3])
        result["envelope"] = channels * 20
        for name, rows in TF_ROWS.items():
            groups = 8 if name.startswith("stft_") else rows
            result[name] = channels * groups * 4 * 2
    return OrderedDict((name, result[name]) for name in VIEW_NAMES)


def _entropy(power: Tensor, eps: float) -> Tensor:
    """Normalized Shannon entropy of a nonnegative energy distribution.

    The epsilon-smoothed distribution is uniform for an all-zero segment:
    its entropy is defined as one, not evidence for a healthy signal.
    """
    n = power.shape[-1]
    if n < 2:
        raise ValueError("Entropy needs at least two positions.")
    p = (power + eps) / (power.sum(-1, keepdim=True) + n * eps)
    return -(p * p.log()).sum(-1) / math.log(n)


def waveform_statistics(x: Tensor, eps: float = 1e-8) -> Tensor:
    """[..., time] -> [..., 10]; population moments, differentiable entropy.

    Order: mean, RMS, std, absolute mean, peak-to-peak, skewness, Pearson
    kurtosis, crest factor, time-energy entropy, demeaned spectral entropy.
    """
    if x.shape[-1] < 2 or not x.is_floating_point():
        raise ValueError("Waveform statistics require at least two real samples.")
    mean = x.mean(-1)
    centered = x - mean.unsqueeze(-1)
    second = centered.square().mean(-1)
    rms = (x.square().mean(-1) + eps).sqrt()
    std = (second + eps).sqrt()
    spectrum = torch.fft.rfft(centered, dim=-1, norm="ortho")
    power = spectrum.real.square() + spectrum.imag.square()
    weights = torch.ones_like(power)
    if x.shape[-1] % 2 == 0:
        weights[..., 1:-1] = 2.0
    else:
        weights[..., 1:] = 2.0
    values = (
        mean, rms, std, x.abs().mean(-1), x.amax(-1) - x.amin(-1),
        centered.pow(3).mean(-1) / std.pow(3),
        centered.pow(4).mean(-1) / (second + eps).square(),
        x.abs().amax(-1) / rms, _entropy(x.square(), eps),
        _entropy(power * weights, eps),
    )
    return torch.stack(values, -1)


def multiscale_waveform_features(x: Tensor, bins: int, eps: float) -> Tensor:
    """B,C,T -> B,(C*(bins+1)*10); no averaging across sensor channels."""
    if x.shape[-1] // bins < 2:
        raise ValueError("Local waveform bins need at least two samples each.")
    intervals = [x, *torch.tensor_split(x, bins, dim=-1)]
    return torch.stack([waveform_statistics(t, eps) for t in intervals], -2).flatten(1)


def time_frequency_features(coeff: Tensor, bins: int, eps: float,
                            log_floor: float, mode: str, row_groups: int) -> Tensor:
    """B,C,R,T complex coefficients -> coarse or fine real descriptors."""
    power = coeff.real.square() + coeff.imag.square()
    if mode == "coarse":
        grouped = torch.stack([p.mean(-2) for p in torch.tensor_split(power, row_groups, -2)], -2)
        log_power = (log_floor + grouped).log()
        intervals = torch.tensor_split(log_power, 4, dim=-1)
        result = []
        for part in intervals:
            mean = part.mean(-1)
            std = torch.linalg.vector_norm(part - mean.unsqueeze(-1), dim=-1) / math.sqrt(part.shape[-1])
            result.append(torch.stack((mean, std), -1))
        return torch.stack(result, -2).flatten(1)
    if mode != "fine" or power.shape[-1] // bins < 2:
        raise ValueError("Fine TF readout needs at least two valid centers in each bin.")
    # Keep every original frequency/scale row; partition only valid time centers.
    result = []
    for part in [power, *torch.tensor_split(power, bins, dim=-1)]:
        log_part = (part + log_floor).log()
        mean_log = log_part.mean(-1, keepdim=True)
        std_log = torch.linalg.vector_norm(log_part - mean_log, dim=-1) / math.sqrt(part.shape[-1])
        result.append(torch.stack(((part.mean(-1) + log_floor).log(), std_log,
                                   (part.amax(-1) + log_floor).log(), _entropy(part, eps)), -1))
    return torch.stack(result, -2).flatten(1)


class BoundedWaveFilter(nn.Module):
    """The existing WF Gaussian frequency response, with two bounded coordinates.

    Response exp(-((f-center)/(2*bandwidth))**2), shared across sensor channels.
    Bounds do not constitute a physical band-limit or a robustness certificate.
    """
    def __init__(self, center: float, bandwidth: float,
                 center_bounds: Sequence[float], bandwidth_bounds: Sequence[float]):
        super().__init__()
        bounds = torch.tensor([center_bounds, bandwidth_bounds], dtype=torch.float32)
        initial = torch.tensor([center, bandwidth], dtype=torch.float32)
        if (bounds.shape != (2, 2) or not torch.isfinite(bounds).all()
                or not ((bounds[:, 0] < initial) & (initial < bounds[:, 1])).all()
                or bounds[0, 0] <= 0 or bounds[0, 1] >= .5 or bounds[1, 0] <= 0):
            raise ValueError("WF needs positive valid bounds strictly containing its initial coordinates.")
        self.register_buffer("bounds", bounds)
        self.coordinates = nn.Parameter(torch.logit((initial - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])))

    def forward(self, x: Tensor) -> Tensor:
        effective = self.bounds[:, 0] + self.coordinates.sigmoid() * (self.bounds[:, 1] - self.bounds[:, 0])
        frequency = torch.fft.rfftfreq(x.shape[-1], device=x.device, dtype=x.dtype)
        mask = torch.exp(-((frequency - effective[0]) / (2 * effective[1])).square())
        return torch.fft.irfft(torch.fft.rfft(x, dim=-1, norm="ortho") * mask,
                               n=x.shape[-1], dim=-1, norm="ortho")


WAVEFORM_STATS = (
    "mean", "rms", "std", "absolute_mean", "peak_to_peak", "skewness",
    "pearson_kurtosis", "crest_factor", "time_energy_entropy", "spectral_entropy",
)
TF_STATS = ("log_mean_power", "std_log_power", "log_peak_power", "time_energy_entropy")
ENVELOPE_EXTRAS = (
    "log_modulation_energy_0", "log_modulation_energy_1", "log_modulation_energy_2",
    "log_band_kurtosis", "log_envelope_cv2", "asinh_teager_ratio",
    "envelope_correlation_lag_16", "envelope_correlation_lag_32",
    "envelope_correlation_lag_64",
)


def descriptor_names(channels: int, mode: str = "fine", bins: int = 16) -> OrderedDict:
    """Names in the exact flatten order, including the envelope's appended extras.

    A name indexes an analysis coordinate, not a calibrated fault frequency or
    a causal factor. Generate on demand; names are not checkpoint tensors.
    """
    dims = expected_feature_dims(channels, mode, bins)
    segments = ("global", *(f"local_{i:02d}" for i in range(bins)))
    names = OrderedDict()
    for view in VIEW_NAMES[:3]:
        if mode == "fine":
            names[view] = tuple(f"{view}/channel_{c}/{seg}/{stat}"
                                for c in range(channels) for seg in segments for stat in WAVEFORM_STATS)
        else:
            names[view] = tuple(f"{view}/channel_{c}/global/{stat}"
                                for c in range(channels) for stat in ("rms", "std", "absolute_mean"))
    if mode == "fine":
        local = tuple(f"envelope/channel_{c}/carrier_{k}/{seg}/{stat}"
                      for c in range(channels) for k in range(2)
                      for seg in segments for stat in WAVEFORM_STATS)
        extras = tuple(f"envelope/channel_{c}/carrier_{k}/global/{stat}"
                       for c in range(channels) for k in range(2) for stat in ENVELOPE_EXTRAS)
        names["envelope"] = local + extras
    else:
        names["envelope"] = tuple(f"envelope/channel_{c}/carrier_{k}/global/{stat}"
                                  for c in range(channels) for k in range(2)
                                  for stat in ("log_mean_envelope", *ENVELOPE_EXTRAS))
    for view, rows in TF_ROWS.items():
        if mode == "fine":
            names[view] = tuple(f"{view}/channel_{c}/row_{r}/{seg}/{stat}"
                                for c in range(channels) for r in range(rows)
                                for seg in segments for stat in TF_STATS)
        else:
            groups = 8 if view.startswith("stft_") else rows
            names[view] = tuple(f"{view}/channel_{c}/row_group_{r}/local_{t:02d}/{stat}"
                                for c in range(channels) for r in range(groups)
                                for t in range(4) for stat in ("mean_log_power", "std_log_power"))
    names = OrderedDict((view, names[view]) for view in VIEW_NAMES)
    if any(len(names[view]) != d for view, d in dims.items()):
        raise RuntimeError("Descriptor naming and readout dimensions disagree.")
    return names


def scaled_widths(width_base: int = 16, width_scale: int = 2) -> dict:
    """One scalar changes every hidden width; input/output dimensions never scale."""
    if type(width_base) is not int or width_base < 1:
        raise ValueError("width_base must be a positive integer (study value: 16).")
    if type(width_scale) is not int or width_scale not in (1, 2, 3, 4):
        raise ValueError("width_scale must be one of the integers 1, 2, 3, 4.")
    e = width_base * width_scale
    return {"embedding": e, "branch_hidden": 2 * e,
            "gate_hidden": (2 * e, e), "fusion_hidden": (4 * e, 2 * e)}


class FeatureGatedClassifier(nn.Module):
    """D feature weights after descriptor normalization and before view encoders.

    feature: v = u * 2*sigmoid(G(u)); main model.
    none:    v = u; deletion control (fewer parameters).
    additive_control: v = u + (2*sigmoid(G(u))-1); exact same network/parameter
                      count as feature, but bounded additive rather than
                      multiplicative conditioning. A capacity/mechanism control.
    view_control: repeat J predicted weights over each view's coordinates;
                  same location and context, but fewer output parameters.

    All modes share the same asinh -> per-view affine-free LayerNorm -> encode
    -> joint classifier. No second normalization erases the applied feature gate.
    """
    def __init__(self, feature_dims: Mapping[str, int], classes: int,
                 width_base: int = 16, width_scale: int = 2,
                 gate_mode: str = "feature", fusion: str = "joint"):
        super().__init__()
        if type(classes) is not int or classes < 2 or not feature_dims:
            raise ValueError("Require at least two classes and nonempty feature groups.")
        if any(type(d) is not int or d < 1 for d in feature_dims.values()):
            raise ValueError("Feature dimensions must be positive integers.")
        if gate_mode not in {"feature", "none", "additive_control", "view_control"}:
            raise ValueError("Unknown gate_mode; use feature, none, additive_control or view_control.")
        if fusion not in {"joint", "additive"} or (fusion == "additive" and gate_mode != "none"):
            raise ValueError("The additive fusion diagnostic requires gate_mode=none.")
        self.feature_dims = OrderedDict(feature_dims)
        self.classes, self.gate_mode, self.fusion = classes, gate_mode, fusion
        self.width_base, self.width_scale = width_base, width_scale
        self.widths = scaled_widths(width_base, width_scale)
        self.embedding = e = self.widths["embedding"]
        self.dimension = D = sum(self.feature_dims.values())
        self.view_count = J = len(self.feature_dims)
        self.normalizers = nn.ModuleDict({name: nn.LayerNorm(d, eps=1e-5, elementwise_affine=False)
                                         for name, d in self.feature_dims.items()})
        # Construct shared prediction modules before the optional gate. With the
        # same RNG seed, joint modes start from identical encoder/head weights.
        self.encoders = nn.ModuleDict({name: nn.Sequential(
            nn.Linear(d, 2 * e), nn.GELU(), nn.Linear(2 * e, e), nn.GELU())
            for name, d in self.feature_dims.items()})
        if fusion == "joint":
            self.head = nn.Sequential(nn.Linear(J * e, 4 * e), nn.GELU(),
                                      nn.Linear(4 * e, 2 * e), nn.GELU(), nn.Linear(2 * e, classes))
        else:
            joint_params = (J * e + 1) * (4 * e) + (4 * e + 1) * (2 * e) + (2 * e + 1) * classes
            per_view_constant = 2 * e + (2 * e + 1) * classes
            self.additive_width = max(1, round((joint_params / J - per_view_constant) / (3 * e + 1)))
            self.heads = nn.ModuleDict({name: nn.Sequential(
                nn.Linear(e, self.additive_width), nn.GELU(),
                nn.Linear(self.additive_width, 2 * e), nn.GELU(), nn.Linear(2 * e, classes))
                for name in self.feature_dims})
        self.gate = None
        if gate_mode != "none":
            outputs = J if gate_mode == "view_control" else D
            self.gate = nn.Sequential(nn.Linear(D, 2 * e), nn.GELU(),
                                      nn.Linear(2 * e, e), nn.GELU(), nn.Linear(e, outputs))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        self.register_buffer("group_sizes", torch.tensor(tuple(self.feature_dims.values()), dtype=torch.long),
                             persistent=False)

    def prepare_features(self, features: Mapping[str, Tensor]) -> Tensor:
        """Normalize named descriptors before gating; no target-fitted state."""
        if tuple(features) != tuple(self.feature_dims):
            raise ValueError("Feature identity/order differs from the declared readouts.")
        values = []
        for name, dimension in self.feature_dims.items():
            z = features[name]
            if z.ndim != 2 or z.shape[1] != dimension or not z.is_floating_point() or not torch.isfinite(z).all():
                raise ValueError(f"{name}: expected finite floating B,{dimension} features.")
            values.append(self.normalizers[name](torch.asinh(z)))
        return torch.cat(values, -1)

    def feature_weights(self, u: Tensor) -> Tensor:
        """Returns B,D weights (or additive-control coefficients, not importance)."""
        if self.gate is None:
            return torch.ones_like(u)
        weights = 2 * torch.sigmoid(self.gate(u))
        if self.gate_mode == "view_control":
            weights = torch.repeat_interleave(weights, self.group_sizes, dim=-1)
        return weights

    def forward_from_normalized(self, u: Tensor, *,
                                feature_mask: Tensor | None = None,
                                conditioning_mask: Tensor | None = None,
                                frozen_weights: Tensor | None = None) -> dict:
        """Intervene on normalized descriptors of a fixed predictor.

        feature_mask removes direct values and keeps those output coordinates
        zero, including for the additive control. For v4 compatibility it also
        masks the conditioning input when conditioning_mask is omitted.
        An explicit conditioning_mask overrides that context choice:
          direct only: feature_mask=m, conditioning_mask=ones;
          context only: feature_mask=None, conditioning_mask=m;
          both paths: feature_mask=m, conditioning_mask=m.
        frozen_weights caches weights from the unmodified input, detached from
        the input graph. It is an evaluation operation, not a training option.
        Combining frozen_weights and conditioning_mask is ambiguous and rejected.
        Original LayerNorm outputs are not recomputed after masking. A masked
        normalized coordinate is not a deleted physical measurement.
        """
        if u.ndim != 2 or u.shape[1] != self.dimension or not torch.isfinite(u).all():
            raise ValueError(f"Expected finite normalized B,{self.dimension} features.")
        for name, mask in (("feature_mask", feature_mask), ("conditioning_mask", conditioning_mask)):
            if mask is not None and (
                    tuple(mask.shape) not in {(self.dimension,), tuple(u.shape)}
                    or mask.device != u.device
                    or not torch.all((mask == 0) | (mask == 1))):
                raise ValueError(f"{name} must be binary, D or B,D, on the same device.")
        if frozen_weights is not None and conditioning_mask is not None:
            raise ValueError("Use cached frozen weights OR a conditioning mask, not both.")
        values = u if feature_mask is None else u * feature_mask
        context_mask = feature_mask if conditioning_mask is None else conditioning_mask
        context = u if context_mask is None else u * context_mask
        weights = self.feature_weights(context) if frozen_weights is None else frozen_weights.detach()
        if (weights.shape != u.shape or weights.device != u.device or not torch.isfinite(weights).all()
                or not torch.all((weights >= 0) & (weights <= 2))):
            raise ValueError("Weights must have shape B,D, be finite and lie in [0,2].")
        modulated = (values + (weights - 1) if self.gate_mode == "additive_control" else values * weights)
        if feature_mask is not None:
            modulated = modulated * feature_mask
        pieces = modulated.split(tuple(self.feature_dims.values()), dim=-1)
        embeddings = OrderedDict((name, self.encoders[name](block))
                                 for name, block in zip(self.feature_dims, pieces))
        if self.fusion == "joint":
            logits = self.head(torch.cat(tuple(embeddings.values()), dim=-1))
        else:
            logits = torch.stack([self.heads[name](h) for name, h in embeddings.items()]).sum(0)
        return {"logits": logits, "weights": weights,
                "modulated_features": modulated, "embeddings": embeddings}

    def forward(self, features: Mapping[str, Tensor]) -> Tensor:
        return self.forward_from_normalized(self.prepare_features(features))["logits"]

    def forward_details(self, features: Mapping[str, Tensor]) -> dict:
        u = self.prepare_features(features)
        return {**self.forward_from_normalized(u), "normalized_features": u}


class Model(nn.Module):
    """Native Model(args, metadata=None) interface; returns B,K logits.

    Required args: in_channels, num_classes, branches (the seven existing
    analysis specifications), wf. Configuration supplies optional architecture
    settings. No reference checkpoint or special DG Task path is needed.
    """
    def __init__(self, args, metadata=None):
        super().__init__()
        # Reuse the installed shared operator implementations, not copied kernels.
        from .TSPN_fusion import GaussianBands, analytic_envelope
        from .TSPN_tf_operators import TimeFrequencyBranch
        self._analytic_envelope = analytic_envelope
        self.in_channels = int(args.in_channels)
        self.classes = int(args.num_classes)
        self.readout_mode = getattr(args, "readout_mode", "fine")
        self.bins = int(getattr(args, "fine_time_bins", 16))
        self.eps = float(getattr(args, "feature_epsilon", 1e-8))
        self.log_floor = float(getattr(args, "tf_log_floor", .001))
        if self.eps <= 0 or self.log_floor <= 0:
            raise ValueError("Positive, explicit feature epsilon and log floor are required.")
        specs = {item["name"]: dict(item) for item in args.branches}
        if len(args.branches) != 7 or set(specs) != set(VIEW_NAMES[3:]):
            raise ValueError("Declare exactly the existing seven named analysis views.")
        self.wf = BoundedWaveFilter(**dict(args.wf))
        env = specs["envelope"]
        self.carrier = GaussianBands(**env["carrier"])
        self.modulation = GaussianBands(**env["modulation"])
        self.lags = tuple(env["diagnostics"]["lags"])
        if (self.carrier.count, self.modulation.count, self.lags) != (2, 3, (16, 32, 64)):
            raise ValueError("This declared envelope readout requires 2 carriers, 3 modulation bands and lags 16/32/64.")
        if float(env["diagnostics"]["epsilon"]) != self.eps:
            raise ValueError("Envelope diagnostics and feature_epsilon must agree.")
        self.transforms = nn.ModuleDict()
        self.coarse_groups = {}
        for name, rows in TF_ROWS.items():
            spec = specs[name]
            branch = TimeFrequencyBranch(spec["type"], self.in_channels,
                                         spec["transform"], spec["readout"])
            if branch.transform.row_count != rows:
                raise ValueError(f"{name}: changed rows require an explicit dimension/config revision.")
            self.transforms[name] = branch.transform
            self.coarse_groups[name] = 8 if name.startswith("stft_") else rows
        self.feature_dims = expected_feature_dims(self.in_channels, self.readout_mode, self.bins)
        obsolete = ("branch_hidden", "embedding_dim", "fusion_hidden", "gate_hidden", "gate_enabled")
        present = [key for key in obsolete if hasattr(args, key)]
        if present:
            raise ValueError(f"Obsolete v3 width/gate keys: {present}; use width_base, width_scale, gate_mode.")
        self.classifier = FeatureGatedClassifier(
            self.feature_dims, self.classes,
            width_base=getattr(args, "width_base", 16),
            width_scale=getattr(args, "width_scale", 2),
            gate_mode=getattr(args, "gate_mode", "feature"),
            fusion=getattr(args, "fusion", "joint"))

    def _envelope_features(self, x: Tensor) -> Tensor:
        n = x.shape[-1]
        if n <= max(self.lags) + 1:
            raise ValueError("Envelope lag correlations need measured overlapping pairs.")
        self.carrier.check_grid(n)
        self.modulation.check_grid(n)
        frequency = torch.fft.rfftfreq(n, device=x.device, dtype=x.dtype)
        spectrum = torch.fft.rfft(x, dim=-1, norm="ortho")
        filtered = torch.fft.irfft(spectrum[:, :, None] * self.carrier(frequency)[None, None],
                                  n=n, dim=-1, norm="ortho")
        envelope = self._analytic_envelope(filtered)
        mean = envelope.mean(-1, keepdim=True)
        centered = envelope - mean
        power = torch.fft.rfft(centered, dim=-1, norm="ortho").abs().square()
        masks = self.modulation(frequency)
        masks = masks / masks.sum(-1, keepdim=True)
        energy = torch.einsum("bckf,mf->bckm", power, masks)
        yc = filtered - filtered.mean(-1, keepdim=True)
        variance = yc.square().mean(-1, keepdim=True)
        kurtosis = yc.pow(4).mean(-1, keepdim=True) / (variance + self.eps).square()
        cv2 = centered.square().mean(-1, keepdim=True) / (mean.square() + self.eps)
        teager = (filtered[..., 1:-1].square() - filtered[..., :-2] * filtered[..., 2:]).mean(-1, keepdim=True)
        teager = teager / (filtered.square().mean(-1, keepdim=True) + self.eps)
        extras = [energy.log1p(), kurtosis.log1p(), cv2.log1p(), torch.asinh(teager)]
        for lag in self.lags:
            left, right = centered[..., :-lag], centered[..., lag:]
            denom = ((left.square().mean(-1, keepdim=True) + self.eps) *
                     (right.square().mean(-1, keepdim=True) + self.eps)).sqrt()
            extras.append((left * right).mean(-1, keepdim=True) / denom)
        extra = torch.cat(extras, -1)
        if self.readout_mode == "coarse":
            return torch.cat((mean.log1p(), extra), -1).flatten(1)
        local = multiscale_waveform_features(envelope.flatten(1, 2), self.bins, self.eps)
        return torch.cat((local, extra.flatten(1)), -1)

    def extract_features(self, x: Tensor) -> OrderedDict:
        if (x.ndim != 3 or x.shape[1] != 4096 or x.shape[2] != self.in_channels
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("MV-SPAN feature-gated configuration expects finite float B,4096,C input from native DataFactory.")
        signal = x.transpose(1, 2)
        waveforms = OrderedDict(identity=signal, hilbert=self._analytic_envelope(signal),
                                wavefilter=self.wf(signal))
        features = OrderedDict()
        for name, value in waveforms.items():
            if self.readout_mode == "fine":
                features[name] = multiscale_waveform_features(value, self.bins, self.eps)
            else:
                centered = value - value.mean(-1, keepdim=True)
                features[name] = torch.stack(((value.square().mean(-1) + self.eps).sqrt(),
                                              (centered.square().mean(-1) + self.eps).sqrt(),
                                              value.abs().mean(-1)), -1).flatten(1)
        features["envelope"] = self._envelope_features(signal)
        for name, transform in self.transforms.items():
            features[name] = time_frequency_features(transform.coefficients(x), self.bins,
                                                    self.eps, self.log_floor, self.readout_mode,
                                                    self.coarse_groups[name])
        return OrderedDict((name, features[name]) for name in VIEW_NAMES)

    def forward(self, x: Tensor, data_id=None, task_id=None) -> Tensor:
        return self.classifier(self.extract_features(x))

    def forward_details(self, x: Tensor) -> dict:
        features = self.extract_features(x)
        return {**self.classifier.forward_details(features), "features": features}

    def descriptor_names(self) -> OrderedDict:
        return descriptor_names(self.in_channels, self.readout_mode, self.bins)
