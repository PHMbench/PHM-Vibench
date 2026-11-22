"""MV-SPAN package: named descriptors, feature gates and one width scale.

Install in the existing PHMFactory X_model directory. The shared signal maps
remain in TSPN_tf_operators.py and TSPN_fusion.py; no data loader or trainer is
implemented here. `forward` returns ordinary classification logits.

Supports both the historical v5 unstructured dense gate (`gate_arch='dense'`,
`descriptor_norm='view'`, default for checkpoint compatibility) and the v6
coordinate-aligned cross-view residual gate (`gate_arch='aligned'`,
`descriptor_norm='stat'`), as well as explicit `active_views` subsets.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from functools import partial

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .TSPN_fusion import GaussianBands


VIEW_NAMES = (
    "identity", "hilbert", "wavefilter", "envelope", "stft_short",
    "morlet", "stft_long", "mexican_hat", "stockwell", "chirplet_up",
)
TF_ROWS = {"stft_short": 65, "morlet": 4, "stft_long": 65,
           "mexican_hat": 4, "stockwell": 5, "chirplet_up": 4}


def expected_layout_specs(
    channels: int,
    mode: str = "fine",
    bins: int = 16,
    active_views: Sequence[str] | None = None,
) -> OrderedDict[str, tuple[tuple[int, int, int, int], ...]]:
    """Return 4D sub-block layouts (C, R, S, M) in exact flatten order."""
    if channels < 1 or bins < 1 or mode not in {"fine", "coarse", "anchored_ms"}:
        raise ValueError("Require positive channels/bins and fine, coarse or anchored_ms readout.")
    selected = tuple(VIEW_NAMES if active_views is None else active_views)
    if not selected or len(set(selected)) != len(selected) or any(v not in VIEW_NAMES for v in selected):
        raise ValueError(f"active_views must be a nonempty unique subset of {VIEW_NAMES}.")
    selected = tuple(v for v in VIEW_NAMES if v in selected)
    layouts: dict[str, tuple[tuple[int, int, int, int], ...]] = {}
    if mode in ("fine", "anchored_ms"):
        segments = bins + 1
        for name in VIEW_NAMES[:3]:
            layouts[name] = ((channels, 1, segments, 10),)
        layouts["envelope"] = ((channels, 2, segments, 10), (channels, 2, 1, 9))
        for name, rows in TF_ROWS.items():
            layouts[name] = ((channels, rows, segments, 4),)
    else:
        for name in VIEW_NAMES[:3]:
            layouts[name] = ((channels, 1, 1, 3),)
        layouts["envelope"] = ((channels, 2, 1, 10),)
        for name, rows in TF_ROWS.items():
            groups = 8 if name.startswith("stft_") else rows
            layouts[name] = ((channels, groups, 4, 2),)
    return OrderedDict((name, layouts[name]) for name in selected)


def expected_feature_dims(
    channels: int,
    mode: str = "fine",
    bins: int = 16,
    active_views: Sequence[str] | None = None,
) -> OrderedDict[str, int]:
    """Dimensions for the supplied transform configuration."""
    layouts = expected_layout_specs(channels, mode, bins, active_views=active_views)
    return OrderedDict(
        (name, sum(c * r * s * m for c, r, s, m in blocks))
        for name, blocks in layouts.items()
    )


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
    if mode not in ("fine", "anchored_ms") or power.shape[-1] // bins < 2:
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

    Response exp(-((f-center)/(2*bandwidth))**2). With channels==1 the two
    coordinates are shared across sensor channels (the historical behavior);
    with channels>1 each sensor channel owns an independent bounded pair,
    initialized at deterministic offsets around the declared pair (channel 0
    exact). Bounds do not constitute a physical band-limit or robustness proof.
    """
    def __init__(self, center: float, bandwidth: float,
                 center_bounds: Sequence[float], bandwidth_bounds: Sequence[float],
                 channels: int = 1, channel_jitter: float = 0.05):
        super().__init__()
        bounds = torch.tensor([center_bounds, bandwidth_bounds], dtype=torch.float32)
        initial = torch.tensor([center, bandwidth], dtype=torch.float32)
        if (bounds.shape != (2, 2) or not torch.isfinite(bounds).all()
                or not ((bounds[:, 0] < initial) & (initial < bounds[:, 1])).all()
                or bounds[0, 0] <= 0 or bounds[0, 1] >= .5 or bounds[1, 0] <= 0):
            raise ValueError("WF needs positive valid bounds strictly containing its initial coordinates.")
        self.register_buffer("bounds", bounds)
        self.channels = int(channels)
        if self.channels < 1:
            raise ValueError("WF channels must be a positive int.")
        if self.channels == 1:
            self.coordinates = nn.Parameter(
                torch.logit((initial - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])))
        else:
            offsets = torch.arange(self.channels, dtype=torch.float32) / (self.channels - 1)
            span = bounds[:, 1] - bounds[:, 0]
            shifted = initial[None, :] + (float(channel_jitter) * span)[None, :] * offsets[:, None]
            keep = 0.05 * span
            shifted = shifted.clamp(min=(bounds[:, 0] + keep)[None, :], max=(bounds[:, 1] - keep)[None, :])
            shifted[0] = initial
            self.coordinates = nn.Parameter(
                torch.logit((shifted - bounds[:, 0][None, :]) / span[None, :]))

    def effective_parameters(self) -> Tensor:
        return self.bounds[:, 0] + self.coordinates.sigmoid() * (self.bounds[:, 1] - self.bounds[:, 0])

    def forward(self, x: Tensor) -> Tensor:
        effective = self.effective_parameters()
        frequency = torch.fft.rfftfreq(x.shape[-1], device=x.device, dtype=x.dtype)
        if effective.ndim == 1:
            mask = torch.exp(-((frequency - effective[0]) / (2 * effective[1])).square())
        else:
            mask = torch.exp(-((frequency[None, :] - effective[:, 0:1])
                               / (2 * effective[:, 1:2])).square())
        return torch.fft.irfft(torch.fft.rfft(x, dim=-1, norm="ortho") * mask,
                               n=x.shape[-1], dim=-1, norm="ortho")


class ChannelGaussianBands(GaussianBands):
    """GaussianBands with independent per-sensor-channel bounded centers/widths.

    The parent constructor validates the declared vectors and bounds and keeps
    them shared; this subclass replaces the two parameters with (channels, N)
    logit coordinates at deterministic offsets around the declared values
    (channel 0 exact, others shifted by channel_jitter * bound_span * c/(C-1),
    clamped to keep >=5% of the span from either edge). parameters_in_frequency
    broadcasts the shared bounds against the (C, N) parameters unchanged.
    """
    def __init__(self, centers, widths, center_bounds, width_bounds,
                 channels: int, channel_jitter: float = 0.05):
        super().__init__(centers, widths, center_bounds, width_bounds)
        if type(channels) is not int or channels < 2:
            raise ValueError("ChannelGaussianBands requires channels >= 2.")
        if not 0.0 <= float(channel_jitter) < 0.5:
            raise ValueError("channel_jitter must lie in [0, 0.5).")
        offsets = torch.arange(channels, dtype=torch.float32) / (channels - 1)

        def channelize(initial: Tensor, limits: Tensor) -> nn.Parameter:
            span = limits[:, 1] - limits[:, 0]
            keep = 0.05 * span
            shifted = initial[None, :] + (float(channel_jitter) * span)[None, :] * offsets[:, None]
            shifted = shifted.clamp(min=(limits[:, 0] + keep)[None, :],
                                    max=(limits[:, 1] - keep)[None, :])
            shifted[0] = initial
            return nn.Parameter(torch.logit((shifted - limits[:, 0][None, :]) / span[None, :]))

        self.center_parameter = channelize(torch.as_tensor(centers, dtype=torch.float32),
                                           self.center_bounds)
        self.width_parameter = channelize(torch.as_tensor(widths, dtype=torch.float32),
                                          self.width_bounds)

    def forward(self, frequency: Tensor) -> Tensor:
        center, width = self.parameters_in_frequency()  # (C, N), (C, N)
        return torch.exp(-.5 * ((frequency[None, None, :] - center[:, :, None])
                                / width[:, :, None]).square())

    @property
    def count(self) -> int:
        return int(self.center_parameter.shape[-1])


# Band-partition feasible caps (normalized cycles/sample). The low edge is
# shared except chirplet (rate-margin constrained); the high edges follow each
# operator's constructor validation with ~10% parameter bounds and safety
# margin: CWT pseudo-frequency c/(2 pi a) with c=6 (morlet) / sqrt(2)
# (mexican_hat) must keep (c+3)/(2 pi a_lo) < 0.5 at the 0.9a scale bound;
# Stockwell needs f_hi*1.1*(1+3/(2 pi wf)) < 0.5; chirplet rate margin
# |rate|max*radius+3/(2 pi sigma) ~ 0.06; wavefilter/envelope keep Gaussian
# support margins below Nyquist.
MOSPE_BANDS = {
    "wavefilter": (0.02, 0.42),
    "envelope": (0.02, 0.42),
    "morlet": (0.02, 0.29),
    "mexican_hat": (0.02, 0.14),
    "stockwell": (0.02, 0.30),
    "chirplet_up": (0.068, 0.385),
}
MOSPE_VIEWS = ("wavefilter", "envelope", "morlet", "mexican_hat", "stockwell", "chirplet_up")
MOSPE_CHIRP_RATES = ((2e-4, (1e-4, 3e-4)), (0.0, (-1e-4, 1e-4)), (-2e-4, (-3e-4, -1e-4)))


def _log_bands(lo: float, hi: float, k_total: int, overlap: float = 0.2):
    """K log-frequency bands with fractional adjacent overlap (no RNG)."""
    length = math.log(hi) - math.log(lo)
    width = length / (k_total - overlap * (k_total - 1))
    bands = []
    for i in range(k_total):
        start = math.log(lo) + i * (1 - overlap) * width
        bands.append((math.exp(start), math.exp(start + width)))
    return bands


def mospe_expert_spec(view: str, k: int, k_total: int, base_spec: Mapping):
    """Deterministic constructor kwargs for expert k of a sparse learnable view.

    Wide-Q on even experts (band linear width * 0.8), narrow-Q on odd (*0.35);
    ~10% bounds around each new initial (matching the historical bound style).
    Chirplet experts rotate {up, zero, down} chirp rates. Returns the mapping
    consumed by the view's operator constructors (WaveFilter dict, envelope
    carrier dict, or TF transform dict).
    """
    if view not in MOSPE_VIEWS:
        raise ValueError(f"MoSPE experts are defined for {MOSPE_VIEWS}, not {view!r}.")
    if not 0 <= k < k_total:
        raise ValueError("expert index out of range")
    lo, hi = MOSPE_BANDS[view]
    band_lo, band_hi = _log_bands(lo, hi, k_total)[k]
    wide = (k % 2 == 0)
    transform = dict(base_spec["transform"]) if "transform" in base_spec else dict(base_spec)
    if view == "wavefilter":
        center = math.sqrt(band_lo * band_hi)
        bandwidth = (band_hi - band_lo) * (0.8 if wide else 0.35)
        return {"center": center, "bandwidth": bandwidth,
                "center_bounds": [max(0.008, center - 0.4 * bandwidth), min(0.49, center + 0.4 * bandwidth)],
                "bandwidth_bounds": [0.9 * bandwidth, 1.1 * bandwidth]}
    if view == "envelope":
        carrier = dict(base_spec["carrier"])
        modulation = dict(base_spec["modulation"])
        width_log = math.log(band_hi) - math.log(band_lo)
        c1 = math.exp(math.log(band_lo) + 0.25 * width_log)
        c2 = math.exp(math.log(band_lo) + 0.75 * width_log)
        wc = min(0.025, 0.2 * (c2 - c1))
        carrier.update(centers=[c1, c2], widths=[wc, wc],
                       center_bounds=[[max(0.006, c - 0.1 * c), c + 0.1 * c] for c in (c1, c2)],
                       width_bounds=[[0.9 * wc, 1.1 * wc]] * 2)
        return {"carrier": carrier, "modulation": modulation}
    # Time-frequency operators: R geometric in-band rows.
    rows = {"morlet": 4, "mexican_hat": 4, "stockwell": 5, "chirplet_up": 4}[view]
    start = math.log(band_lo)
    width_log = math.log(band_hi) - math.log(band_lo)
    freqs = [math.exp(start + (j + 0.5) * width_log / rows) for j in range(rows)]
    if view in ("morlet", "mexican_hat"):
        center = 6.0 if view == "morlet" else math.sqrt(2.)
        scales = [center / (2 * math.pi * f) for f in freqs]
        transform.update(scales=scales,
                         scale_bounds=[[0.9 * a, 1.1 * a] for a in scales])
        return transform
    transform.update(frequencies=freqs,
                     frequency_bounds=[[0.9 * f, 1.1 * f] for f in freqs])
    if view == "chirplet_up":
        rate, rate_bounds = MOSPE_CHIRP_RATES[k % len(MOSPE_CHIRP_RATES)]
        transform.update(chirp_rate=rate, chirp_rate_bounds=list(rate_bounds))
    return transform


class ExpertRouter(nn.Module):
    """Two-feature soft router over K operator experts of one view."""

    def __init__(self):
        super().__init__()
        self.w_route = nn.Parameter(torch.tensor([1.0, 0.25]))
        self.log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, summaries: Tensor) -> Tensor:
        # summaries: (B, K, 2) raw pre-normalization statistics.
        standard = (summaries - summaries.mean(dim=1, keepdim=True)) / (
            summaries.std(dim=1, keepdim=True) + 1e-6)
        logits = torch.einsum("bks,s->bk", standard, self.w_route) / torch.exp(self.log_tau)
        logits = logits - logits.mean(dim=1, keepdim=True)
        return torch.softmax(logits, dim=1)


def _descriptor_summary(z: Tensor, eps: float) -> Tensor:
    """log-RMS and kurtosis of a raw descriptor row (pre asinh/normalization)."""
    centered = z - z.mean(dim=-1, keepdim=True)
    log_rms = 0.5 * torch.log(z.square().mean(dim=-1) + eps)
    fourth = centered.pow(4).mean(dim=-1)
    var = centered.square().mean(dim=-1)
    kurtosis = fourth / (var.square() + eps)
    return torch.stack((log_rms, kurtosis), dim=-1)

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


def descriptor_names(
    channels: int,
    mode: str = "fine",
    bins: int = 16,
    active_views: Sequence[str] | None = None,
) -> OrderedDict:
    """Names in the exact flatten order, including the envelope's appended extras.

    A name indexes an analysis coordinate, not a calibrated fault frequency or
    a causal factor. Generate on demand; names are not checkpoint tensors.
    """
    dims = expected_feature_dims(channels, mode, bins, active_views=active_views)
    segments = ("global", *(f"local_{i:02d}" for i in range(bins)))
    names = OrderedDict()
    for view in VIEW_NAMES[:3]:
        if view not in dims:
            continue
        if mode == "fine":
            names[view] = tuple(f"{view}/channel_{c}/{seg}/{stat}"
                                for c in range(channels) for seg in segments for stat in WAVEFORM_STATS)
        else:
            names[view] = tuple(f"{view}/channel_{c}/global/{stat}"
                                for c in range(channels) for stat in ("rms", "std", "absolute_mean"))
    if "envelope" in dims:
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
        if view not in dims:
            continue
        if mode == "fine":
            names[view] = tuple(f"{view}/channel_{c}/row_{r}/{seg}/{stat}"
                                for c in range(channels) for r in range(rows)
                                for seg in segments for stat in TF_STATS)
        else:
            groups = 8 if view.startswith("stft_") else rows
            names[view] = tuple(f"{view}/channel_{c}/row_group_{r}/local_{t:02d}/{stat}"
                                for c in range(channels) for r in range(groups)
                                for t in range(4) for stat in ("mean_log_power", "std_log_power"))
    names = OrderedDict((view, names[view]) for view in dims)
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


class StatBlockNormalizer(nn.Module):
    """Affine-free per-statistic LayerNorm across (channel, row, segment) positions.

    Prevents heterogeneous physical units (e.g. negative log-power vs [0,1]
    entropy) from shifting zero-energy baselines away from zero or crushing
    low-variance statistic families. Contains zero learnable parameters and
    zero target-fitted running buffers.
    """
    def __init__(self, sub_shapes: Sequence[tuple[int, int, int, int]], eps: float = 1e-5):
        super().__init__()
        self.sub_shapes = tuple(tuple(int(v) for v in s) for s in sub_shapes)
        self.sub_dims = tuple(c * r * s * m for c, r, s, m in self.sub_shapes)
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        pieces = x.split(self.sub_dims, dim=-1) if len(self.sub_dims) > 1 else (x,)
        outputs = []
        for piece, (c, r, s, m) in zip(pieces, self.sub_shapes):
            positions = c * r * s
            if positions >= 4 and m > 1:
                grouped = piece.reshape(piece.shape[0], positions, m).transpose(1, 2)
                normed = F.layer_norm(grouped, (positions,), eps=self.eps)
                outputs.append(normed.transpose(1, 2).reshape(piece.shape[0], positions * m))
            else:
                outputs.append(F.layer_norm(piece, (positions * m,), eps=self.eps))
        return torch.cat(outputs, dim=-1) if len(outputs) > 1 else outputs[0]


class BoundedCoarseAffine(nn.Module):
    """Tanh-bounded per-coordinate affine calibration of one coarse view (v7.3 G2).

    The normalization stays the disabled arm's affine-free LayerNorm; on top of
    it the coarse readout gains gamma = 1 + GAIN_BOUND * tanh(w) and
    beta = BIAS_BOUND * tanh(b). Both parameters start at the exact identity
    (zeros, a deterministic draw that leaves the baseline RNG stream and the
    switch-off state dictionary bit-identical to v7.2), yet every coordinate is
    live immediately: the first optimizer step moves w/b and the change acts on
    the existing O(1) coarse descriptors, instead of first having to grow a new
    residual signal from zero. The bounds mirror the AC gate's non-destructive
    range: gamma in [0.15, 1.85] cannot annihilate a view or explode early, and
    beta stays within half the unit-variance normalized spread.
    """
    GAIN_BOUND = 0.85
    BIAS_BOUND = 0.5

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        if type(dim) is not int or dim < 1:
            raise ValueError("BoundedCoarseAffine needs a positive integer width.")
        self.dim = dim
        self.eps = float(eps)
        self.scale_raw = nn.Parameter(torch.zeros(dim))
        self.shift_raw = nn.Parameter(torch.zeros(dim))

    def effective_affine(self) -> tuple[Tensor, Tensor]:
        return (1.0 + self.GAIN_BOUND * torch.tanh(self.scale_raw),
                self.BIAS_BOUND * torch.tanh(self.shift_raw))

    def forward(self, x: Tensor) -> Tensor:
        gamma, beta = self.effective_affine()
        return F.layer_norm(x, (self.dim,), eps=self.eps) * gamma + beta


class AlignedCrossViewGate(nn.Module):
    """Coordinate-aligned, leave-self-out cross-view residual gate.

    Properties:
    1. Strictly cross-view (`j' != j` when `J > 1`): view `j`'s gate weights
       `w_j(u_{-j})` depend solely on complementary evidence from the other
       `J - 1` views, preventing quadratic self-spike memorization and making
       single-view direct vs context interventions unconfounded.
    2. Spectro-temporal-channel equivariance: aligns all views on their shared
       `(channel C, time_segment S)` physical grid when available, plus global
       cross-view context for `(channel, row)` and `(statistic)` modulation.
    3. Non-destructive bounded modulation: returns raw logits mapped by the
       caller via `1 + gain * tanh(logits / temperature) in [1 - gain, 1 + gain]`,
       never annihilating views (`w >= 1 - gain > 0`) and matching `FG` and
       `AC` parameter-for-parameter.
    """
    def __init__(
        self,
        feature_dims: Mapping[str, int],
        layout_specs: Mapping[str, Sequence[tuple[int, int, int, int]]] | None,
        embedding: int,
        gate_mode: str,
        chunk_bins: int = 32,
    ):
        super().__init__()
        self.feature_dims = OrderedDict(feature_dims)
        self.view_names = tuple(self.feature_dims.keys())
        self.group_sizes_tuple = tuple(self.feature_dims.values())
        self.view_count = J = len(self.view_names)
        self.embedding = e = int(embedding)
        self.gate_mode = gate_mode
        self.chunk_bins = int(chunk_bins)
        self.ctx_dim = e_g = max(4, e // 2)

        if layout_specs is not None:
            self.layouts = OrderedDict(
                (name, tuple(tuple(int(x) for x in blk) for blk in layout_specs[name]))
                for name in self.view_names
            )
        else:
            self.layouts = OrderedDict(
                (name, ((1, 1, 1, int(d)),)) for name, d in self.feature_dims.items()
            )

        primary = [self.layouts[name][0] for name in self.view_names]
        c0, _, s0, _ = primary[0]
        self.has_shared_grid = bool(
            s0 > 1 and all(blk[0] == c0 and blk[2] == s0 for blk in primary)
        )
        self.grid_channels = c0 if self.has_shared_grid else 0
        self.grid_segments = s0 if self.has_shared_grid else 0

        # Per-view compact global summary projectors.
        self.view_projs = nn.ModuleDict()
        for name, d in self.feature_dims.items():
            in_dim = 2 * self.chunk_bins if d > self.chunk_bins else d
            self.view_projs[name] = nn.Sequential(
                nn.Linear(in_dim, e_g),
                nn.LayerNorm(e_g),
                nn.GELU(),
            )

        # Leave-self-out mask (J, J): zero diagonal when J > 1.
        loo = torch.ones(J, J, dtype=torch.float32)
        if J > 1:
            loo.fill_diagonal_(0.0)
        self.register_buffer("loo_mask", loo, persistent=False)

        self.glob_mlp = nn.Sequential(
            nn.Linear(J * e_g, 2 * e),
            nn.GELU(),
            nn.Linear(2 * e, e),
            nn.LayerNorm(e),
        )
        if self.has_shared_grid and gate_mode != "view_control":
            self.loc_mlp = nn.Sequential(
                nn.Linear(2 * J, 2 * e),
                nn.GELU(),
                nn.Linear(2 * e, e),
                nn.LayerNorm(e),
            )
            loc_in_per_view = 2 * e
        else:
            self.loc_mlp = None
            loc_in_per_view = 0

        # Build a single final Linear layer `self.out_proj` (exposed at index -1)
        # so zero-initialization and unit-test perturbation (`gate[-1].weight`)
        # work uniformly with `dense` mode.
        if gate_mode == "view_control":
            self.factor_slices = None
            self.out_proj = nn.Linear(e, J)
        else:
            # Each view j reads its own h_glob[:, j, :] (dim e) for factor logits,
            # plus (if has_shared_grid) its aligned [h_loc, h_glob] (dim 2*e) for
            # primary (c, s) local logits. Packing into one Linear keeps parameter
            # initialization and state_dict clean; block-diagonal masking ensures
            # view j's head only reads view j's leave-self-out representation!
            factor_counts: list[int] = []
            self.block_specs: list[list[tuple[int, int, int, int, bool, int, int, int]]] = []
            total_factors = 0
            for v_idx, name in enumerate(self.view_names):
                v_blocks = []
                v_count = 0
                for b_idx, (c, r, s, m) in enumerate(self.layouts[name]):
                    use_loc_grid = bool(self.loc_mlp is not None and b_idx == 0)
                    n_cr = c * r
                    n_cs = 0 if use_loc_grid else (c * s if s > 1 else 0)
                    n_m = m
                    v_blocks.append((c, r, s, m, use_loc_grid, n_cr, n_cs, n_m))
                    v_count += n_cr + n_cs + n_m
                self.block_specs.append(v_blocks)
                factor_counts.append(v_count)
                total_factors += v_count

            self.factor_counts = tuple(factor_counts)
            # Per-view factor projection: (sum_j K_j) outputs from e inputs,
            # plus optional J local time-grid outputs from 2*e inputs -> packed cleanly:
            # To avoid Jx parameter waste of a dense (J*e -> sum K_j) layer while
            # keeping a single final Linear `out_proj` for `gate[-1]`, store:
            #   - `factor_projs`: ModuleList of Linear(e, K_j) when loc_mlp is used, OR
            #   Wait: let's check parameter count! `J = 10` views: if we use
            #   `self.factor_projs = nn.ModuleList([nn.Linear(e, k) for k in factor_counts])`
            #   and `self.out_proj = nn.Linear(2 * e, J)` (or `Linear(e, sum K_j)`):
            #   Wait — what if `test_mvspan` modifies ONLY `gate[-1].weight`?
            #   If `out_proj` is `nn.Linear(e + loc_in_per_view, total_out)` shared? No!
            #   Wait: in `Linear(e, sum_j K_j)`, wait — if view j's factors read `h_glob[:, j, :]`,
            #   that IS a batched/stacked weight `W_factor` of shape `(sum_j K_j, e)`!!
            #   WAIT A SECOND!! LOOK AT THE SHAPE OF `nn.Linear(e, total_factors)`!!
            #   `nn.Linear(e, total_factors).weight` HAS SHAPE `(total_factors, e)` —
            #   EXACTLY `32 * 1,305 = 41,760` PARAMETERS (ZERO `Jx` WASTE!!)!!
            #   Because slice `k_start:k_end` of `weight` `(K_j, e)` multiplies `h_glob[:, j, :]` `(B, e)`!!
            total_loc = J if self.loc_mlp is not None else 0
            # Pad e -> 2*e only for the J local rows, or use `out_proj = nn.Linear(2 * e, total_factors + total_loc)`!
            # Check `2 * e * (1305 + 10) = 64 * 1315 = 84,160` parameters TOTAL on THU (still 100x smaller than 8.43M!!)!
            in_width = 2 * e if self.loc_mlp is not None else e
            self.out_proj = nn.Linear(in_width, total_factors + total_loc)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def __getitem__(self, idx: int) -> nn.Module:
        if idx in (-1, 0):
            return self.out_proj
        raise IndexError(idx)

    def _summarize_view(self, name: str, u_j: Tensor) -> Tensor:
        b, d = u_j.shape
        if d > self.chunk_bins:
            chunks = torch.tensor_split(u_j, self.chunk_bins, dim=-1)
            means = torch.stack([c.mean(-1) for c in chunks], dim=-1)
            rms = torch.stack([(c.square().mean(-1) + 1e-6).sqrt() - 1.0 for c in chunks], dim=-1)
            summary = torch.cat((means, rms), dim=-1)
        else:
            summary = u_j
        return self.view_projs[name](summary)

    def forward(self, u: Tensor) -> Tensor:
        b = u.shape[0]
        J, e = self.view_count, self.embedding
        pieces = u.split(self.group_sizes_tuple, dim=-1)

        # 1. Global per-view summaries -> leave-self-out global context (B, J, e)
        q_glob = torch.stack(
            [self._summarize_view(name, blk) for name, blk in zip(self.view_names, pieces)],
            dim=1,
        )  # (B, J, e_g)
        glob_masked = (q_glob.unsqueeze(1) * self.loo_mask[None, :, :, None]).flatten(2)  # (B, J, J*e_g)
        h_glob = self.glob_mlp(glob_masked)  # (B, J, e)

        if self.gate_mode == "view_control":
            return torch.einsum("bje,je->bj", h_glob, self.out_proj.weight) + self.out_proj.bias  # (B, J)

        # 2. Optional aligned (C, S) local cross-view context (B, C, S, J, e)
        if self.loc_mlp is not None:
            c0, s0 = self.grid_channels, self.grid_segments
            loc_summaries = []
            for name, blk in zip(self.view_names, pieces):
                sub_dims = tuple(c * r * s * m for c, r, s, m in self.layouts[name])
                prim = blk if len(sub_dims) == 1 else blk.split(sub_dims, dim=-1)[0]
                _, r0, _, m0 = self.layouts[name][0]
                grid = prim.reshape(b, c0, r0, s0, m0).permute(0, 1, 3, 2, 4).reshape(b, c0, s0, r0 * m0)
                mean_cs = grid.mean(-1)
                rms_cs = (grid.square().mean(-1) + 1e-6).sqrt() - 1.0
                loc_summaries.append(torch.stack((mean_cs, rms_cs), dim=-1))
            q_loc = torch.stack(loc_summaries, dim=3)  # (B, C, S, J, 2)
            loc_masked = (
                q_loc.unsqueeze(3) * self.loo_mask[None, None, None, :, :, None]
            ).flatten(4)  # (B, C, S, J, 2*J)
            h_loc = self.loc_mlp(loc_masked)  # (B, C, S, J, e)
            h_loc_mean = h_loc.mean(dim=(1, 2))  # (B, J, e)
            glob_feat = torch.cat((h_glob, h_loc_mean), dim=-1)  # (B, J, 2*e)
            loc_feat = torch.cat(
                (h_loc, h_glob[:, None, None, :, :].expand(b, c0, s0, J, e)),
                dim=-1,
            )  # (B, C, S, J, 2*e)
        else:
            glob_feat = h_glob  # (B, J, e)
            loc_feat = None

        # 3. Slice per-view parameters from `self.out_proj` so view j ONLY reads view j's
        #    leave-self-out features (strictly preserving non-self-leakage!).
        weight = self.out_proj.weight
        bias = self.out_proj.bias
        total_factors = sum(self.factor_counts)
        if loc_feat is not None:
            w_loc = weight[total_factors:]  # (J, 2*e)
            b_loc = bias[total_factors:]    # (J,)
            loc_logits_all = torch.einsum("bcsjd,jd->bcsj", loc_feat, w_loc) + b_loc

        outputs = []
        offset = 0
        for v_idx, v_count in enumerate(self.factor_counts):
            w_v = weight[offset : offset + v_count]  # (K_j, in_width)
            b_v = bias[offset : offset + v_count]    # (K_j,)
            offset += v_count
            factors_v = F.linear(glob_feat[:, v_idx, :], w_v, b_v)  # (B, K_j)

            f_off = 0
            view_blocks = []
            for c, r, s, m, use_loc_grid, n_cr, n_cs, n_m in self.block_specs[v_idx]:
                g_cr = factors_v[:, f_off : f_off + n_cr].reshape(b, c, r, 1, 1)
                f_off += n_cr
                if use_loc_grid:
                    g_cs = loc_logits_all[:, :, :, v_idx].reshape(b, c, 1, s, 1)
                elif n_cs > 0:
                    g_cs = factors_v[:, f_off : f_off + n_cs].reshape(b, c, 1, s, 1)
                    f_off += n_cs
                else:
                    g_cs = 0.0
                g_m = factors_v[:, f_off : f_off + n_m].reshape(b, 1, 1, 1, m)
                f_off += n_m
                g_blk = (g_cr + g_cs + g_m).expand(b, c, r, s, m).reshape(b, c * r * s * m)
                view_blocks.append(g_blk)
            outputs.append(torch.cat(view_blocks, dim=-1) if len(view_blocks) > 1 else view_blocks[0])

        return torch.cat(outputs, dim=-1)



class _ScaledLinear(nn.Linear):
    """Linear layer with fixed input-dimension step-size balancing (zero extra parameters).

    Initializes effective weights identically to standard `nn.Linear(in_features, out_features)`,
    while scaling Adam updates by `input_scale` (e.g. `sqrt(d_min / d_j)`) so high-dimensional
    views (`stft_short/long`) cannot dominate low-dimensional physical views by 26x.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True, input_scale: float = 1.0) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.input_scale = float(input_scale)
        if self.input_scale <= 0.0:
            raise ValueError("input_scale must be positive.")
        if self.input_scale != 1.0:
            with torch.no_grad():
                self.weight.div_(self.input_scale)

    def forward(self, input: Tensor) -> Tensor:
        if self.input_scale == 1.0:
            return F.linear(input, self.weight, self.bias)
        return F.linear(input, self.weight * self.input_scale, self.bias)


class _SpectralConvHead(nn.Module):
    """Frequency-axis local conv first layer for pooled STFT descriptors.

    Keeps every R frequency row (no band pooling): reshapes the calibrated
    c->r->p->m flattened block to (B, C*P*M, R), applies two parallel k=3
    convs (dilation 1 and 2, same padding, `mid` channels each), concatenates
    and projects through a _ScaledLinear carrying the replaced dense layer's
    input_scale so cross-view step-size balancing semantics are preserved.
    First-layer parameters fall ~an order of magnitude below the dense Linear.
    """
    def __init__(self, c: int, r: int, p: int, m: int, two_e: int,
                 input_scale: float, mid: int = 2) -> None:
        super().__init__()
        self.c, self.r, self.p, self.m = int(c), int(r), int(p), int(m)
        in_channels = self.c * self.p * self.m
        self.conv_d1 = nn.Conv1d(in_channels, mid, kernel_size=3, padding=1)
        self.conv_d2 = nn.Conv1d(in_channels, mid, kernel_size=3, dilation=2, padding=2)
        self.proj = _ScaledLinear(2 * mid * self.r, two_e, input_scale=input_scale)

    def forward(self, x: Tensor) -> Tensor:
        b = x.shape[0]
        grid = x.view(b, self.c, self.r, self.p, self.m).permute(0, 1, 3, 4, 2)
        lanes = grid.reshape(b, self.c * self.p * self.m, self.r)
        z = torch.cat((self.conv_d1(lanes), self.conv_d2(lanes)), dim=1)
        return self.proj(z.reshape(b, -1))


class AlignedSpatiotemporalGate(nn.Module):
    """Spectral-contrast-preserving, leave-self-out spatiotemporal cross-view residual gate (v6.1).

    Modulates `(channel c, time_segment s) + (statistic m)` from complementary `j' != j`
    views while broadcasting uniformly across frequency/scale rows `r = 1..R_j` and
    zero-centering per-view gate logits:
    1. Preserves every zero-sum intra-channel spectral peak-to-floor contrast `q^T u_{c,:,s,m}`
       (`1^T q = 0`) without baseline-offset sign inversion (`q^T (w u) = w (q^T u)`),
       whereas equal-parameter additive conditioning cancels out on spectral contrasts
       (`q^T (u + (w - 1)1) = q^T u`) and cannot suppress noisy-channel variance.
    2. Prevents global logit-temperature ceiling saturation via per-view zero-mean raw logits.
    3. Strictly leave-self-out (`j' != j` when `J > 1`) for unconfounded direct vs context interventions.
    """
    def __init__(
        self,
        feature_dims: Mapping[str, int],
        layout_specs: Mapping[str, Sequence[tuple[int, int, int, int]]] | None,
        embedding: int,
        gate_mode: str,
        chunk_bins: int = 32,
    ):
        super().__init__()
        self.feature_dims = OrderedDict(feature_dims)
        self.view_names = tuple(self.feature_dims.keys())
        self.group_sizes_tuple = tuple(self.feature_dims.values())
        self.view_count = J = len(self.view_names)
        self.embedding = e = int(embedding)
        self.gate_mode = gate_mode
        self.chunk_bins = int(chunk_bins)
        self.ctx_dim = e_g = max(4, e // 2)

        if layout_specs is not None:
            self.layouts = OrderedDict(
                (name, tuple(tuple(int(x) for x in blk) for blk in layout_specs[name]))
                for name in self.view_names
            )
        else:
            self.layouts = OrderedDict(
                (name, ((1, 1, 1, int(d)),)) for name, d in self.feature_dims.items()
            )

        primary = [self.layouts[name][0] for name in self.view_names]
        c0, _, s0, _ = primary[0]
        self.has_shared_grid = bool(
            s0 > 1 and all(blk[0] == c0 and blk[2] == s0 for blk in primary)
        )
        self.grid_channels = c0 if self.has_shared_grid else 0
        self.grid_segments = s0 if self.has_shared_grid else 0

        self.view_projs = nn.ModuleDict()
        for name, d in self.feature_dims.items():
            blks = self.layouts[name]
            c, _, s, m = blks[0]
            if self.has_shared_grid:
                extra_m = sum(b[3] for b in blks[1:])
                in_dim = c + s + 2 * m + 2 * extra_m
            else:
                in_dim = 2 * self.chunk_bins if d > self.chunk_bins else d
            self.view_projs[name] = nn.Sequential(
                nn.Linear(in_dim, e_g),
                nn.LayerNorm(e_g),
                nn.GELU(),
            )

        loo = torch.ones(J, J, dtype=torch.float32)
        if J > 1:
            loo.fill_diagonal_(0.0)
        self.register_buffer("loo_mask", loo, persistent=False)

        self.glob_mlp = nn.Sequential(
            nn.Linear(J * e_g, 2 * e),
            nn.GELU(),
            nn.Linear(2 * e, e),
            nn.LayerNorm(e),
        )
        if self.has_shared_grid and gate_mode != "view_control":
            self.loc_mlp = nn.Sequential(
                nn.Linear(2 * J, 2 * e),
                nn.GELU(),
                nn.Linear(2 * e, e),
                nn.LayerNorm(e),
            )
            in_width = 3 * e
        else:
            self.loc_mlp = None
            in_width = e

        if gate_mode == "view_control":
            self.block_specs = []
            self.factor_counts = ()
            self.out_proj = nn.Linear(e, J)
        else:
            self.block_specs = []
            factor_counts: list[int] = []
            for name in self.view_names:
                v_blocks = []
                v_cnt = 0
                for b_idx, (c, r, s, m) in enumerate(self.layouts[name]):
                    use_loc = bool(self.loc_mlp is not None and b_idx == 0)
                    n_cs = 0 if use_loc else (c * s if c * s > 1 else 0)
                    n_m = m
                    v_blocks.append((c, r, s, m, use_loc, n_cs, n_m))
                    v_cnt += n_cs + n_m
                self.block_specs.append(v_blocks)
                factor_counts.append(v_cnt)
            self.factor_counts = tuple(factor_counts)
            total_loc = J if self.loc_mlp is not None else 0
            self.out_proj = nn.Linear(in_width, sum(self.factor_counts) + total_loc)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def __getitem__(self, idx: int) -> nn.Module:
        if idx in (-1, 0):
            return self.out_proj
        raise IndexError(idx)

    def _summarize_view(self, name: str, blk: Tensor) -> Tensor:
        b, d = blk.shape
        if not self.has_shared_grid:
            if d > self.chunk_bins:
                chunks = torch.tensor_split(blk, self.chunk_bins, dim=-1)
                means = torch.stack([c.mean(-1) for c in chunks], dim=-1)
                rms = torch.stack([(c.square().mean(-1) + 1e-6).sqrt() - 1.0 for c in chunks], dim=-1)
                summary = torch.cat((means, rms), dim=-1)
            else:
                summary = blk
            return self.view_projs[name](summary)

        layouts = self.layouts[name]
        sub_dims = tuple(c * r * s * m for c, r, s, m in layouts)
        subs = blk.split(sub_dims, dim=-1) if len(sub_dims) > 1 else (blk,)
        c, r, s, m = layouts[0]
        g0 = subs[0].reshape(b, c, r, s, m)
        ch_rms = (g0.square().mean(dim=(2, 3, 4)) + 1e-6).sqrt() - 1.0
        seg_rms = (g0.square().mean(dim=(1, 2, 4)) + 1e-6).sqrt() - 1.0
        st_mean = g0.mean(dim=(1, 2, 3))
        st_rms = (g0.square().mean(dim=(1, 2, 3)) + 1e-6).sqrt() - 1.0
        parts = [ch_rms, seg_rms, st_mean, st_rms]
        for sub_t, (ec, er, es, em) in zip(subs[1:], layouts[1:]):
            ge = sub_t.reshape(b, ec * er * es, em)
            parts.append(ge.mean(dim=1))
            parts.append((ge.square().mean(dim=1) + 1e-6).sqrt() - 1.0)
        return self.view_projs[name](torch.cat(parts, dim=-1))

    def forward(self, u: Tensor) -> Tensor:
        b = u.shape[0]
        J, e = self.view_count, self.embedding
        pieces = u.split(self.group_sizes_tuple, dim=-1)
        q_glob = torch.stack(
            [self._summarize_view(name, blk) for name, blk in zip(self.view_names, pieces)],
            dim=1,
        )
        glob_masked = (q_glob.unsqueeze(1) * self.loo_mask[None, :, :, None]).flatten(2)
        h_glob = self.glob_mlp(glob_masked)

        if self.gate_mode == "view_control":
            raw = torch.einsum("bje,je->bj", h_glob, self.out_proj.weight) + self.out_proj.bias
            return raw - raw.mean(dim=-1, keepdim=True) if J > 1 else raw

        if self.loc_mlp is not None:
            c0, s0 = self.grid_channels, self.grid_segments
            loc_summaries = []
            for name, blk in zip(self.view_names, pieces):
                sub_dims = tuple(c * r * s * m for c, r, s, m in self.layouts[name])
                prim = blk if len(sub_dims) == 1 else blk.split(sub_dims, dim=-1)[0]
                _, r0, _, m0 = self.layouts[name][0]
                grid = prim.reshape(b, c0, r0, s0, m0).permute(0, 1, 3, 2, 4).reshape(b, c0, s0, r0 * m0)
                rms_cs = (grid.square().mean(-1) + 1e-6).sqrt() - 1.0
                max_cs = grid.abs().amax(-1) / 3.0 - 0.5
                loc_summaries.append(torch.stack((rms_cs, max_cs), dim=-1))
            q_loc = torch.stack(loc_summaries, dim=3)
            loc_masked = (
                q_loc.unsqueeze(3) * self.loo_mask[None, None, None, :, :, None]
            ).flatten(4)
            h_loc = self.loc_mlp(loc_masked)
            h_chan = h_loc.mean(dim=2, keepdim=True).expand(b, c0, s0, J, e)
            glob_feat = torch.cat((h_glob, h_loc.mean(dim=(1, 2)), h_loc.amax(dim=(1, 2))), dim=-1)
            loc_feat = torch.cat(
                (h_loc, h_chan, h_glob[:, None, None, :, :].expand(b, c0, s0, J, e)),
                dim=-1,
            )
        else:
            glob_feat = h_glob
            loc_feat = None

        weight = self.out_proj.weight
        bias = self.out_proj.bias
        total_factors = sum(self.factor_counts)
        if loc_feat is not None:
            w_loc = weight[total_factors:]
            b_loc = bias[total_factors:]
            loc_logits_all = torch.einsum("bcsjd,jd->bcsj", loc_feat, w_loc) + b_loc

        outputs = []
        offset = 0
        for v_idx, v_cnt in enumerate(self.factor_counts):
            factors_v = F.linear(
                glob_feat[:, v_idx, :],
                weight[offset : offset + v_cnt],
                bias[offset : offset + v_cnt],
            )
            offset += v_cnt
            f_off = 0
            v_blocks = []
            for c, r, s, m, use_loc, n_cs, n_m in self.block_specs[v_idx]:
                if use_loc:
                    g_cs = loc_logits_all[:, :, :, v_idx].reshape(b, c, 1, s, 1)
                elif n_cs > 0:
                    g_cs = factors_v[:, f_off : f_off + n_cs].reshape(b, c, 1, s, 1)
                    f_off += n_cs
                else:
                    g_cs = 0.0
                g_m = factors_v[:, f_off : f_off + n_m].reshape(b, 1, 1, 1, m)
                f_off += n_m
                v_blocks.append((g_cs + g_m).expand(b, c, r, s, m).reshape(b, c * r * s * m))
            raw_v = torch.cat(v_blocks, dim=-1) if len(v_blocks) > 1 else v_blocks[0]
            if raw_v.shape[-1] > 1:
                raw_v = raw_v - raw_v.mean(dim=-1, keepdim=True)
            outputs.append(raw_v)

        return torch.cat(outputs, dim=-1)


class FeatureGatedClassifier(nn.Module):
    """D feature weights after descriptor normalization and before view encoders.

    feature:          v = u * w(u); main multiplicative conditioning model.
    none:             v = u; deletion control (fewer parameters).
    additive_control: v = u + (w(u) - 1); exact same network/parameter count
                      as feature, but bounded additive rather than multiplicative.
    view_control:     repeat J predicted weights over each view's coordinates.

    Supports:
    - `gate_arch='dense'` (v5 default): unstructured `D -> 2e -> e -> D` MLP with
      `w = 2 * sigmoid(G(u))`.
    - `gate_arch='aligned'` (v6): coordinate-aligned leave-self-out cross-view gate
      with smooth non-destructive bounded gain `w = 1 + gate_gain * tanh(G(u)/temp)`.
    - `descriptor_norm='view'` (v5 default) or `'stat'` (v6 per-statistic affine-free
      LayerNorm when `layout_specs` are supplied).
    - `enable_g2_star=True` (v7.3): the per-view coarse normalizers of the
      anchored_ms readout become `BoundedCoarseAffine` calibrations; the fine
      path, AC gate and view set are untouched, and the disabled arm is
      bit-identical to the v7.2 baseline.
    """
    def __init__(
        self,
        feature_dims: Mapping[str, int],
        classes: int,
        width_base: int = 16,
        width_scale: int = 2,
        gate_mode: str = "feature",
        fusion: str = "joint",
        *,
        gate_arch: str = "dense",
        gate_gain: float = 0.85,
        gate_temperature: float = 2.0,
        descriptor_norm: str = "view",
        encoder_input_scale: str = "none",
        head_input_norm: bool = False,
        layout_specs: Mapping[str, Sequence[tuple[int, int, int, int]]] | None = None,
        coarse_dims: Mapping[str, int] | None = None,
        fine_droppath: float = 0.0,
        tau_pool: str = "none",
        band_mask_prob: float = 0.0,
        view_droppath: Mapping[str, float] | None = None,
        tf_band_pool: int = 0,
        loss_gated_droppath: bool = False,
        view_drop_pmax: float = 0.0,
        view_drop_tau: float = 0.04,
        base_anchor: bool = False,
        freq_pool_kernel: int = 0,
        mospe_views: Sequence[str] = (),
        spec_conv: bool = False,
        enable_g2_star: bool = False,
    ):
        super().__init__()
        if type(classes) is not int or classes < 2 or not feature_dims:
            raise ValueError("Require at least two classes and nonempty feature groups.")
        if any(type(d) is not int or d < 1 for d in feature_dims.values()):
            raise ValueError("Feature dimensions must be positive integers.")
        if gate_mode not in {"feature", "none", "additive_control", "view_control"}:
            raise ValueError("Unknown gate_mode; use feature, none, additive_control or view_control.")
        if fusion not in {"joint", "additive"} or (fusion == "additive" and gate_mode != "none"):
            raise ValueError("The additive fusion diagnostic requires gate_mode=none.")
        if gate_arch not in {"dense", "aligned", "aligned_st"}:
            raise ValueError("Unknown gate_arch; use dense, aligned, or aligned_st.")
        if descriptor_norm not in {"view", "stat"}:
            raise ValueError("Unknown descriptor_norm; use view or stat.")
        if encoder_input_scale not in {"none", "sqrt_dim"}:
            raise ValueError("Unknown encoder_input_scale; use none or sqrt_dim.")
        if not (0.0 < float(gate_gain) <= 1.0) or float(gate_temperature) <= 0.0:
            raise ValueError("gate_gain must lie in (0, 1] and gate_temperature must be positive.")

        self.feature_dims = OrderedDict(feature_dims)
        self.classes, self.gate_mode, self.fusion = classes, gate_mode, fusion
        self.gate_arch = gate_arch
        self.gate_gain = float(gate_gain)
        self.gate_temperature = float(gate_temperature)
        self.descriptor_norm = descriptor_norm
        self.encoder_input_scale = encoder_input_scale
        self.head_input_norm = bool(head_input_norm)
        self.width_base, self.width_scale = width_base, width_scale
        self.widths = scaled_widths(width_base, width_scale)
        self.embedding = e = self.widths["embedding"]
        self.dimension = D = sum(self.feature_dims.values())
        self.view_count = J = len(self.feature_dims)

        if descriptor_norm == "stat" and layout_specs is not None:
            for name, d in self.feature_dims.items():
                if sum(c * r * s * m for c, r, s, m in layout_specs[name]) != d:
                    raise ValueError(f"{name}: layout_specs product does not match feature_dim {d}.")
            self.normalizers = nn.ModuleDict({
                name: StatBlockNormalizer(layout_specs[name], eps=1e-5)
                for name in self.feature_dims
            })
        else:
            self.normalizers = nn.ModuleDict({
                name: nn.LayerNorm(d, eps=1e-5, elementwise_affine=False)
                for name, d in self.feature_dims.items()
            })

        # Construct shared prediction modules before the optional gate. With the
        # same RNG seed, joint modes start from identical encoder/head weights.
        d_min = min(self.feature_dims.values())
        self.coarse_dims = dict(coarse_dims) if coarse_dims else {}
        self.enable_g2_star = bool(enable_g2_star)
        if self.enable_g2_star and not self.coarse_dims:
            raise ValueError("enable_g2_star calibrates the anchored_ms coarse branch and needs coarse_dims.")
        self.view_droppath = {k: float(v) for k, v in (view_droppath or {}).items()}
        self.tf_band_pool = int(tf_band_pool)
        self.loss_gated = bool(loss_gated_droppath)
        self.view_drop_pmax = float(view_drop_pmax)
        self.view_drop_tau = float(view_drop_tau)
        self.base_anchor = bool(base_anchor)
        self.freq_pool_kernel = int(freq_pool_kernel)
        # Loss-EMA buffer for self-paced DropPath (softmax entropy as CE surrogate)
        self.register_buffer("loss_ema", torch.tensor(1.0))
        for vn, dp in self.view_droppath.items():
            if not (0.0 <= dp < 1.0):
                raise ValueError(f"invalid view_droppath entry: {vn}->{dp}")
            # Entries for inactive views (e.g. TF views in the base arm) are silently
            # ignored: those views produce no features and cannot be dropped.
        self.fine_droppath = float(fine_droppath)
        self.tau_pool = tau_pool
        self.spec_conv = bool(spec_conv)
        self.band_mask_prob = float(band_mask_prob)
        self.layout_specs = {k: list(v) for k, v in (layout_specs or {}).items()}
        if self.tau_pool not in ("none", "mean_std"):
            raise ValueError("tau_pool must be none or mean_std")
        if not (0.0 <= self.fine_droppath < 1.0) or not (0.0 <= self.band_mask_prob < 1.0):
            raise ValueError("fine_droppath/band_mask_prob must lie in [0,1)")
        if self.coarse_dims and tuple(self.coarse_dims) != tuple(self.feature_dims):
            raise ValueError("coarse_dims keys must match the fine feature views")

        def pooled_dim(spec):
            c, r, s, m = spec
            return c * r * (2 if self.tau_pool == "mean_std" else s) * m

        if self.tau_pool == "mean_std":
            if not self.layout_specs or tuple(self.layout_specs) != tuple(self.feature_dims):
                raise ValueError("tau_pool=mean_std requires layout_specs for every view")
            enc_input = {n: sum(pooled_dim(b) for b in self.layout_specs[n]) for n in self.feature_dims}
        else:
            enc_input = dict(self.feature_dims)
        self._band_geometry = {}
        if self.tf_band_pool > 0:
            for n in self.feature_dims:
                specs = self.layout_specs.get(n, [])
                if not specs or all(r <= 1 for c, r, s, m in specs):
                    self._band_geometry[n] = None
                    continue
                max_r = max(rr for _, rr, _, _ in specs)
                bands = min(self.tf_band_pool, max_r)
                # log-spaced band edges across the row index (0..r-1 mapped to log-freq)
                edges = [int(round(((i / bands) ** 1.0) * max_r)) for i in range(bands + 1)]
                slices = [(edges[i], max(edges[i] + 1, edges[i + 1])) for i in range(bands) if edges[i] < max_r]
                self._band_geometry[n] = slices
                # recompute enc_input for this view with banded r
                total = 0
                for (c, rr, s, m) in specs:
                    ss = 2 if self.tau_pool == "mean_std" else s
                    total += c * len(slices) * ss * m if rr > 1 else c * rr * ss * m
                enc_input[n] = total

        def enc(name, dim, spectral):
            first = (nn.Linear(dim, 2 * e)
                     if encoder_input_scale == "none"
                     else _ScaledLinear(dim, 2 * e, input_scale=math.sqrt(d_min / dim)))
            if (spectral and self.spec_conv and name in ("stft_short", "stft_long")
                    and self.tau_pool == "mean_std" and name in self.layout_specs):
                c, r, s, m = self.layout_specs[name][0]
                if c * r * 2 * m != dim:
                    raise ValueError(f"{name}: pooled layout does not match encoder input dim.")
                first = _SpectralConvHead(
                    c, r, 2, m, 2 * e,
                    input_scale=1.0 if encoder_input_scale == "none" else math.sqrt(d_min / dim))
            return nn.Sequential(first, nn.GELU(), nn.Linear(2 * e, e), nn.GELU())

        self.encoders = nn.ModuleDict({name: enc(name, d, True) for name, d in enc_input.items()})
        # G2 swaps in the bounded affine only under its explicit switch; the
        # disabled arm keeps the exact affine-free LayerNorm modules (and their
        # empty state-dict footprint) of the v7.2 baseline. Neither constructor
        # consumes RNG, so the shared init stream is identical in both arms.
        self.coarse_normalizers = nn.ModuleDict(
            {name: (BoundedCoarseAffine(dim) if self.enable_g2_star
                    else nn.LayerNorm(dim, elementwise_affine=False))
             for name, dim in self.coarse_dims.items()})
        self.coarse_encoders = nn.ModuleDict({name: enc(name, dim, False) for name, dim in self.coarse_dims.items()})
        head_in = J * e * (2 if self.coarse_dims else 1)
        if fusion == "joint":
            if self.base_anchor:
                base_views = [n for n in self.feature_dims if n in ("identity", "hilbert", "wavefilter")]
                base_e = len(base_views) * e
                self.head_base = nn.Sequential(nn.Linear(base_e, 2 * e), nn.GELU(),
                                               nn.Linear(2 * e, classes))
                self.head_joint = nn.Sequential(nn.Linear(head_in, 4 * e), nn.GELU(),
                                                nn.Linear(4 * e, 2 * e), nn.GELU(),
                                                nn.Linear(2 * e, classes))
                nn.init.zeros_(self.head_joint[-1].weight)
                nn.init.zeros_(self.head_joint[-1].bias)
                self.head = self.head_joint  # alias for parameter counting
            else:
                self.head = nn.Sequential(nn.Linear(head_in, 4 * e), nn.GELU(),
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
            if gate_arch == "dense":
                outputs = J if gate_mode == "view_control" else D
                self.gate = nn.Sequential(
                    nn.Linear(D, 2 * e), nn.GELU(),
                    nn.Linear(2 * e, e), nn.GELU(), nn.Linear(e, outputs),
                )
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.zeros_(self.gate[-1].bias)
            elif gate_arch == "aligned":
                self.gate = AlignedCrossViewGate(
                    self.feature_dims, layout_specs, e, gate_mode,
                )
            else:
                self.gate = AlignedSpatiotemporalGate(
                    self.feature_dims, layout_specs, e, gate_mode,
                )

        self.register_buffer("group_sizes", torch.tensor(tuple(self.feature_dims.values()), dtype=torch.long),
                             persistent=False)
        # MoSPE hidden expert routing: one two-feature soft router per sparse
        # view; the normalized routing entropy EMA persists into checkpoints.
        self.mospe_views = tuple(mospe_views)
        if set(self.mospe_views) - set(self.feature_dims):
            raise ValueError("mospe_views must be a subset of the declared feature views.")
        if self.mospe_views:
            self.mospe_route = nn.ModuleDict({name: ExpertRouter() for name in self.mospe_views})
            self.register_buffer("route_entropy", torch.zeros(len(self.mospe_views)))
        self.extension_views = nn.ModuleDict()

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
        raw = self.gate(u)
        if self.gate_arch == "dense":
            weights = 2 * torch.sigmoid(raw)
        else:
            weights = 1.0 + self.gate_gain * torch.tanh(raw / self.gate_temperature)
        if self.gate_mode == "view_control":
            weights = torch.repeat_interleave(weights, self.group_sizes, dim=-1)
        return weights

    def forward_from_normalized(self, u: Tensor, *,
                                feature_mask: Tensor | None = None,
                                conditioning_mask: Tensor | None = None,
                                frozen_weights: Tensor | None = None,
                                coarse_features: Mapping[str, Tensor] | None = None,
                                mospe_variants: Mapping[str, Sequence[Tensor]] | None = None,
                                mospe_summaries: Mapping[str, Tensor] | None = None,
                                extension_features: Mapping[str, Tensor] | None = None) -> dict:
        """Intervene on normalized descriptors of a fixed predictor.

        MoSPE variants are routed on the calibrated primary path only: expert
        blocks reuse the SAME per-view additive calibration weights as their
        primary (single-factor cleanliness) and the SHARED view encoder; the
        pre-normalization energy/kurtosis summaries drive a soft router.
        Historical MoSPE interventions apply to its primary path. F1* replay
        explicitly supplies the same raw extension descriptors as full forward.
        """
        extension_features = {} if extension_features is None else extension_features
        if extension_features.keys() != self.extension_views.keys():
            raise ValueError("F1* replay requires the raw extension descriptors for every active extension view.")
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
        embeddings = OrderedDict()
        offsets, off = OrderedDict(), 0
        for name, dimension in self.feature_dims.items():
            offsets[name] = off
            off += dimension
        route_index = {name: i for i, name in enumerate(self.mospe_views)}
        extension_normalized, extension_pre_mask, extension_residuals, extension_band_masks = {}, {}, {}, {}
        for name, block in zip(self.feature_dims, pieces):
            if name in self.extension_views:
                fine, band_mask = self._fine_transform(block, name, return_band_mask=True)
                extension = self.extension_views[name]
                sl = slice(offsets[name], offsets[name] + self.feature_dims[name])
                raw = extension_features[name]
                if raw.shape != (u.shape[0], extension.k_ext, self.feature_dims[name]) or raw.device != u.device:
                    raise ValueError(f"{name}: extension descriptors must match the batch and native view layout.")
                normalized = extension.normalize(raw)
                w_j = weights[:, None, sl]
                calibrated = (normalized + (w_j - 1)
                              if self.gate_mode == "additive_control" else normalized * w_j)
                direct_mask = None if feature_mask is None else feature_mask[..., sl].reshape(-1, block.shape[-1])
                residual = extension(calibrated, feature_mask=direct_mask, band_mask=band_mask)
                e = self.encoders[name](fine) + residual
                extension_normalized[name] = normalized
                extension_pre_mask[name] = calibrated
                extension_residuals[name] = residual
                extension_band_masks[name] = band_mask
            else:
                e = self.encoders[name](self._fine_transform(block, name))
            if (name in route_index and mospe_variants is not None and name in mospe_variants
                    and mospe_summaries is not None and name in mospe_summaries):
                dimension = self.feature_dims[name]
                w_j = weights[:, offsets[name]:offsets[name] + dimension]
                heads = [e]
                for z_k in mospe_variants[name]:
                    normalized_k = self.normalizers[name](torch.asinh(z_k))
                    modulated_k = (normalized_k + (w_j - 1)
                                   if self.gate_mode == "additive_control" else normalized_k * w_j)
                    heads.append(self.encoders[name](self._fine_transform(modulated_k, name)))
                pi = self.mospe_route[name](mospe_summaries[name].to(e.device, e.dtype))
                e = sum(pi[:, k, None] * h for k, h in enumerate(heads))
                if self.training:
                    with torch.no_grad():
                        entropy = -(pi * torch.log(pi + 1e-8)).sum(-1).mean() / math.log(pi.shape[1])
                        self.route_entropy[route_index[name]].mul_(0.95).add_(entropy * 0.05)
            dp = self.view_droppath.get(name, 0.0)
            if self.training and dp > 0.0:
                if self.loss_gated and self.view_drop_pmax > 0.0:
                    # Self-paced: p_eff = pmax * exp(-L_ema / tau); L_ema is the
                    # running mean of softmax entropy (CE surrogate, no labels needed).
                    # Saturated (L_ema≈0) → p_eff≈pmax; learning (L_ema>>tau) → p_eff≈0.
                    p_eff = self.view_drop_pmax * torch.exp(-self.loss_ema / self.view_drop_tau)
                    dp = min(float(p_eff), 0.95)
                keep = 1.0 - dp
                m = (torch.rand(e.shape[0], 1, device=e.device) < keep)
                e = e * m / keep
            embeddings[name] = e
        if coarse_features is not None:
            if not self.coarse_dims:
                raise ValueError("coarse features supplied but classifier built without coarse_dims")
            cemb = [self.coarse_encoders[name](self.coarse_normalizers[name](torch.asinh(coarse_features[name])))
                    for name in self.feature_dims]
        else:
            cemb = None
        if self.fusion == "joint":
            fine_emb = torch.cat(tuple(embeddings.values()), dim=-1)
            if self.training and self.fine_droppath > 0.0:
                keep = 1.0 - self.fine_droppath
                gate_dp = (torch.rand(fine_emb.shape[0], 1, device=fine_emb.device) < keep)
                fine_emb = fine_emb * gate_dp / keep
            joint_emb = torch.cat((fine_emb, torch.cat(cemb, dim=-1)), dim=-1) if cemb else fine_emb
            if self.head_input_norm:
                joint_emb = F.layer_norm(joint_emb, (joint_emb.shape[-1],), eps=1e-5)
            if self.base_anchor:
                base_names = [n for n in self.feature_dims if n in ("identity", "hilbert", "wavefilter")]
                base_cat = torch.cat([embeddings[n] for n in base_names if n in embeddings], dim=-1)
                logits = (self.head_base(F.layer_norm(base_cat, (base_cat.shape[-1],), eps=1e-5))
                          + self.head_joint(joint_emb))
            else:
                logits = self.head(joint_emb)
        else:
            logits = torch.stack([
                self.heads[name](F.layer_norm(h, (h.shape[-1],), eps=1e-5) if self.head_input_norm else h)
                for name, h in embeddings.items()
            ]).sum(0)
        if self.training and self.loss_gated:
            # Update EMA of softmax entropy as CE-loss surrogate
            with torch.no_grad():
                probs = F.softmax(logits.detach(), dim=-1)
                entropy = -(probs * torch.log(probs + 1e-8)).sum(-1).mean()
                self.loss_ema.mul_(0.95).add_(entropy * 0.05)
        result = {"logits": logits, "weights": weights,
                  "modulated_features": modulated, "embeddings": embeddings}
        if self.extension_views:
            result.update(extension_normalized=extension_normalized, extension_pre_mask=extension_pre_mask,
                          extension_residuals=extension_residuals, extension_band_masks=extension_band_masks)
        return result

    def forward(self, features: Mapping[str, Tensor], coarse_features: Mapping[str, Tensor] | None = None, *,
                mospe_variants: Mapping[str, Sequence[Tensor]] | None = None,
                mospe_summaries: Mapping[str, Tensor] | None = None,
                extension_features: Mapping[str, Tensor] | None = None) -> Tensor:
        return self.forward_from_normalized(self.prepare_features(features), coarse_features=coarse_features,
                                            mospe_variants=mospe_variants, mospe_summaries=mospe_summaries,
                                            extension_features=extension_features)["logits"]

    def forward_details(self, features: Mapping[str, Tensor], coarse_features: Mapping[str, Tensor] | None = None, *,
                        mospe_variants: Mapping[str, Sequence[Tensor]] | None = None,
                        mospe_summaries: Mapping[str, Tensor] | None = None,
                        extension_features: Mapping[str, Tensor] | None = None) -> dict:
        u = self.prepare_features(features)
        return {**self.forward_from_normalized(u, coarse_features=coarse_features,
                                               mospe_variants=mospe_variants, mospe_summaries=mospe_summaries,
                                               extension_features=extension_features), "normalized_features": u}

    def _fine_transform(self, block: Tensor, name: str, *, return_band_mask: bool = False):
        """Encoder-input transform on a calibrated fine block. The gate/calibration
        upstream consumed full-resolution u; only the encoder input is pooled/masked."""
        specs = self.layout_specs.get(name) if self.tau_pool == "mean_std" else None
        out_chunks, off = [], 0
        for spec in (specs or [None]):
            if spec is None:
                out_chunks.append(block if not out_chunks else block)
                break
            c, r, s, m = spec
            size = c * r * s * m
            x = block[:, off:off + size].reshape(block.shape[0], c, r, s, m)
            pooled = torch.cat((x.mean(dim=3), x.std(dim=3, unbiased=False)), dim=3)  # population std: 0 for singleton s
            out_chunks.append(pooled.reshape(block.shape[0], c * r * 2 * m))
            off += size
        out = torch.cat(out_chunks, dim=-1) if self.tau_pool == "mean_std" else block
        # Frequency shift tolerance: local avg pool along r axis (kernel k, stride 1)
        if self.freq_pool_kernel > 1:
            specs = self.layout_specs.get(name) if self.layout_specs else None
            if specs:
                chunks, off = [], 0
                ss = 2 if self.tau_pool == "mean_std" else None
                for (c, r, s, m) in specs:
                    size = c * r * (ss or s) * m
                    k = min(self.freq_pool_kernel, r) if r > 1 else 0
                    if k >= 2:  # only pool when kernel fits
                        x = block[:, off:off + size].reshape(block.shape[0], c, r, (ss or s), m)
                        x = F.avg_pool3d(x.permute(0, 1, 3, 4, 2), kernel_size=(1, 1, k),
                                         stride=1, padding=(0, 0, k // 2)).permute(0, 1, 4, 2, 3)
                        chunks.append(x.reshape(block.shape[0], -1))
                    else:
                        chunks.append(block[:, off:off + size])
                    off += size
                block = torch.cat(chunks, dim=-1)
        bands = self._band_geometry.get(name) if self.tf_band_pool > 0 else None
        if bands is not None:
            specs = self.layout_specs.get(name, [])
            chunks, off = [], 0
            for (c, r, s, m) in specs:
                ss = 2 if self.tau_pool == "mean_std" else s
                size = c * r * ss * m
                if r > 1:
                    x = out[:, off:off + size].reshape(out.shape[0], c, r, ss, m)
                    pooled = torch.stack([x[:, :, lo:hi].mean(dim=2) for lo, hi in bands], dim=2)
                    chunks.append(pooled.reshape(out.shape[0], -1))
                else:
                    chunks.append(out[:, off:off + size])
                off += size
            out = torch.cat(chunks, dim=-1)
        mask = None
        if self.training and self.band_mask_prob > 0.0 and torch.rand((), device=out.device) < self.band_mask_prob:
            mask = torch.ones(out.shape[1], device=out.device)
            off = 0
            for spec in (self.layout_specs.get(name) or []):
                c, r, s, m = spec
                step = c * (2 if self.tau_pool == "mean_std" else s) * m
                if r > 1:  # TF blocks: zero one random contiguous band of rows
                    width = max(1, r // 4)
                    lo = int(torch.randint(0, max(1, r - width + 1), ()))
                    for row in range(lo, min(r, lo + width)):
                        mask[off + row * step: off + (row + 1) * step] = 0.0
                off += r * step
            out = out * mask
        return (out, mask) if return_band_mask else out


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
        raw_active = getattr(args, "active_views", None)
        self.active_views = tuple(
            VIEW_NAMES if raw_active is None else (v for v in VIEW_NAMES if v in tuple(raw_active))
        )
        if raw_active is not None and (
            len(set(raw_active)) != len(tuple(raw_active))
            or set(raw_active) != set(self.active_views)
            or not self.active_views
        ):
            raise ValueError(f"active_views must be a nonempty unique subset of {VIEW_NAMES}.")

        specs = {item["name"]: dict(item) for item in args.branches}
        if len(args.branches) != 7 or set(specs) != set(VIEW_NAMES[3:]):
            raise ValueError("Declare exactly the existing seven named analysis views.")

        # Always construct the 32 shared analysis parameters in identical order
        # when full 10-view mode is active; for subset controls (`MVSPAN-base` /
        # `MVSPAN-single`), construct only active operator modules so unused
        # branches receive neither parameters nor zero gradients.
        self.sensor_phi = bool(getattr(args, "sensor_phi", False))
        self.sensor_phi_lambda = float(getattr(args, "sensor_phi_lambda", 1e-4))
        sensor_jitter = float(getattr(args, "sensor_phi_jitter", 0.05))
        phi_channels = self.in_channels if (self.sensor_phi and self.in_channels >= 2) else 1
        self.mospe = int(getattr(args, "mospe_experts", 1) or 1)
        if self.mospe not in (1, 2, 3, 4):
            raise ValueError("mospe_experts must be 1 (off), 2, 3 or 4.")
        self.mospe_views = tuple(v for v in MOSPE_VIEWS if v in self.active_views)
        if self.mospe > 1 and not self.mospe_views:
            raise ValueError("mospe_experts>1 requires at least one sparse learnable view active.")
        self._mospe_variants = {}
        self._mospe_summaries = {}

        def wavefilter_kwargs(k):
            return (dict(args.wf) if self.mospe == 1 or "wavefilter" not in self.mospe_views
                    else mospe_expert_spec("wavefilter", k, self.mospe, dict(args.wf)))

        if "wavefilter" in self.active_views:
            self.wf = BoundedWaveFilter(**wavefilter_kwargs(0), channels=phi_channels,
                                        channel_jitter=sensor_jitter)
        else:
            self.wf = None
        if "envelope" in self.active_views:
            env = specs["envelope"]
            carrier_spec = (env["carrier"] if self.mospe == 1 or "envelope" not in self.mospe_views
                            else mospe_expert_spec("envelope", 0, self.mospe, env)["carrier"])
            if phi_channels > 1:
                self.carrier = ChannelGaussianBands(**carrier_spec, channels=phi_channels,
                                                    channel_jitter=sensor_jitter)
                self.modulation = ChannelGaussianBands(**env["modulation"], channels=phi_channels,
                                                       channel_jitter=sensor_jitter)
            else:
                self.carrier = GaussianBands(**carrier_spec)
                self.modulation = GaussianBands(**env["modulation"])
            self.lags = tuple(env["diagnostics"]["lags"])
            if (self.carrier.count, self.modulation.count, self.lags) != (2, 3, (16, 32, 64)):
                raise ValueError("This declared envelope readout requires 2 carriers, 3 modulation bands and lags 16/32/64.")
            if float(env["diagnostics"]["epsilon"]) != self.eps:
                raise ValueError("Envelope diagnostics and feature_epsilon must agree.")
        else:
            self.carrier = None
            self.modulation = None
            self.lags = ()

        def transform_kwargs(name, spec, k):
            return (spec["transform"] if self.mospe == 1 or name not in self.mospe_views
                    else mospe_expert_spec(name, k, self.mospe, spec))

        self.transforms = nn.ModuleDict()
        self.coarse_groups = {}
        for name, rows in TF_ROWS.items():
            if name not in self.active_views:
                continue
            spec = specs[name]
            branch = TimeFrequencyBranch(spec["type"], self.in_channels,
                                         transform_kwargs(name, spec, 0), spec["readout"],
                                         channels=phi_channels, channel_jitter=sensor_jitter)
            if branch.transform.row_count != rows:
                raise ValueError(f"{name}: changed rows require an explicit dimension/config revision.")
            self.transforms[name] = branch.transform
            self.coarse_groups[name] = 8 if name.startswith("stft_") else rows

        # MoSPE hidden expert dimension: K-1 additional band-anchored operator
        # copies per sparse learnable view (expert 0 is the primary above).
        self.mospe_expert_ops = nn.ModuleDict()
        if self.mospe > 1:
            from .TSPN_tf_operators import CWTMap, ChirpletMap, StockwellMap
            tf_kind = {"morlet": (CWTMap,), "mexican_hat": (CWTMap,),
                       "stockwell": (StockwellMap,), "chirplet_up": (ChirpletMap,)}
            for view in self.mospe_views:
                for k in range(1, self.mospe):
                    spec_k = mospe_expert_spec(view, k, self.mospe,
                                               specs.get(view, dict(args.wf)))
                    if view == "wavefilter":
                        self.mospe_expert_ops[f"{view}_k{k}"] = BoundedWaveFilter(
                            **spec_k, channels=phi_channels, channel_jitter=sensor_jitter)
                    elif view == "envelope":
                        if phi_channels > 1:
                            carrier_k = ChannelGaussianBands(**spec_k["carrier"], channels=phi_channels,
                                                             channel_jitter=sensor_jitter)
                            modulation_k = ChannelGaussianBands(**spec_k["modulation"], channels=phi_channels,
                                                                channel_jitter=sensor_jitter)
                        else:
                            carrier_k = GaussianBands(**spec_k["carrier"])
                            modulation_k = GaussianBands(**spec_k["modulation"])
                        holder = nn.Module()
                        holder.carrier = carrier_k
                        holder.modulation = modulation_k
                        self.mospe_expert_ops[f"{view}_k{k}"] = holder
                    else:
                        (cls,) = tf_kind[view]
                        self.mospe_expert_ops[f"{view}_k{k}"] = cls(
                            **spec_k, channels=phi_channels, channel_jitter=sensor_jitter)

        self.layout_specs = expected_layout_specs(
            self.in_channels, self.readout_mode, self.bins, active_views=self.active_views
        )
        self.feature_dims = expected_feature_dims(
            self.in_channels, self.readout_mode, self.bins, active_views=self.active_views
        )
        obsolete = ("branch_hidden", "embedding_dim", "fusion_hidden", "gate_hidden", "gate_enabled")
        present = [key for key in obsolete if hasattr(args, key)]
        if present:
            raise ValueError(f"Obsolete v3 width/gate keys: {present}; use width_base, width_scale, gate_mode.")

        gate_arch = getattr(args, "gate_arch", "dense")
        descriptor_norm = getattr(args, "descriptor_norm", "view")
        if self.readout_mode not in ("fine", "coarse", "anchored_ms"):
            raise ValueError("readout_mode must be fine, coarse or anchored_ms")
        self._anchored = self.readout_mode == "anchored_ms"
        coarse_dims = None
        if self._anchored:
            with torch.no_grad():
                probe = self._extract_coarse(torch.zeros(2, 4096, self.in_channels))
            coarse_dims = {k: int(v.shape[1]) for k, v in probe.items()}
        self.enable_g2_star = bool(getattr(args, "enable_g2_star", False))
        if self.enable_g2_star and not self._anchored:
            raise ValueError("enable_g2_star calibrates the anchored_ms coarse branch; declare readout_mode=anchored_ms.")
        self.classifier = FeatureGatedClassifier(
            self.feature_dims, self.classes,
            width_base=getattr(args, "width_base", 16),
            width_scale=getattr(args, "width_scale", 2),
            gate_mode=getattr(args, "gate_mode", "feature"),
            fusion=getattr(args, "fusion", "joint"),
            coarse_dims=coarse_dims,
            fine_droppath=float(getattr(args, "fine_droppath", 0.0)),
            tau_pool=str(getattr(args, "tau_pool", "none")),
            band_mask_prob=float(getattr(args, "band_mask_prob", 0.0)),
            view_droppath=dict(getattr(args, "view_droppath", {}) or {}),
            tf_band_pool=int(getattr(args, "tf_band_pool", 0)),
            loss_gated_droppath=bool(getattr(args, "loss_gated_droppath", False)),
            view_drop_pmax=float(getattr(args, "view_drop_pmax", 0.0)),
            view_drop_tau=float(getattr(args, "view_drop_tau", 0.04)),
            base_anchor=bool(getattr(args, "base_anchor", False)),
            freq_pool_kernel=int(getattr(args, "freq_pool_kernel", 0)),
            gate_arch=gate_arch,
            gate_gain=float(getattr(args, "gate_gain", 0.85)),
            gate_temperature=float(getattr(args, "gate_temperature", 2.0)),
            descriptor_norm=descriptor_norm,
            encoder_input_scale=getattr(args, "encoder_input_scale", "none"),
            head_input_norm=bool(getattr(args, "head_input_norm", False)),
            layout_specs=self.layout_specs,
            mospe_views=(self.mospe_views if self.mospe > 1 else ()),
            spec_conv=bool(getattr(args, "spec_conv", False)),
            enable_g2_star=self.enable_g2_star,
        )
        self.enable_f1_star = bool(getattr(args, "enable_f1_star", False))
        self.enable_f3_star = bool(getattr(args, "enable_f3_star", False))
        self.extension_bank = None
        if self.enable_f1_star or self.enable_f3_star:
            if not self._anchored or self.classifier.tau_pool != "mean_std":
                raise ValueError("MV-SPAN v7.2 features require anchored_ms and mean_std pooling.")
            if self.mospe != 1 or self.sensor_phi or self.classifier.spec_conv:
                raise ValueError("MV-SPAN v7.2 features require the shared anchor and the original fine encoder.")
            if self.classifier.tf_band_pool or self.classifier.freq_pool_kernel > 1:
                raise ValueError("MV-SPAN v7.2 features require the native fine frequency rows.")
        # Install only after all baseline modules consume their original RNG draws.
        if self.enable_f3_star:
            from .v72_modules import SensorGroupedSpectralCoordEncoder

            d_min = min(self.feature_dims.values())
            with torch.random.fork_rng(devices=[]):
                for name in ("stft_short", "stft_long"):
                    if name in self.active_views:
                        self.classifier.encoders[name] = SensorGroupedSpectralCoordEncoder(
                            self.in_channels, self.classifier.embedding, d_min)
        if self.enable_f1_star:
            from .v72_modules import AnchorResidualViewModule, SubbandOperatorParamBank

            if self.classifier.gate_arch != "aligned_st":
                raise ValueError("F1* requires the native row-constant aligned_st calibration.")
            k_ext = int(getattr(args, "f1_k_ext", 3))
            with torch.random.fork_rng(devices=[]):
                self.extension_bank = SubbandOperatorParamBank(self.active_views, specs, k_ext)
                self.classifier.extension_views.update({
                    name: AnchorResidualViewModule(self.layout_specs[name], k_ext, self.classifier.embedding)
                    for name in self.extension_bank.views
                })

    def _envelope_features(self, x: Tensor, *, carrier=None, modulation=None) -> Tensor:
        carrier = self.carrier if carrier is None else carrier
        modulation = self.modulation if modulation is None else modulation
        n = x.shape[-1]
        if n <= max(self.lags) + 1:
            raise ValueError("Envelope lag correlations need measured overlapping pairs.")
        carrier.check_grid(n)
        modulation.check_grid(n)
        frequency = torch.fft.rfftfreq(n, device=x.device, dtype=x.dtype)
        spectrum = torch.fft.rfft(x, dim=-1, norm="ortho")
        carrier_mask = carrier(frequency)
        if carrier_mask.ndim == 2:
            carrier_mask = carrier_mask[None, None]
        filtered = torch.fft.irfft(spectrum[:, :, None] * carrier_mask,
                                  n=n, dim=-1, norm="ortho")
        envelope = self._analytic_envelope(filtered)
        mean = envelope.mean(-1, keepdim=True)
        centered = envelope - mean
        power = torch.fft.rfft(centered, dim=-1, norm="ortho").abs().square()
        masks = modulation(frequency)
        masks = masks / masks.sum(-1, keepdim=True)
        if masks.ndim == 2:
            energy = torch.einsum("bckf,mf->bckm", power, masks)
        else:
            energy = torch.einsum("bckf,cmf->bckm", power, masks)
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
        features = OrderedDict()
        experts = (self.mospe > 1 and self.readout_mode in ("fine", "anchored_ms"))
        self._mospe_variants = {}   # view -> list of raw expert descriptors (k>=1)
        self._mospe_summaries = {}  # view -> (B, K, 2) pre-normalization summaries
        for name in ("identity", "hilbert", "wavefilter"):
            if name not in self.active_views:
                continue
            if name == "identity":
                value = signal
            elif name == "hilbert":
                value = self._analytic_envelope(signal)
            else:
                value = self.wf(signal)
            if self.readout_mode in ("fine", "anchored_ms"):
                features[name] = multiscale_waveform_features(value, self.bins, self.eps)
            else:
                centered = value - value.mean(-1, keepdim=True)
                features[name] = torch.stack(((value.square().mean(-1) + self.eps).sqrt(),
                                              (centered.square().mean(-1) + self.eps).sqrt(),
                                              value.abs().mean(-1)), -1).flatten(1)
            if experts and name == "wavefilter":
                self._collect_experts(
                    name,
                    [multiscale_waveform_features(self.mospe_expert_ops[f"{name}_k{k}"](signal),
                                                  self.bins, self.eps)
                     for k in range(1, self.mospe)],
                    features[name])
        if "envelope" in self.active_views:
            features["envelope"] = self._envelope_features(signal)
            if experts:
                holder_feats = [self._envelope_features(
                    signal,
                    carrier=self.mospe_expert_ops[f"envelope_k{k}"].carrier,
                    modulation=self.mospe_expert_ops[f"envelope_k{k}"].modulation)
                    for k in range(1, self.mospe)]
                self._collect_experts("envelope", holder_feats, features["envelope"])
        for name, transform in self.transforms.items():
            features[name] = time_frequency_features(transform.coefficients(x), self.bins,
                                                    self.eps, self.log_floor, self.readout_mode,
                                                    self.coarse_groups[name])
            if experts and name in self.mospe_views:
                self._collect_experts(
                    name,
                    [time_frequency_features(self.mospe_expert_ops[f"{name}_k{k}"].coefficients(x),
                                             self.bins, self.eps, self.log_floor,
                                             self.readout_mode, self.coarse_groups[name])
                     for k in range(1, self.mospe)],
                    features[name])
        return OrderedDict((name, features[name]) for name in self.active_views)

    def _collect_experts(self, name: str, expert_descriptors: list, primary: Tensor) -> None:
        """Stash raw expert variants and pre-normalization summaries (k=0 first)."""
        variants = [primary] + expert_descriptors
        self._mospe_variants[name] = expert_descriptors
        self._mospe_summaries[name] = torch.stack(
            [_descriptor_summary(z, self.eps) for z in variants], dim=1)

    def _extract_coarse(self, x: Tensor) -> OrderedDict:
        """Coarse descriptors per view (the v6.1 coarse extraction, always available)."""
        saved = self.readout_mode
        object.__setattr__(self, "readout_mode", "coarse")
        try:
            return self.extract_features(x)
        finally:
            object.__setattr__(self, "readout_mode", saved)

    def _extension_descriptor(self, name: str, operator: nn.Module, x: Tensor) -> Tensor:
        if name == "wavefilter":
            return multiscale_waveform_features(operator(x.transpose(1, 2)), self.bins, self.eps)
        if name == "envelope":
            return self._envelope_features(x.transpose(1, 2), carrier=operator.carrier,
                                           modulation=operator.modulation)
        return time_frequency_features(operator.coefficients(x), self.bins, self.eps, self.log_floor,
                                       self.readout_mode, self.coarse_groups[name])

    def extract_extension_features(self, x: Tensor) -> OrderedDict[str, Tensor]:
        """Return live raw B,K,D descriptors in each active view's native layout."""
        extensions = OrderedDict()
        if self.extension_bank is None:
            return extensions
        recompute = self.training and torch.is_grad_enabled()
        for name, operators in self.extension_bank.operators.items():
            values = []
            for operator in operators:
                descriptor = partial(self._extension_descriptor, name, operator)
                if recompute:
                    # The kernels and readouts are deterministic. Masks and DropPath
                    # are sampled later, outside the recomputed function.
                    value = checkpoint(descriptor, x, use_reentrant=False, preserve_rng_state=False)
                else:
                    value = descriptor(x)
                values.append(value)
            extensions[name] = torch.stack(values, dim=1)
        return extensions

    def forward(self, x: Tensor, data_id=None, task_id=None) -> Tensor:
        coarse = self._extract_coarse(x) if self._anchored else None
        features = self.extract_features(x)
        return self.classifier(features, coarse_features=coarse,
                               mospe_variants=self._mospe_variants or None,
                               mospe_summaries=self._mospe_summaries or None,
                               extension_features=self.extract_extension_features(x))

    def forward_details(self, x: Tensor) -> dict:
        coarse = self._extract_coarse(x) if self._anchored else None
        features = self.extract_features(x)
        extension_features = self.extract_extension_features(x)
        details = self.classifier.forward_details(
            features, coarse_features=coarse,
            mospe_variants=self._mospe_variants or None,
            mospe_summaries=self._mospe_summaries or None,
            extension_features=extension_features)
        details["features"] = features
        if self.extension_bank is not None:
            details.update(coarse_features=coarse, extension_features=extension_features)
        return details

    def frontend_coordinates(self) -> dict[str, Tensor]:
        """Effective physical coordinates of the active bounded operators."""
        from .TSPN_tf_operators import CWTMap, ChirpletMap, STFTMap, StockwellMap

        coordinates = {}

        def add_bands(name, bands):
            if bands is not None:
                center, width = bands.parameters_in_frequency()
                coordinates[f"{name}.center"] = center
                coordinates[f"{name}.width"] = width

        def add_transform(name, transform):
            if not transform.learnable:
                return
            if isinstance(transform, CWTMap):
                coordinates[f"{name}.scale"] = transform.effective_scales()
            elif isinstance(transform, STFTMap):
                coordinates[f"{name}.window_exponent"] = transform.effective_window_exponent()
            elif isinstance(transform, (StockwellMap, ChirpletMap)):
                coordinates[f"{name}.frequency"] = transform.current_frequency()
                if isinstance(transform, ChirpletMap):
                    coordinates[f"{name}.chirp_rate"] = transform.current_chirp_rate()

        if self.wf is not None:
            coordinates["wavefilter"] = self.wf.effective_parameters()
        add_bands("envelope.carrier", self.carrier)
        add_bands("envelope.modulation", self.modulation)
        for name, transform in self.transforms.items():
            add_transform(name, transform)
        def add_expert(name, expert):
            if isinstance(expert, BoundedWaveFilter):
                coordinates[name] = expert.effective_parameters()
            elif hasattr(expert, "carrier"):
                add_bands(f"{name}.carrier", expert.carrier)
                add_bands(f"{name}.modulation", expert.modulation)
            else:
                add_transform(name, expert)

        for name, expert in self.mospe_expert_ops.items():
            add_expert(name, expert)
        if self.extension_bank is not None:
            for view, operators in self.extension_bank.operators.items():
                for index, operator in enumerate(operators):
                    add_expert(f"extension.{view}.k{index}", operator)
        return coordinates

    def _sensor_phi_families(self) -> list[Tensor]:
        channels = self.in_channels if self.sensor_phi else 1
        tables = []
        for name, value in self.frontend_coordinates().items():
            if channels > 1 and (value.ndim == 0 or value.shape[0] != channels):
                raise ValueError(f"{name}: expected one coordinate row per sensor")
            tables.append(value.float().reshape(channels, -1))
        return tables

    def consume_auxiliary_losses(self):
        """Cross-channel center anchoring for per-sensor phi (Default_task hook)."""
        if not self.sensor_phi or self.in_channels < 2 or self.sensor_phi_lambda <= 0.0:
            return {}
        families = self._sensor_phi_families()
        if not families:
            return {}
        penalty = None
        for table in families:
            deviation = table - table.mean(dim=0, keepdim=True)
            term = deviation.square().mean()
            penalty = term if penalty is None else penalty + term
        return {"sensor_phi_anchor": self.sensor_phi_lambda * penalty}

    def v72_extension_weight_decay_groups(self, weight_decay: float):
        from .v72_modules import extension_weight_decay_groups

        return extension_weight_decay_groups(self, self.classifier.extension_views, weight_decay)

    def weight_decay_groups(self, encoder_weight_decay: float):
        """Decay Linear weights in view encoders and classification heads.

        The spectral Conv1d kernels, operator coordinates, biases, calibration
        and routing parameters belong to the zero-decay group.
        """
        decayed, seen = [], set()

        def collect(root):
            for sub in root.modules():
                if isinstance(sub, nn.Linear) and id(sub.weight) not in seen:
                    seen.add(id(sub.weight))
                    decayed.append(sub.weight)

        classifier = self.classifier
        collect(classifier.encoders)
        collect(classifier.coarse_encoders)
        for attr in ("head", "head_base", "head_joint", "heads"):
            module = getattr(classifier, attr, None)
            if module is not None:
                collect(module)
        rest = [p for p in self.parameters() if id(p) not in seen]
        if len(decayed) + len(rest) != len(list(self.parameters())):
            raise RuntimeError("weight decay groups must partition the parameters.")
        return [{"params": decayed, "weight_decay": float(encoder_weight_decay)},
                {"params": rest, "weight_decay": 0.0}]

    def descriptor_names(self) -> OrderedDict:
        return descriptor_names(self.in_channels, self.readout_mode, self.bins, active_views=self.active_views)
