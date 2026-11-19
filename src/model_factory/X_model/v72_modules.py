"""Complementary operator residuals and grouped STFT encoding for MV-SPAN v7.2."""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .MVSPAN import BoundedWaveFilter, MOSPE_CHIRP_RATES, _ScaledLinear, _log_bands
from .TSPN_fusion import GaussianBands
from .TSPN_tf_operators import CWTMap, ChirpletMap, StockwellMap


class SqrtDimLinear(nn.Module):
    """Use the baseline input-dimension scaling relative to the reference width."""

    def __init__(self, in_features: int, out_features: int, reference_dim: int = 1):
        super().__init__()
        self.linear = _ScaledLinear(in_features, out_features, input_scale=math.sqrt(reference_dim / in_features))

    def forward(self, input: Tensor) -> Tensor:
        return self.linear(input)


class SensorGroupedSpectralCoordEncoder(nn.Module):
    """Encode 65 ordered STFT rows per sensor, then project the joint subband readout."""

    def __init__(self, channels: int, embedding: int = 32, reference_dim: int = 1):
        super().__init__()
        self.channels = channels
        self.register_buffer("frequency_coord", torch.linspace(-1.0, 1.0, 65), persistent=False)
        self.branches = nn.ModuleList([
            nn.Conv1d(9 * channels, 4 * channels, 1, groups=channels),
            *(nn.Conv1d(9 * channels, 4 * channels, 3, padding=d, dilation=d, groups=channels)
              for d in (1, 2, 4)),
        ])
        self.norm = nn.GroupNorm(channels, 16 * channels, affine=False)
        self.mix = nn.Conv1d(16 * channels, 6 * channels, 1, groups=channels)
        self.avg_pool = nn.AvgPool1d(7, stride=4)
        self.max_pool = nn.MaxPool1d(7, stride=4)
        self.project = nn.Sequential(
            SqrtDimLinear(192 * channels, 2 * embedding, reference_dim),
            nn.GELU(), nn.Linear(2 * embedding, embedding), nn.GELU(),
        )

    def encode_sensors(self, features: Tensor) -> Tensor:
        """Return B,C,6,65 activations prior to any joint projection."""
        b = features.shape[0]
        if features.shape != (b, self.channels, 65, 8):
            raise ValueError("Grouped STFT encoder expects B,C,65,8 descriptors.")
        coords = self.frequency_coord.to(features).view(1, 1, 65, 1).expand(b, self.channels, 65, 1)
        signal = torch.cat((features, coords), dim=-1).transpose(2, 3).reshape(b, 9 * self.channels, 65)
        local = torch.cat([conv(signal).reshape(b, self.channels, 4, 65) for conv in self.branches], dim=2)
        local = F.gelu(self.norm(local.flatten(1, 2)))
        return F.gelu(self.mix(local)).reshape(b, self.channels, 6, 65)

    @staticmethod
    def pad_subband(signal: Tensor) -> Tensor:
        return F.pad(signal, (1, 1), mode="replicate")

    def pool_subbands(self, features: Tensor) -> Tensor:
        b = features.shape[0]
        signal = self.pad_subband(features.flatten(1, 2))
        pooled = torch.cat((self.avg_pool(signal), self.max_pool(signal)), dim=-1)
        return pooled.reshape(b, self.channels, 192)

    def forward_sensor_features(self, flat: Tensor) -> Tensor:
        return self.pool_subbands(self.encode_sensors(flat.reshape(flat.shape[0], self.channels, 65, 8)))

    def forward(self, flat: Tensor) -> Tensor:
        return self.project(self.forward_sensor_features(flat).flatten(1))


class JointExtensionLayerNorm(nn.Module):
    """Compress raw descriptors, then normalize jointly across specialists and features."""

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, features: Tensor) -> Tensor:
        return F.layer_norm(torch.asinh(features), features.shape[1:], eps=self.eps)


_EXTENSION_ROWS = {"wavefilter": 1, "envelope": 2, "morlet": 4, "mexican_hat": 4,
                   "stockwell": 5, "chirplet_up": 4}


def _subband_rows(low: float, high: float, rows: int):
    """Log-spaced row midpoints and disjoint interior bounds in one specialist band."""
    start, span = math.log(low), math.log(high / low)
    centers = [math.exp(start + span * (i + 0.5) / rows) for i in range(rows)]
    bounds = [[math.exp(start + span * (i + t) / rows) for t in (0.15, 0.85)] for i in range(rows)]
    return centers, bounds


class SubbandOperatorParamBank(nn.Module):
    """Three sets of live bounded operators for each active sparse view."""

    def __init__(self, active_views: Sequence[str], specs: Mapping, k_ext: int):
        super().__init__()
        if k_ext != 3:
            raise ValueError("F1* specifies exactly three extension specialists.")
        self.views = tuple(name for name in active_views if name in _EXTENSION_ROWS)
        if not self.views:
            raise ValueError("F1* needs an active sparse view with trainable operator coordinates.")
        self.operators = nn.ModuleDict({name: nn.ModuleList([
            self._operator(name, i, k_ext, specs) for i in range(k_ext)
        ]) for name in self.views})

    @staticmethod
    def _operator(name, i, k_ext, specs):
        if name == "wavefilter":
            low, high = _log_bands(0.02, 0.42, k_ext)[i]
            centers, bounds = _subband_rows(low, high, 1)
            width = (high - low) * (0.8 if i % 2 == 0 else 0.35)
            return BoundedWaveFilter(centers[0], width, bounds[0], [0.9 * width, 1.1 * width])
        if name == "envelope":
            low, high = _log_bands(0.02, 0.42, k_ext)[i]
            centers, bounds = _subband_rows(low, high, 2)
            # Reserve strictly positive DC/Nyquist margins for every allowed width.
            widths = [min(0.025, 0.2 * (hi - lo), 0.25 * min(lo, 0.5 - hi)) for lo, hi in bounds]
            operator = nn.Module()
            operator.carrier = GaussianBands(centers, widths, bounds, [[0.9 * w, 1.1 * w] for w in widths])
            operator.modulation = GaussianBands(**specs[name]["modulation"])
            return operator

        transform = dict(specs[name]["transform"])
        transform.update(learnable=True, trainable=True)
        rows = _EXTENSION_ROWS[name]
        if name in ("morlet", "mexican_hat"):
            center = transform.get("omega0", 6.0) if name == "morlet" else math.sqrt(2)
            # The CWT Nyquist guard concerns the main support c+3, not the center c.
            high = min(0.42, 0.98 * 0.5 * center / (center + 3))
            low, high = _log_bands(0.02, high, k_ext)[i]
            freq, freq_bounds = _subband_rows(low, high, rows)
            factor = center / (2 * math.pi)
            transform.update(scales=[factor / f for f in freq],
                             scale_bounds=[[factor / hi, factor / lo] for lo, hi in freq_bounds])
            return CWTMap(**transform)
        if name == "stockwell":
            width = float(transform.get("width_factor", 1.0))
            high = min(0.42, 0.98 * 0.5 / (1 + 3 / (2 * math.pi * width)))
            low, high = _log_bands(0.02, high, k_ext)[i]
            freq, bounds = _subband_rows(low, high, rows)
            return StockwellMap(**dict(transform, frequencies=freq, frequency_bounds=bounds))

        rate, rate_bounds = MOSPE_CHIRP_RATES[i]
        sigma = float(transform["window_sigma"])
        radius = math.ceil(sigma * float(transform.get("truncate", 4.0)))
        margin = max(abs(v) for v in rate_bounds) * radius + 3 / (2 * math.pi * sigma)
        low, high = _log_bands(margin + 0.008, min(0.42, 0.5 - margin - 0.008), k_ext)[i]
        freq, bounds = _subband_rows(low, high, rows)
        return ChirpletMap(**dict(transform, frequencies=freq, frequency_bounds=bounds,
                                  chirp_rate=rate, chirp_rate_bounds=rate_bounds))


class AnchorResidualViewModule(nn.Module):
    """Encode calibrated extension descriptors and return a gated view residual."""

    def __init__(self, layout: Sequence[tuple[int, int, int, int]], k_ext: int, embedding: int):
        super().__init__()
        self.layout = tuple(layout)
        self.k_ext = k_ext
        self.raw_sizes = tuple(c * r * s * m for c, r, s, m in self.layout)
        self.pooled_sizes = tuple(c * r * 2 * m for c, r, _, m in self.layout)
        channels, rows, _, _ = self.layout[0]
        stats = sum(2 * m for _, _, _, m in self.layout)
        self.normalize = JointExtensionLayerNorm()
        self.gamma = nn.Parameter(torch.zeros(()))
        self.bank_conv = nn.Conv1d(k_ext * stats, embedding, 1)
        self.bank_fc1 = SqrtDimLinear(channels * rows * embedding, 2 * embedding)
        self.bank_fc2 = nn.Linear(2 * embedding, embedding)

    def forward(self, calibrated: Tensor, *, feature_mask: Tensor | None = None,
                band_mask: Tensor | None = None) -> Tensor:
        if feature_mask is not None:
            calibrated = calibrated * feature_mask[:, None]
        b, k, _ = calibrated.shape
        chunks = []
        masks = (band_mask.split(self.pooled_sizes) if band_mask is not None
                 else (None,) * len(self.layout))
        for block, (c, r, s, m), mask in zip(calibrated.split(self.raw_sizes, dim=-1), self.layout, masks):
            x = block.reshape(b, k, c, r, s, m)
            pooled = torch.cat((x.mean(dim=-2), x.std(dim=-2, unbiased=False)), dim=-1)
            if mask is not None:
                pooled = pooled * mask.reshape(c, r, 2 * m)
            chunks.append(pooled)
        joined = torch.cat(chunks, dim=-1)  # B,K,C,R,2*sum(M), including the envelope diagnostics.
        encoded = F.gelu(self.bank_conv(joined.permute(0, 1, 4, 2, 3).flatten(1, 2).flatten(2)))
        residual = F.gelu(self.bank_fc2(F.gelu(self.bank_fc1(encoded.flatten(1)))))
        if feature_mask is not None:
            # Whole-view deletion must also remove the extension encoder's bias.
            residual = residual * feature_mask.any(dim=-1, keepdim=True)
        return self.gamma.tanh() * residual


def extension_weight_decay_groups(model: nn.Module, modules: nn.Module, weight_decay: float):
    """Only weights in the complement encoder receive decoupled weight decay."""
    decayed = [layer.weight for layer in modules.modules() if isinstance(layer, (nn.Conv1d, nn.Linear))]
    decayed_ids = {id(p) for p in decayed}
    other = [p for p in model.parameters() if id(p) not in decayed_ids]
    return [{"params": decayed, "weight_decay": weight_decay}, {"params": other, "weight_decay": 0.0}]
