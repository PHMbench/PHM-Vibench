from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from src.model_factory.X_model.MVSPAN import (
    FeatureGatedClassifier,
    Model,
    VIEW_NAMES,
    expected_feature_dims,
    expected_layout_specs,
)


def test_four_modes_have_neutral_and_shared_initial_prediction() -> None:
    dims = OrderedDict([("time", 5), ("frequency", 7)])
    features = {"time": torch.randn(3, 5), "frequency": torch.randn(3, 7)}
    models = []
    for mode in ("feature", "additive_control", "none", "view_control"):
        torch.manual_seed(42)
        models.append(FeatureGatedClassifier(dims, classes=3, gate_mode=mode))
    baseline = models[0](features)
    for model in models[1:]:
        torch.testing.assert_close(model(features), baseline, rtol=0, atol=0)
        for name, value in model.state_dict().items():
            if name in models[0].state_dict() and value.shape == models[0].state_dict()[name].shape:
                torch.testing.assert_close(value, models[0].state_dict()[name], rtol=0, atol=0)
    assert sum(p.numel() for p in models[0].parameters()) == sum(
        p.numel() for p in models[1].parameters()
    )


def test_direct_mask_matches_frozen_weight_replay_with_non_neutral_gate() -> None:
    torch.manual_seed(7)
    model = FeatureGatedClassifier(OrderedDict([("one", 6), ("two", 4)]), 3).eval()
    with torch.no_grad():
        model.gate[-1].weight.normal_(std=0.1)
    u = torch.randn(2, 10, requires_grad=True)
    keep = torch.tensor([1, 0, 1, 1, 1, 1, 0, 1, 1, 1], dtype=u.dtype)
    direct = model.forward_from_normalized(u, feature_mask=keep, conditioning_mask=torch.ones_like(keep))
    replay = model.forward_from_normalized(u, feature_mask=keep, frozen_weights=model.feature_weights(u))
    torch.testing.assert_close(direct["logits"], replay["logits"], rtol=0, atol=0)
    assert torch.count_nonzero(direct["modulated_features"][:, keep == 0]) == 0
    with pytest.raises(ValueError, match="OR a conditioning mask"):
        model.forward_from_normalized(u, conditioning_mask=keep, frozen_weights=replay["weights"])


def test_aligned_gate_neutral_init_parameter_parity_and_leave_self_out() -> None:
    layouts = expected_layout_specs(channels=2, mode="fine", bins=4, active_views=("identity", "hilbert", "stft_short"))
    dims = expected_feature_dims(channels=2, mode="fine", bins=4, active_views=("identity", "hilbert", "stft_short"))
    features = {name: torch.randn(4, d) for name, d in dims.items()}

    models = {}
    for mode in ("feature", "additive_control", "none", "view_control"):
        torch.manual_seed(99)
        models[mode] = FeatureGatedClassifier(
            dims,
            classes=5,
            gate_mode=mode,
            gate_arch="aligned",
            descriptor_norm="stat",
            layout_specs=layouts,
        )

    base_out = models["feature"](features)
    for mode, m in models.items():
        torch.testing.assert_close(m(features), base_out, rtol=0, atol=0)
    assert sum(p.numel() for p in models["feature"].parameters()) == sum(
        p.numel() for p in models["additive_control"].parameters()
    )

    # Perturb final gate layer and verify leave-self-out cross-view invariance + telescope decomposition.
    fg = models["feature"].eval()
    with torch.no_grad():
        fg.gate[-1].weight.normal_(std=0.25)
        fg.gate[-1].bias.normal_(std=0.05)

    u = fg.prepare_features(features)
    d0 = dims["identity"]
    mask_view0 = torch.ones(u.shape[1], dtype=u.dtype)
    mask_view0[:d0] = 0.0

    w_full = fg.feature_weights(u)
    w_masked = fg.feature_weights(u * mask_view0)
    # Leave-self-out property: masking view 0 leaves view 0's own gate weights invariant,
    # while updating cross-view weights of views 1 and 2!
    torch.testing.assert_close(w_full[:, :d0], w_masked[:, :d0], rtol=0, atol=0)
    assert not torch.allclose(w_full[:, d0:], w_masked[:, d0:])
    assert torch.all((w_full >= 0.15 - 1e-6) & (w_full <= 1.85 + 1e-6))

    # Exact direct + context|direct decomposition & frozen replay match
    full_logits = fg.forward_from_normalized(u)["logits"]
    direct_out = fg.forward_from_normalized(u, feature_mask=mask_view0, conditioning_mask=torch.ones_like(mask_view0))
    replay_out = fg.forward_from_normalized(u, feature_mask=mask_view0, frozen_weights=w_full)
    both_out = fg.forward_from_normalized(u, feature_mask=mask_view0, conditioning_mask=mask_view0)
    torch.testing.assert_close(direct_out["logits"], replay_out["logits"], rtol=0, atol=0)

    delta_total = full_logits - both_out["logits"]
    delta_direct = full_logits - direct_out["logits"]
    delta_ctx_given_direct = direct_out["logits"] - both_out["logits"]
    torch.testing.assert_close(delta_total, delta_direct + delta_ctx_given_direct, rtol=1e-6, atol=1e-6)


def test_v6_1_aligned_st_spectral_contrast_preservation_and_parity() -> None:
    layouts = expected_layout_specs(
        channels=3, mode="fine", bins=4, active_views=("identity", "envelope", "stft_short", "morlet")
    )
    dims = expected_feature_dims(
        channels=3, mode="fine", bins=4, active_views=("identity", "envelope", "stft_short", "morlet")
    )
    features = {name: torch.randn(4, d) for name, d in dims.items()}

    models = {}
    for mode in ("feature", "additive_control", "none", "view_control"):
        torch.manual_seed(123)
        models[mode] = FeatureGatedClassifier(
            dims,
            classes=6,
            gate_mode=mode,
            gate_arch="aligned_st",
            gate_gain=0.85,
            gate_temperature=1.5,
            descriptor_norm="view",
            encoder_input_scale="sqrt_dim",
            head_input_norm=True,
            layout_specs=layouts,
        )

    base_logits = models["feature"](features)
    for mode, m in models.items():
        # Neutral init equivalence across all 4 arms
        torch.testing.assert_close(m(features), base_logits, rtol=1e-6, atol=1e-6)
    assert sum(p.numel() for p in models["feature"].parameters()) == sum(
        p.numel() for p in models["additive_control"].parameters()
    )

    fg = models["feature"].eval()
    ac = models["additive_control"].eval()
    with torch.no_grad():
        fg.gate[-1].weight.normal_(std=0.3)
        fg.gate[-1].bias.normal_(std=0.05)
        ac.load_state_dict(fg.state_dict(), strict=True)

    u = fg.prepare_features(features)
    # 1. Verify exact leave-self-out invariance + intervention identity
    d0 = dims["identity"]
    mask0 = torch.ones(u.shape[1], dtype=u.dtype)
    mask0[:d0] = 0.0
    w_full = fg.feature_weights(u)
    w_m0 = fg.feature_weights(u * mask0)
    torch.testing.assert_close(w_full[:, :d0], w_m0[:, :d0], rtol=0, atol=0)
    assert not torch.allclose(w_full[:, d0:], w_m0[:, d0:])

    # 2. Verify Proposition 1: Spectral-Contrast Preservation in FG vs Zero Contrast Modulation in AC
    # Locate stft_short slice (C=3, R=65, S=5, M=4)
    stft_start = dims["identity"] + dims["envelope"]
    stft_end = stft_start + dims["stft_short"]
    u_stft = u[:, stft_start:stft_end].reshape(4, 3, 65, 5, 4)
    v_fg = fg.forward_from_normalized(u)["modulated_features"][:, stft_start:stft_end].reshape(4, 3, 65, 5, 4)
    v_ac = ac.forward_from_normalized(u)["modulated_features"][:, stft_start:stft_end].reshape(4, 3, 65, 5, 4)
    w_stft = w_full[:, stft_start:stft_end].reshape(4, 3, 65, 5, 4)

    # Zero-sum spectral contrast vector q across R=65 rows (1^T q == 0)
    q = torch.linspace(-1.0, 1.0, 65)
    q = q - q.mean()
    contrast_u = torch.einsum("r,bcrsf->bcsf", q, u_stft)
    contrast_fg = torch.einsum("r,bcrsf->bcsf", q, v_fg)
    contrast_ac = torch.einsum("r,bcrsf->bcsf", q, v_ac)
    torch.testing.assert_close(contrast_fg, w_stft[:, :, 0, :, :] * contrast_u, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(contrast_ac, contrast_u, rtol=1e-5, atol=1e-5)
