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
