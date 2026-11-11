from collections import OrderedDict

import pytest
import torch

from src.model_factory.X_model.MVSPAN import FeatureGatedClassifier


def test_four_modes_have_neutral_and_shared_initial_prediction() -> None:
    dims = OrderedDict([('time', 5), ('frequency', 7)])
    features = {'time': torch.randn(3, 5), 'frequency': torch.randn(3, 7)}
    models = []
    for mode in ('feature', 'additive_control', 'none', 'view_control'):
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
    model = FeatureGatedClassifier(OrderedDict([('one', 6), ('two', 4)]), 3).eval()
    with torch.no_grad():
        model.gate[-1].weight.normal_(std=0.1)
    u = torch.randn(2, 10, requires_grad=True)
    keep = torch.tensor([1, 0, 1, 1, 1, 1, 0, 1, 1, 1], dtype=u.dtype)
    direct = model.forward_from_normalized(u, feature_mask=keep, conditioning_mask=torch.ones_like(keep))
    replay = model.forward_from_normalized(u, feature_mask=keep, frozen_weights=model.feature_weights(u))
    torch.testing.assert_close(direct['logits'], replay['logits'], rtol=0, atol=0)
    assert torch.count_nonzero(direct['modulated_features'][:, keep == 0]) == 0
    with pytest.raises(ValueError, match='OR a conditioning mask'):
        model.forward_from_normalized(u, conditioning_mask=keep, frozen_weights=replay['weights'])
