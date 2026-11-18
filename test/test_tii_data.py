"""Native TII data boundaries using constructed source fixtures."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import h5py
import pandas as pd
import pytest
import torch

from phmfactory.config import analyze_config
from scripts.tii_make_fixture import main as make_fixture
from src.data_factory import build_data
from src.data_factory.tii_data import load_tii_target_data
from src.model_factory import build_model
from src.task_factory import build_task


@pytest.fixture
def native_fixture(tmp_path: Path):
    root = tmp_path / "fixture"
    with patch("sys.argv", ["tii_make_fixture", "--output", str(root)]):
        make_fixture()
    resolved = analyze_config(root / "native.yaml")
    args = {
        key: SimpleNamespace(**value)
        for key, value in resolved.runtime_config().items()
        if isinstance(value, dict)
    }
    return root, args["data"], args["task"]


@pytest.mark.parametrize(
    "filename,column,message",
    [
        ("metadata.csv", "Label", "labels must be finite integers"),
        ("records.csv", "channel", "channel must be a nonnegative integer"),
    ],
)
def test_fractional_label_or_channel_fails_before_signal_read(
    native_fixture, filename: str, column: str, message: str
) -> None:
    root, args_data, args_task = native_fixture
    path = root / filename
    table = pd.read_csv(path)
    table.loc[0, column] = 0.5
    table.to_csv(path, index=False)

    with (
        patch("src.data_factory.tii_data.h5py.File") as open_h5,
        patch("src.data_factory.dataset_task.DG.tii_joint_dataset.project_window") as project,
        pytest.raises(ValueError, match=message),
    ):
        build_data(args_data, args_task)
    open_h5.assert_not_called()
    project.assert_not_called()
    assert not (root / "scratch").exists()


def test_source_factory_uses_registered_dataset_and_generic_sampler(native_fixture) -> None:
    """Exercise real source-only dispatch without constructing a target episode."""
    from src.data_factory.explicit_data_factory import ExplicitDataFactory

    _, args_data, args_task = native_fixture
    calls = []
    original_dataset = ExplicitDataFactory._init_dataset
    original_sampler = ExplicitDataFactory.get_sampler

    def record_dataset(factory):
        calls.append("dataset")
        return original_dataset(factory)

    def record_sampler(factory, mode="train"):
        calls.append(f"sampler:{mode}")
        return original_sampler(factory, mode)

    with patch.object(ExplicitDataFactory, "_init_dataset", record_dataset), patch.object(
        ExplicitDataFactory, "get_sampler", record_sampler
    ):
        factory = build_data(args_data, args_task)

    assert calls == ["dataset", "sampler:train", "sampler:val"]
    assert set(next(iter(factory.get_dataloader("train")))) == {1, 2}


def test_source_rounds_match_grouped_pcg64_schedule(native_fixture) -> None:
    _, args_data, args_task = native_fixture
    factory = build_data(args_data, args_task)
    sources = factory.train_dataset.sources
    for round_index, batch in enumerate(factory.get_dataloader("train")):
        rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([args_data.seed, round_index])))
        for source in sorted(sources):
            windows = sources[source]
            names = sorted(set(windows["group"]))
            groups = {name: [i for i, group in enumerate(windows["group"]) if group == name]
                      for name in names}
            choices = [groups[names[int(rng.integers(len(names)))]]
                       for _ in range(args_data.source_batch_size)]
            indices = [rows[int(rng.integers(len(rows)))] for rows in choices]
            assert batch[source]["window_index"] == indices
            for field in ("file_id", "recording_id", "group", "role"):
                assert batch[source][field] == [windows[field][i] for i in indices]
            for field in ("x", "incremental", "availability", "y"):
                assert torch.equal(batch[source][field], windows[field][indices])


def test_generic_source_matches_legacy_inventory_and_batches(native_fixture) -> None:
    from src.data_factory.dataset_task.DG.tii_joint_dataset import TII_projected_dataset
    from src.data_factory.dataset_task.Dataset_cluster import IdIncludedDataset
    from src.data_factory.tii_sampling import SourceRounds, fit_source_rms

    root, args_data, args_task = native_fixture
    metadata = pd.read_csv(root / 'metadata.csv')
    # Deliberately interleave sources and roles to exercise historical Name/row order.
    metadata = metadata.iloc[[8, 4, 0, 12, 9, 1, 13, 5, 10, 2, 14, 6, 11, 3, 15, 7]]
    metadata.to_csv(root / 'metadata.csv', index=False)
    records = pd.read_csv(root / 'records.csv')
    records.loc[records.group == 1, 'group'] = 0
    records.loc[records.group == 5, 'group'] = 4
    records.to_csv(root / 'records.csv', index=False)
    with h5py.File(root / 'TII_tensor_fixture_1.h5', 'r+') as h5:
        signal = h5['0'][:]
        del h5['0']
        h5.create_dataset('0', data=np.concatenate([signal, signal[:64]]))
    legacy = TII_projected_dataset.from_inventory(
        metadata, records, args_data, root, False,
        ('source_train', 'source_val'), args_task.source_system_ids)
    factory = build_data(args_data, args_task)
    assert isinstance(factory.train_dataset, IdIncludedDataset)
    assert isinstance(factory.val_dataset, IdIncludedDataset)
    assert factory.window_inventory == legacy.window_inventory
    assert factory.source_rms == fit_source_rms(legacy.collections['source_train'])
    for role, dataset in [('source_train', factory.train_dataset),
                          ('source_val', factory.val_dataset)]:
        assert list(dataset.sources) == list(legacy.collections[role])
        for source, expected in legacy.collections[role].items():
            for key, value in expected.items():
                actual = dataset.sources[source][key]
                assert torch.equal(actual, value) if torch.is_tensor(value) else actual == value
    old_rounds = SourceRounds(legacy.collections['source_train'], rounds=args_data.rounds,
                              batch_size=args_data.source_batch_size, seed=args_data.seed)
    for index, actual in enumerate(factory.train_loader):
        expected = old_rounds[index]
        assert actual.keys() == expected.keys()
        for source in expected:
            assert actual[source].keys() == expected[source].keys()
            for key, value in expected[source].items():
                observed = actual[source][key]
                assert torch.equal(observed, value) if torch.is_tensor(value) else observed == value
    for actual, expected in zip(factory.val_loader,
                                legacy.validation_batches(args_data.source_batch_size), strict=True):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert torch.equal(actual[key], value) if torch.is_tensor(value) else actual[key] == value


@pytest.mark.parametrize('string_ids', [False, True])
def test_direct_h5_projection_matches_inventory_reader_on_source_data(native_fixture, string_ids) -> None:
    from src.data_factory.dataset_task.DG.tii_joint_dataset import TII_projected_dataset

    root, args_data, args_task = native_fixture
    selected = pd.read_csv(root / 'metadata.csv')
    records = pd.read_csv(root / 'records.csv')
    if string_ids:
        for name, rows in selected.groupby('Name'):
            with h5py.File(root / f'{name}.h5', 'r+') as h5:
                for fid in rows.Id:
                    h5.move(str(fid), f'record-{fid}')
        selected['Id'] = selected.Id.map(lambda fid: f'record-{fid}')
        records['Id'] = records.Id.map(lambda fid: f'record-{fid}')
    args = (selected, records, args_data, root, False,
            ('source_train', 'source_val'), args_task.source_system_ids)
    inventory = TII_projected_dataset.from_inventory(*args)
    direct = TII_projected_dataset.from_root(*args)
    assert direct.window_inventory == inventory.window_inventory
    for role, sources in inventory.collections.items():
        assert sources.keys() == direct.collections[role].keys()
        for source, windows in sources.items():
            for key, value in windows.items():
                actual = direct.collections[role][source][key]
                assert torch.equal(actual, value) if torch.is_tensor(value) else actual == value


def test_projected_file_datasets_share_source_tensor_storage(native_fixture) -> None:
    _, args_data, args_task = native_fixture
    factory = build_data(args_data, args_task)
    for dataset in (factory.train_dataset, factory.val_dataset):
        for item in dataset.dataset_dict.values():
            role_sources, = item.collections.values()
            (source, windows), = role_sources.items()
            start = item.source_offset
            for field in ('x', 'incremental', 'availability', 'y'):
                local = windows[field]
                shared = dataset.sources[source][field]
                assert local.untyped_storage().data_ptr() == shared.untyped_storage().data_ptr()
                assert local.storage_offset() == shared[start:].storage_offset()
                assert torch.equal(local, shared[start:start + len(item)])


def test_projection_aggregation_releases_each_field_before_next(native_fixture) -> None:
    import weakref
    from src.data_factory.tii_sampling import prepare_projected_dataset

    _, args_data, args_task = native_fixture
    factory = build_data(args_data, args_task)

    class Item:
        def __init__(self, original):
            self.collections = {role: {source: {
                key: value.clone() if torch.is_tensor(value) else list(value)
                for key, value in windows.items()}
                for source, windows in sources.items()}
                for role, sources in original.collections.items()}

        def __len__(self):
            sources, = self.collections.values()
            windows, = sources.values()
            return len(windows['y'])

    dataset = SimpleNamespace(dataset_dict={fid: Item(item)
                              for fid, item in factory.train_dataset.dataset_dict.items()})
    original_refs = [weakref.ref(value) for item in dataset.dataset_dict.values()
                     for sources in item.collections.values() for windows in sources.values()
                     for value in windows.values() if torch.is_tensor(value)]
    initial_bytes = sum(ref().numel() * ref().element_size() for ref in original_refs)
    allocations = []
    observed = []
    real_cat = torch.cat

    def observe_cat(parts, *args, **kwargs):
        live_original = sum(ref().numel() * ref().element_size()
                            for ref in original_refs if ref() is not None)
        live_aggregates = sum(ref().numel() * ref().element_size()
                              for ref in allocations if ref() is not None)
        allocated = sum(part.numel() * part.element_size() for part in parts)
        observed.append((live_original, live_aggregates, allocated))
        result = real_cat(parts, *args, **kwargs)
        allocations.append(weakref.ref(result))
        return result

    with patch('src.data_factory.tii_sampling.torch.cat', new=observe_cat):
        prepare_projected_dataset(dataset)
    assert len(observed) == 8  # four tensor fields for each of two sources
    assert all(old + aggregate == initial_bytes for old, aggregate, _ in observed)
    assert max(old + aggregate + added for old, aggregate, added in observed) == (
        initial_bytes + max(added for _, _, added in observed))
    assert max(old + aggregate + added for old, aggregate, added in observed) < 2 * initial_bytes
    assert all(ref() is None for ref in original_refs)


def test_source_predictions_export_real_factory_inventory(native_fixture) -> None:
    root, args_data, args_task = native_fixture
    args_data.source_batch_size = 3
    metadata_path = root / 'metadata.csv'
    metadata = pd.read_csv(metadata_path)
    metadata.iloc[[8, 4, 0, 12, 9, 1, 13, 5, 10, 2, 14, 6, 11, 3, 15, 7]].to_csv(
        metadata_path, index=False)
    factory = build_data(args_data, args_task)
    resolved = analyze_config(root / 'native.yaml').runtime_config()
    model_args = SimpleNamespace(**resolved['model'])
    model_args.embedding = 'E_03_Patch'
    model_args.source_rms = factory.source_rms
    model_args.window_size, model_args.input_dim, model_args.patch_size_C = 64, 1, 1
    network = build_model(model_args, metadata=factory.get_metadata())
    task = build_task(args_task=args_task, network=network, args_data=args_data, args_model=model_args,
                      args_trainer=SimpleNamespace(**resolved['trainer']),
                      args_environment=SimpleNamespace(**resolved['environment']),
                      metadata=factory.get_metadata())
    fields = ('dataset', 'recording_id', 'group', 'role', 'file_id', 'channel',
              'window_start', 'window_end')
    for role in ('source_train', 'source_val'):
        exported = task.source_predictions(factory, 'fixture.ckpt', role=role)
        expected = [row for source in args_task.source_system_ids
                    for row in factory.window_inventory
                    if row['dataset'] == source and row['role'] == role]
        assert exported[list(fields)].to_dict('records') == expected
        assert len(exported) == 16
        assert exported.true_label.isin([0, 1]).all()


def test_source_factory_resolves_projected_adapter() -> None:
    from src.data_factory.dataset_task.adapters import resolve_dataset_adapter
    from src.data_factory.dataset_task.DG.tii_joint_dataset import TII_projected_dataset

    assert resolve_dataset_adapter("DG", "tii_joint") is TII_projected_dataset


def test_native_data_builds_complete_source_rounds_and_validation(native_fixture) -> None:
    _, args_data, args_task = native_fixture
    factory = build_data(args_data, args_task)

    # Analytic fixture energy: four equally weighted train groups/source;
    # only source 1 has the orthogonal 0.3-amplitude incremental sinusoid.
    train_amplitudes = 1.0 + 0.03 * np.arange(4)
    expected_rms = np.sqrt(((1.0 + 0.3**2) / 2 + 1.0 / 2) / 2
                           * np.mean(train_amplitudes**2))
    assert factory.source_rms == pytest.approx(expected_rms, abs=1e-7)
    assert len(factory.get_dataloader("train")) == 20
    round_batch = next(iter(factory.get_dataloader("train")))
    assert set(round_batch) == {1, 2}
    for source, batch in round_batch.items():
        assert batch["x"].shape == batch["incremental"].shape == (32, 4, 16)
        assert batch["y"].shape == batch["availability"].shape == (32,)
        assert batch["y"].dtype == torch.long
        assert set(batch["group"]) <= {0, 1, 2, 3}
        assert set(batch["role"]) == {"source_train"}
        assert (batch["availability"] == (source == 1)).all()

    validation = list(factory.get_dataloader("val"))
    assert {batch["source"] for batch in validation} == {1, 2}
    for batch in validation:
        assert batch["x"].shape == batch["incremental"].shape == (8, 4, 16)
        assert set(batch["group"]) == {4, 5, 6, 7}
        assert set(batch["role"]) == {"source_val"}
        assert set(batch["y"].tolist()) == {0, 1}
        assert torch.isfinite(batch["x"]).all()
    assert factory.get_dataloader("test") is None
    assert len(factory.window_inventory) == 32
    zero_id = [row for row in factory.window_inventory if row["file_id"] == 0]
    assert len(zero_id) == 2
    assert all(row["recording_id"] == row["group"] == row["channel"] == 0
               for row in zero_id)


def test_target_episode_uses_same_projection_and_excludes_source_groups(native_fixture) -> None:
    root, args_data, args_task = native_fixture
    factory = build_data(args_data, args_task)
    metadata, inventory = [], []
    with h5py.File(root / 'target_fixture.h5', 'w') as h5:
        for label in range(2):
            for i in range(14):
                fid = 100 + 20 * label + i
                signal = np.sin(2 * np.pi * (3 + label) * np.arange(64) / 64)
                h5.create_dataset(str(fid), data=signal.astype('float32')[:, None, None])
                metadata.append(dict(Id=fid, Name='target_fixture', Dataset_id=3, Label=label,
                                     Sample_rate=64, Channel=1, File=f'target_{fid}', Domain_id=fid))
                inventory.append(dict(Id=fid, dataset_id=3, recording_id=fid, group=fid, role='target',
                    native_rate_hz=64, effective_rate_hz=64, channel=0, input_unit='m/s^2', unit_scale=1.,
                    common_support='fully_usable', increment_support='fully_usable',
                    support_basis='tensor_fixture', support_evidence='constructed test'))
    pd.DataFrame(metadata).to_csv(root / 'target_metadata.csv', index=False)
    pd.DataFrame(inventory).to_csv(root / 'target_records.csv', index=False)
    arguments = dict(target_dataset_id=3, source_dataset_ids=[1, 2],
                     source_group_ids=[r['group'] for r in factory.window_inventory])
    collections, windows, episode = load_tii_target_data(
        args_data, root / 'target_metadata.csv', root / 'target_records.csv', **arguments)
    assert len(episode) == len(windows) == 28
    assert len(collections['support'][3]['y']) == 10
    assert len(collections['query'][3]['y']) == 18
    assert set(collections['support'][3]['group']).isdisjoint(collections['query'][3]['group'])
    assert collections['support'][3]['x'].shape[1:] == (4, 16)
    with pytest.raises(ValueError, match='source and target physical groups'):
        load_tii_target_data(args_data, root / 'target_metadata.csv', root / 'target_records.csv',
                             **dict(arguments, source_group_ids=[100]))
    with pytest.raises(ValueError, match='excluded'):
        load_tii_target_data(args_data, root / 'target_metadata.csv', root / 'target_records.csv',
                             **dict(arguments, source_dataset_ids=[1, 3]))


@pytest.mark.parametrize('embedding', ['E_01_HSE', 'E_03_Patch'])
def test_projected_baselines_share_the_source_task(native_fixture, embedding) -> None:
    root, args_data, args_task = native_fixture
    factory = build_data(args_data, args_task)
    resolved = analyze_config(root / 'native.yaml').runtime_config()
    model_args = SimpleNamespace(**resolved['model'])
    model_args.embedding = embedding
    model_args.source_rms = factory.source_rms
    model_args.window_size = 64
    model_args.input_dim = 1
    model_args.patch_size_C = 1
    network = build_model(model_args, metadata=factory.get_metadata())
    task = build_task(args_task=args_task, network=network, args_data=args_data, args_model=model_args,
                      args_trainer=SimpleNamespace(**resolved['trainer']),
                      args_environment=SimpleNamespace(**resolved['environment']),
                      metadata=factory.get_metadata())
    loss = task.joint_loss(next(iter(factory.get_dataloader('train'))))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in network.embedding.parameters())
    with patch.object(network, '_head', side_effect=AssertionError('source head accessed')):
        features = task.frozen_features(factory.train_dataset.sources[2], effective_rate_hz=16)
    assert features.shape == (8, 8)
    assert torch.isfinite(features).all()
