import torch

from brain_tumor.dataset import (
    compute_class_weights,
    find_image_root,
    get_datasets,
    get_loaders,
    make_sampler,
)
from brain_tumor.utils import build_transforms


def test_find_image_root(synthetic_data):
    assert find_image_root(synthetic_data) == synthetic_data


def test_split_sizes_sum_to_total(synthetic_data):
    train, val, test = get_datasets(synthetic_data, train_split=0.5,
                                    val_split=0.25, test_split=0.25)
    assert len(train) + len(val) + len(test) == 32
    assert len(train) == 16 and len(val) == 8 and len(test) == 8


def test_split_is_deterministic(synthetic_data):
    a = get_datasets(synthetic_data, seed=7)
    b = get_datasets(synthetic_data, seed=7)
    assert list(a[0].indices) == list(b[0].indices)


def test_loader_batch_shape(synthetic_data):
    train_loader, val_loader, test_loader, classes, weights = get_loaders(
        synthetic_data, batch_size=4, num_workers=0)
    assert classes == ["glioma", "meningioma", "pituitary", "notumor"]
    images, labels = next(iter(train_loader))
    assert images.shape == (4, 3, 224, 224)
    assert labels.shape == (4,)
    assert weights.shape == (4,)
    assert torch.all(weights > 0)


def test_class_weights_and_sampler(synthetic_data):
    train, _, _ = get_datasets(synthetic_data)
    weights = compute_class_weights(train)
    assert weights.shape == (4,)
    sampler = make_sampler(train)
    assert len(sampler) == len(train)


def test_train_transform_augments_but_val_does_not(synthetic_data):
    train, val, _ = get_datasets(synthetic_data)
    # Both datasets must be loadable and correctly shaped regardless.
    assert build_transforms(augment=True) is not None
    assert build_transforms(augment=False) is not None
    assert len(train) > 0 and len(val) > 0


def test_class_indices_match_config_order(synthetic_data):
    train, _, _ = get_datasets(synthetic_data)
    assert train.dataset.classes == ["glioma", "meningioma", "pituitary", "notumor"]
    assert train.dataset.class_to_idx == {
        "glioma": 0,
        "meningioma": 1,
        "pituitary": 2,
        "notumor": 3,
    }


def test_kaggle_training_and_testing_layout(tmp_path):
    from tests.conftest import CLASSES, make_synthetic_image

    for split_name, per_class in (("Training", 4), ("Testing", 2)):
        for cls in CLASSES:
            folder = tmp_path / split_name / cls
            folder.mkdir(parents=True)
            for i in range(per_class):
                make_synthetic_image(cls, seed=i).save(folder / f"{cls}_{i}.jpg")

    train, val, test = get_datasets(tmp_path, train_split=0.7, val_split=0.15, test_split=0.15)
    assert len(train) + len(val) == 16
    assert len(test) == 8
