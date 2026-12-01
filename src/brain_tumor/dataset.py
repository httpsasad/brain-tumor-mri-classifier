"""Dataset loading: ImageFolder + train/val/test split + class weights.

Expected layout (Kaggle dataset, or the synthetic generator):

    <data_dir>/
        glioma/*.jpg
        meningioma/*.jpg
        pituitary/*.jpg
        notumor/*.jpg

The Kaggle download has ``Training/<class>/`` and ``Testing/<class>/``
sub-folders; :func:`find_split_roots` detects both automatically.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision.datasets import ImageFolder

from .config import CLASSES
from .utils import build_transforms


class OrderedImageFolder(ImageFolder):
    """ImageFolder that preserves :data:`CLASSES` index order instead of sorting.

    Standard ``ImageFolder`` sorts folder names alphabetically, which swaps
    ``notumor`` (2) and ``pituitary`` (3) relative to ``CLASSES``.
    """

    def find_classes(self, directory: str | Path) -> tuple[list[str], dict[str, int]]:
        dirs = sorted(p.name for p in Path(directory).iterdir() if p.is_dir())
        if dirs != sorted(CLASSES):
            raise ValueError(f"Expected classes {CLASSES}, found {dirs}")
        classes = list(CLASSES)
        return classes, {cls: idx for idx, cls in enumerate(classes)}


def _has_class_dirs(path: Path) -> bool:
    if not path.is_dir():
        return False
    names = {p.name for p in path.iterdir() if p.is_dir()}
    return set(CLASSES).issubset(names)


def find_image_root(data_dir: str | Path) -> Path:
    """Resolve the folder that directly contains the class sub-folders."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {root}")
    if _has_class_dirs(root):
        return root
    for sub in ("Training", "training", "train"):
        candidate = root / sub
        if _has_class_dirs(candidate):
            return candidate
    raise FileNotFoundError(
        f"No class folders {CLASSES} found under {root} "
        "(expected <root>/<class>/*.jpg, or <root>/Training/<class>/*.jpg)"
    )


def find_split_roots(data_dir: str | Path) -> tuple[Path, Path | None]:
    """Return ``(train_root, test_root)``; ``test_root`` is None for flat layouts."""
    train_root = find_image_root(data_dir)
    root = Path(data_dir)
    if train_root != root:
        for sub in ("Testing", "testing", "test"):
            candidate = root / sub
            if _has_class_dirs(candidate):
                return train_root, candidate
    return train_root, None


def _stratified_split_indices(
    targets: list[int],
    ratios: tuple[float, ...],
    seed: int,
) -> list[list[int]]:
    """Deterministically split dataset indices per class according to ratios."""
    gen = torch.Generator().manual_seed(seed)
    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(targets):
        by_class.setdefault(label, []).append(idx)

    splits: list[list[int]] = [[] for _ in ratios]
    for label in sorted(by_class):
        cls_indices = by_class[label]
        perm = torch.randperm(len(cls_indices), generator=gen).tolist()
        shuffled = [cls_indices[p] for p in perm]
        offset = 0
        for i, ratio in enumerate(ratios[:-1]):
            count = round(len(shuffled) * ratio)
            splits[i].extend(shuffled[offset:offset + count])
            offset += count
        splits[-1].extend(shuffled[offset:])
    return splits


def get_datasets(
    data_dir: str | Path,
    image_size: int = 224,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    letterbox: bool = True,
    horizontal_flip: bool = True,
):
    """Return (train, val, test) datasets with a fixed stratified split."""
    if abs(train_split + val_split + test_split - 1.0) > 1e-6:
        raise ValueError("train/val/test splits must sum to 1.0")
    train_root, test_root = find_split_roots(data_dir)
    eval_transform = build_transforms(
        image_size, augment=False, letterbox=letterbox, horizontal_flip=False
    )
    train_transform = build_transforms(
        image_size, augment=True, letterbox=letterbox, horizontal_flip=horizontal_flip
    )

    full = OrderedImageFolder(root=train_root, transform=eval_transform)
    train_full = OrderedImageFolder(root=train_root, transform=train_transform)

    if test_root is not None:
        tv_total = train_split + val_split
        train_idx, val_idx = _stratified_split_indices(
            full.targets, (train_split / tv_total, val_split / tv_total), seed
        )
        train_ds = Subset(train_full, train_idx)
        val_ds = Subset(full, val_idx)
        test_ds = OrderedImageFolder(root=test_root, transform=eval_transform)
        return train_ds, val_ds, test_ds

    # Split indices once, then give train its own ImageFolder instance
    # (with augmentation) so val/test are never augmented. Subsets of a
    # single ImageFolder would share one transform object.
    train_idx, val_idx, test_idx = _stratified_split_indices(
        full.targets, (train_split, val_split, test_split), seed
    )
    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(full, val_idx)
    test_ds = Subset(full, test_idx)
    return train_ds, val_ds, test_ds


def compute_class_weights(dataset) -> torch.Tensor:
    """Inverse-frequency weights, one per class index."""
    indices = dataset.indices if isinstance(dataset, Subset) else range(len(dataset))
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    labels = [base.targets[i] for i in indices]
    counts = Counter(labels)
    n_classes = len(base.classes)
    total = sum(counts.values())
    weights = [total / (n_classes * counts.get(i, 1)) for i in range(n_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def make_sampler(dataset, seed: int | None = None) -> WeightedRandomSampler:
    """Weighted sampler so minority classes are seen equally often."""
    indices = dataset.indices if isinstance(dataset, Subset) else range(len(dataset))
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    labels = [base.targets[i] for i in indices]
    counts = Counter(labels)
    sample_weights = [1.0 / counts[label] for label in labels]
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights),
        replacement=True, generator=generator,
    )


def get_loaders(
    data_dir: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    use_weighted_sampler: bool = True,
    letterbox: bool = True,
    horizontal_flip: bool = True,
):
    """Return (train_loader, val_loader, test_loader, classes, class_weights)."""
    train_ds, val_ds, test_ds = get_datasets(
        data_dir, image_size, train_split, val_split, test_split, seed,
        letterbox=letterbox, horizontal_flip=horizontal_flip,
    )
    class_weights = compute_class_weights(train_ds)
    persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=not use_weighted_sampler,
        sampler=make_sampler(train_ds, seed=seed) if use_weighted_sampler else None,
        num_workers=num_workers, persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, persistent_workers=persistent,
    )
    return train_loader, val_loader, test_loader, list(CLASSES), class_weights
