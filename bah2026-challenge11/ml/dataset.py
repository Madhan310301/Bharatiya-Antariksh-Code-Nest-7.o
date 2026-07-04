"""SAROpticalPairDataset with SAR-specific augmentations and mixup support."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from loguru import logger

try:
    import rasterio

    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

# ImageNet mean/std for Optical (Sentinel-2 RGB)
OPTICAL_MEAN = [0.485, 0.456, 0.406]
OPTICAL_STD = [0.229, 0.224, 0.225]

# SAR normalization (post log1p transform)
SAR_MEAN = [0.0]
SAR_STD = [1.0]

IMAGE_SIZE = 224


# ---------------------------------------------------------------------------
# SAR-specific augmentations
# ---------------------------------------------------------------------------


class SpeckleNoise:
    """Multiplicative speckle noise for SAR images.

    Adds Rayleigh/Gamma-distributed multiplicative noise that mimics SAR
    speckle patterns.

    Args:
        sigma: Standard deviation of the noise (default 0.1).
        p:     Probability of applying this transform (default 0.5).
    """

    def __init__(self, sigma: float = 0.1, p: float = 0.5) -> None:
        self.sigma = sigma
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply speckle noise to a SAR tensor.

        Args:
            x: Float tensor of any shape.

        Returns:
            Noise-augmented tensor of the same shape.
        """
        if random.random() > self.p:
            return x
        noise = torch.randn_like(x) * self.sigma
        return x * (1.0 + noise)


class SARNormalize(transforms.Normalize):
    """Convenience wrapper — normalise after log1p is already applied."""

    pass


def _build_sar_transforms(augment: bool = True) -> transforms.Compose:
    """Build SAR-specific transform pipeline including speckle noise.

    Args:
        augment: Whether to apply augmentations (only during training).

    Returns:
        A composed transform pipeline.
    """
    ops: list = []
    if augment:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            SpeckleNoise(sigma=0.1, p=0.5),
        ]
    ops += [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Normalize(mean=SAR_MEAN, std=SAR_STD),
    ]
    return transforms.Compose(ops)


def _build_optical_transforms(augment: bool = True) -> transforms.Compose:
    """Build Optical-specific transform pipeline.

    Args:
        augment: Whether to apply augmentations.

    Returns:
        A composed transform pipeline.
    """
    ops: list = []
    if augment:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    ops += [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Normalize(mean=OPTICAL_MEAN, std=OPTICAL_STD),
    ]
    return transforms.Compose(ops)


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------


def _load_sar_image(path: str) -> torch.Tensor:
    """Load a single-channel SAR image and normalize appropriately.

    Supports both decibel (dB, can contain negative values) and linear amplitude formats.

    Args:
        path: Filesystem path to the SAR image (.tif or .png).

    Returns:
        Float32 tensor of shape (1, H, W).
    """
    path_lower = path.lower()
    if HAS_RASTERIO and path_lower.endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
    else:
        from PIL import Image
        arr = np.array(Image.open(path).convert("L"), dtype=np.float32)

    # Dynamic format check: if negative values exist, it is in dB scale.
    if np.any(arr < 0):
        # Already log-scaled (decibel). Do not apply log1p or clip at 0.
        pass
    else:
        # Linear amplitude. Apply log1p to compress dynamic range.
        arr = np.log1p(np.clip(arr, 0, None))

    return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)


def _load_optical_image(path: str) -> torch.Tensor:
    """Load a 3-channel Optical image.

    Args:
        path: Filesystem path to the Optical image (.tif or .png).

    Returns:
        Float32 tensor of shape (3, H, W) in [0, 1] range.
    """
    path_lower = path.lower()
    if HAS_RASTERIO and path_lower.endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            arr = src.read([1, 2, 3]).astype(np.float32)
            arr = np.clip(arr / 10000.0, 0, 1)
    else:
        from PIL import Image

        img = Image.open(path).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)

    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SAROpticalPairDataset(Dataset):
    """PyTorch Dataset for paired SAR (Sentinel-1) and Optical (Sentinel-2) images.

    Expected directory layout::

        root_dir/
          s1/   <- SAR .tif files, named <pair_id>_s1.tif
          s2/   <- Optical .tif files, named <pair_id>_s2.tif

    Args:
        root_dir:  Path to the dataset root.
        split:     One of ``"train"``, ``"val"``, or ``"test"``.
        transform: Optional callable applied to the full sample dict after
                   per-modality augmentations.
    """

    SPLITS = ("train", "val", "test")
    SPLIT_RATIOS = (0.8, 0.1, 0.1)

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> None:
        if split not in self.SPLITS:
            raise ValueError(f"split must be one of {self.SPLITS}, got {split!r}")

        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform

        augment = split == "train"
        self.sar_transform = _build_sar_transforms(augment=augment)
        self.optical_transform = _build_optical_transforms(augment=augment)

        self.pair_ids = self._discover_pairs()
        logger.info(
            f"SAROpticalPairDataset [{split}]: {len(self.pair_ids)} pairs "
            f"from {self.root_dir}"
        )

    def _discover_pairs(self) -> list[str]:
        """Discover and split pair IDs deterministically, checking both directories.

        Supports two directory layouts:
          - **Flat**: ``root/s1/*.png`` and ``root/s2/*.png`` (Summer-compatible)
          - **Per-ROI**: ``root/s1_<roi>/*.png`` and ``root/s2_<roi>/*.png`` (SEN1-2 native)

        Auto-detects which layout is present. If flat ``s1/`` exists with files,
        uses flat mode. Otherwise falls back to scanning per-ROI ``s1_*/s2_*``
        subfolders.
        """
        s1_dir = self.root_dir / "s1"
        s2_dir = self.root_dir / "s2"

        # --- Auto-detect layout ---
        has_flat_s1 = False
        if s1_dir.exists():
            with os.scandir(s1_dir) as it:
                for entry in it:
                    if entry.is_file() and entry.name.endswith((".png", ".tif")):
                        has_flat_s1 = True
                        break

        has_flat_s2 = False
        if s2_dir.exists():
            with os.scandir(s2_dir) as it:
                for entry in it:
                    if entry.is_file() and entry.name.endswith((".png", ".tif")):
                        has_flat_s2 = True
                        break

        if has_flat_s1 and has_flat_s2:
            # Flat layout (Summer-compatible)
            self._layout = "flat"
            return self._discover_flat(s1_dir, s2_dir)
        else:
            # Per-ROI layout (SEN1-2 native)
            self._layout = "per_roi"
            return self._discover_per_roi()

    def _discover_flat(self, s1_dir: Path, s2_dir: Path) -> list[str]:
        """Discover pairs in flat s1/ and s2/ directories using fast in-memory matching."""
        # Collect s1 files
        s1_stems = set()
        with os.scandir(s1_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.endswith((".png", ".tif")):
                    s1_stems.add(entry.name.rsplit(".", 1)[0])

        # Collect s2 files
        s2_stems = set()
        with os.scandir(s2_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.endswith((".png", ".tif")):
                    s2_stems.add(entry.name.rsplit(".", 1)[0])

        # Match in-memory: find matching optical files
        all_ids = []
        for s1_stem in sorted(s1_stems):
            opt_stem = s1_stem.replace("_s1_", "_s2_")
            if opt_stem in s2_stems:
                all_ids.append(s1_stem)

        logger.info(f"Verified dataset (flat): {len(s1_stems)} SAR candidates -> {len(all_ids)} matched pairs found in both s1 and s2.")
        return self._split_ids(all_ids)

    def _discover_per_roi(self) -> list[str]:
        """Discover pairs from per-ROI s1_*/s2_* subdirectories."""
        # Build filename->path lookup for both modalities
        self._sar_path_map: dict[str, Path] = {}
        self._opt_path_map: dict[str, Path] = {}

        for subdir in sorted(self.root_dir.iterdir()):
            if not subdir.is_dir():
                continue
            name = subdir.name
            if name.startswith("s1_"):
                for f in subdir.glob("*.png"):
                    self._sar_path_map[f.stem] = f
            elif name.startswith("s2_"):
                for f in subdir.glob("*.png"):
                    self._opt_path_map[f.stem] = f

        # Match pairs: for each SAR file, check if there's a corresponding Optical file
        all_ids = []
        for sar_stem in sorted(self._sar_path_map.keys()):
            opt_stem = sar_stem.replace("_s1_", "_s2_")
            if opt_stem in self._opt_path_map:
                all_ids.append(sar_stem)

        logger.info(
            f"Verified dataset (per-ROI): {len(self._sar_path_map)} SAR candidates "
            f"-> {len(all_ids)} matched pairs found."
        )
        return self._split_ids(all_ids)

    def _split_ids(self, all_ids: list[str]) -> list[str]:
        """Deterministically split IDs into train/val/test."""
        n = len(all_ids)
        n_train = int(n * self.SPLIT_RATIOS[0])
        n_val = int(n * self.SPLIT_RATIOS[1])

        if self.split == "train":
            return all_ids[:n_train]
        elif self.split == "val":
            return all_ids[n_train : n_train + n_val]
        else:
            return all_ids[n_train + n_val :]

    def _sar_path(self, pair_id: str) -> Path:
        sar_id = pair_id.replace("_s2_", "_s1_")
        # Per-ROI mode: use the pre-built lookup
        if self._layout == "per_roi" and hasattr(self, "_sar_path_map"):
            if sar_id in self._sar_path_map:
                return self._sar_path_map[sar_id]
        # Flat mode: search in s1/
        for ext in ("_s1.tif", ".tif", "_s1.png", ".png", ""):
            p = self.root_dir / "s1" / f"{sar_id}{ext}"
            if p.exists() and p.is_file():
                return p
        return self.root_dir / "s1" / f"{sar_id}_s1.tif"

    def _optical_path(self, pair_id: str) -> Path:
        opt_id = pair_id.replace("_s1_", "_s2_")
        # Per-ROI mode: use the pre-built lookup
        if self._layout == "per_roi" and hasattr(self, "_opt_path_map"):
            if opt_id in self._opt_path_map:
                return self._opt_path_map[opt_id]
        # Flat mode: search in s2/
        for ext in ("_s2.tif", ".tif", "_s2.png", ".png", ""):
            p = self.root_dir / "s2" / f"{opt_id}{ext}"
            if p.exists() and p.is_file():
                return p
        return self.root_dir / "s2" / f"{opt_id}_s2.tif"

    def __len__(self) -> int:
        return len(self.pair_ids)

    def __getitem__(self, idx: int) -> dict:
        """Return a sample dict with SAR tensor, Optical tensor, and pair_id.

        Args:
            idx: Sample index.

        Returns:
            Dict with keys ``"sar"`` (1, H, W), ``"optical"`` (3, H, W),
            ``"pair_id"`` (str).
        """
        pair_id = self.pair_ids[idx]

        sar_tensor = _load_sar_image(str(self._sar_path(pair_id)))
        optical_tensor = _load_optical_image(str(self._optical_path(pair_id)))

        sar_tensor = self.sar_transform(sar_tensor)
        optical_tensor = self.optical_transform(optical_tensor)

        sample = {
            "sar": sar_tensor,
            "optical": optical_tensor,
            "pair_id": pair_id,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


# ---------------------------------------------------------------------------
# Mixup collator
# ---------------------------------------------------------------------------


class MixupCollator:
    """Collate function that applies mixup augmentation to optical images.

    Mixup blends each optical image with a random other image in the batch,
    using a Beta(alpha, alpha) mixing coefficient.  SAR images and pair_ids
    are left unchanged.

    Args:
        alpha: Beta distribution parameter (default 0.2).  Set to 0 to
               disable mixup.
    """

    def __init__(self, alpha: float = 0.2) -> None:
        self.alpha = alpha

    def __call__(self, batch: list[dict]) -> dict:
        """Collate and apply mixup to optical images.

        Args:
            batch: List of sample dicts from the Dataset.

        Returns:
            Batched dict with mixed optical images.
        """
        collated = torch.utils.data.dataloader.default_collate(batch)

        if self.alpha <= 0:
            return collated

        optical = collated["optical"]  # (B, 3, H, W)
        B = optical.size(0)
        lam = float(np.random.beta(self.alpha, self.alpha))

        perm = torch.randperm(B)
        collated["optical"] = lam * optical + (1.0 - lam) * optical[perm]

        return collated


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------


def create_dataloaders(
    root_dir: str | Path,
    batch_size: int = 64,
    num_workers: int = 4,
    mixup_alpha: float = 0.2,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, and test DataLoaders for SEN1-2.

    Args:
        root_dir:     Path to dataset root (must contain s1/ and s2/).
        batch_size:   Mini-batch size.
        num_workers:  Parallel data-loading workers.
        mixup_alpha:  Mixup alpha for optical images during training (0 = off).

    Returns:
        A (train_loader, val_loader, test_loader) tuple.
    """
    root_dir = Path(root_dir)

    train_ds = SAROpticalPairDataset(root_dir, split="train")
    val_ds = SAROpticalPairDataset(root_dir, split="val")
    test_ds = SAROpticalPairDataset(root_dir, split="test")

    train_collate = MixupCollator(alpha=mixup_alpha) if mixup_alpha > 0 else None

    def _loader(
        ds: Dataset,
        shuffle: bool,
        collate_fn: Optional[Callable] = None,
    ) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=shuffle,
            persistent_workers=num_workers > 0,
            collate_fn=collate_fn,
        )

    return (
        _loader(train_ds, shuffle=True, collate_fn=train_collate),
        _loader(val_ds, shuffle=False),
        _loader(test_ds, shuffle=False),
    )
