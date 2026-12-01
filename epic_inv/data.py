"""One independent crack volume per file, in physical (T,X,Y) axis order."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def numeric_volume(array, name):
    if array.ndim != 3 or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric [T,X,Y] array")
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def binary_volume(array, shape, name):
    if array.shape != shape or not ((array == 0) | (array == 1)).all():
        raise ValueError(f"{name} must be a binary mask with shape {shape}")
    return array.astype(bool)


def roi_from_corners(corners, shape):
    """Per-antenna quadrilaterals, ordered around the boundary, in (t,x)."""
    nt, nx, ny = shape
    if corners.shape != (ny, 4, 2):
        raise ValueError("expected corners[Y,4,2] with zero-based (t,x) vertices")
    roi = np.zeros(shape, dtype=bool)
    for y, vertices in enumerate(corners):
        if np.isnan(vertices).all():
            continue
        if not np.isfinite(vertices).all() or (vertices < 0).any() or (vertices > [nt-1, nx-1]).any():
            raise ValueError(f"invalid ROI vertices at antenna {y}")
        pixels = [tuple(point) for point in np.rint(vertices[:, ::-1]).astype(int).tolist()]
        canvas = Image.new("L", (nx, nt))
        ImageDraw.Draw(canvas).polygon(pixels, fill=1)
        roi[:, :, y] = np.asarray(canvas, dtype=bool)
    return roi


def prepare_case(raw, state, seed):
    field = numeric_volume(raw["field"], "field").copy()
    # Subtract an independently supplied direct-wave reference, per antenna.
    reference = np.asarray(raw["direct_wave"], dtype=np.float32)
    if reference.shape != (field.shape[0], field.shape[2]) or not np.isfinite(reference).all():
        raise ValueError("direct_wave must have shape [T,Y] and contain finite values")
    field -= reference[:, None, :]
    peak = np.abs(field).max(axis=(0, 1), keepdims=True)
    field /= np.where(peak > 0, peak, 1)
    roi = (binary_volume(raw["roi"], field.shape, "roi") if "roi" in raw else
           roi_from_corners(raw["corners"], field.shape))
    if not roi.any():
        raise ValueError("a labeled crack case requires a nonempty ROI")
    base = binary_volume(raw["base_layer"], field.shape, "base_layer")
    center = {"dry": 1.0, "saturated": 81.0}[state]
    rng = np.random.default_rng(seed)
    target = np.empty_like(field)
    for mask, lo, hi in ((~base, 4.5610, 5.7476), (base, 8.5583, 11.5025)):
        target[mask] = rng.normal((hi + lo) / 2, (hi - lo) / 6, int(mask.sum()))
    target[roi] = center
    return dict(field=field, target=target, roi=roi, center=np.float32(center),
                spacing=grid_steps(raw["spacing"]))


def grid_steps(array):
    steps = np.asarray(array, dtype=np.float32)
    if steps.shape != (3,) or not np.isfinite(steps).all() or (steps <= 0).any():
        raise ValueError("spacing must contain the three positive grid steps (dt,dx,dy)")
    return steps


class CaseDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, split):
        manifest = Path(manifest)
        with manifest.open(encoding="utf-8-sig", newline="") as src:
            rows = list(csv.DictReader(src))
        self.paths = []
        seen = set()
        for row in rows:
            if row["split"] not in {"train", "val", "test"}:
                raise ValueError(f"unknown split in manifest: {row['split']}")
            path = (manifest.parent / row["path"]).resolve()
            if path in seen:
                raise ValueError(f"duplicate volume across manifest: {path}")
            seen.add(path)
            if row["split"] == split:
                self.paths.append(path)
        if not self.paths:
            raise ValueError(f"no {split} cases in {manifest}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with np.load(path, allow_pickle=False) as case:
            field = numeric_volume(case["field"], "field")
            target = numeric_volume(case["target"], "target")
            if field.shape != target.shape:
                raise ValueError(f"{path}: field and target grid differ")
            roi = binary_volume(case["roi"], field.shape, "roi")
            center = float(case["center"].item())
            if center not in (1.0, 81.0) or not roi.any():
                raise ValueError(f"{path}: invalid state or empty crack ROI")
            steps = grid_steps(case["spacing"])
        return {"field": torch.from_numpy(field[None]), "target": torch.from_numpy(target[None]),
                "roi": torch.from_numpy(roi[None]), "center": torch.tensor(center),
                "spacing": torch.from_numpy(steps)}
