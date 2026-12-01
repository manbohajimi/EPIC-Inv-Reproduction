"""Local windows and B-scan errors, Eqs. (38)–(41)."""

from itertools import product

import numpy as np


WINDOW = (33, 21, 5)
STRIDE = (16, 10, 2)


def local_metrics(pred, target, roi, data_range=80.0):
    if pred.ndim != 3 or target.shape != pred.shape or roi.shape != pred.shape:
        raise ValueError("metrics require aligned [T,X,Y] arrays")
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("SSIM data range must be positive and finite")
    starts = [range(0, n - w + 1, s) for n, w, s in zip(pred.shape, WINDOW, STRIDE)]
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    scores = []
    for origin in product(*starts):
        idx = tuple(slice(i, i + w) for i, w in zip(origin, WINDOW))
        if np.count_nonzero(roi[idx]) < 0.05 * np.prod(WINDOW):
            continue
        p, q = pred[idx].astype(np.float64), target[idx].astype(np.float64)
        mp, mq = p.mean(), q.mean()
        dp, dq = p - mp, q - mq
        cov = np.mean(dp * dq)
        ssim = ((2 * mp * mq + c1) * (2 * cov + c2) /
                ((mp**2 + mq**2 + c1) * (np.mean(dp**2) + np.mean(dq**2) + c2)))
        scores.append((np.sqrt(np.mean((p - q)**2)), ssim))
    if not scores:
        raise ValueError("no complete 33x21x5 window meets the 5% ROI threshold")
    rmse, ssim = np.mean(scores, axis=0)
    return {"LRMSE": float(rmse), "LSSIM": float(ssim), "windows": len(scores)}


def difference_heatmap(pred, target, roi, y=None):
    """A local absolute error map with its original T,X offset and antenna index."""
    if y is None:
        y = int(np.argmax(roi.sum(axis=(0, 1))))
    if not 0 <= y < roi.shape[2] or not roi[:, :, y].any():
        raise ValueError("selected B-scan contains no ROI")
    ti, xi = np.nonzero(roi[:, :, y])
    crop = (slice(ti.min(), ti.max() + 1), slice(xi.min(), xi.max() + 1), y)
    return np.abs(pred[crop] - target[crop]), (int(ti.min()), int(xi.min()), y)
