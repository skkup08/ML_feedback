"""Exact HSiPu2 native680D feature functions; no model deserialization.

Only genuine ten-frame source CSVs with the original opaque17-slot ordering.
MediaPipe, COCO17 and arbitrary RGB landmark replacement are unsupported.
"""
import csv
import numpy as np


SCHEMA = "hsipu2_opaque17_xy_rmscenter_score_mask_10frames_v1"

FEATURE_DIM = 10 * 17 * 4

def load_native_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) != 11 or any(len(row) != 69 for row in rows):
        raise ValueError("Expected header plus10 rows, each with index+68 numeric columns")
    raw = np.asarray([[float(value) for value in row[1:]] for row in rows[1:]], dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite native pose values")
    if not np.array_equal(raw[:, 0::4], np.tile(np.arange(17), (10, 1))):
        raise ValueError("Native slot IDs must be0..16 in original order")
    return raw.reshape(10, 17, 4), [row[0] for row in rows[1:]]

def native_to_features(native):
    """Return fixed680D feature and visible-point fraction, without learning.

    Invalid observations (score<=0) get zero coordinates plus explicit mask0.
    Each frame is centered on the mean of visible points, then divided by their
    RMS distance from that center, floored at0.05 in normalized image units.
    Source confidence is retained without probability clipping (some exceed1).
    Final order is time,opaque slot,(centered_x,centered_y,score,visible_mask).
    """
    a = np.asarray(native, dtype=np.float64)
    if a.shape == (10, 68):
        a = a.reshape(10, 17, 4)
    if a.shape != (10, 17, 4) or not np.isfinite(a).all():
        raise ValueError("Expected finite native shape(10,17,4) or(10,68)")
    if not np.array_equal(a[:, :, 0], np.tile(np.arange(17), (10, 1))):
        raise ValueError("Slot ID mismatch; RGB,COCO17 andMediaPipe are unsupported")
    xy = a[:, :, 1:3].copy()
    confidence = a[:, :, 3].copy()
    visible = confidence > 0
    if not visible.any():
        raise ValueError("NO_OBSERVED_POSE: entire window lacks detected landmarks")
    output = np.zeros((10, 17, 4), dtype=np.float64)
    for frame in range(10):
        valid = visible[frame]
        if not valid.any():
            continue
        points = xy[frame, valid]
        centered = points - points.mean(axis=0)
        scale = max(float(np.sqrt(np.mean(np.sum(centered * centered, axis=1)))), 0.05)
        output[frame, valid, :2] = centered / scale
        output[frame, valid, 2] = confidence[frame, valid]
        output[frame, valid, 3] = 1.0
    return output.astype(np.float32).reshape(FEATURE_DIM), float(visible.mean())
