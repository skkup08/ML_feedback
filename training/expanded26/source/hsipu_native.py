"""HSiPu2 sit-up native CSV inference. RGB/MediaPipe input is unsupported.

Input: ten rows of seventeen opaque (ID,x,y,score) slots in source order.
No anatomical meaning is assigned to slots because author documentation and
the published numeric coordinates do not currently establish one exact mapping.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

SCHEMA = "hsipu2_opaque17_xy_rmscenter_score_mask_10frames_v1"
FEATURE_DIM = 10 * 17 * 4
LABELS = {0: "GOOD", 1: "BAD"}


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


def predict_csv(csv_path, model_path):
    payload = joblib.load(model_path)
    if payload.get("feature_schema") != SCHEMA:
        raise ValueError("Model/preprocessor schema mismatch")
    native, frame_ids = load_native_csv(csv_path)
    try:
        features, fraction = native_to_features(native)
    except ValueError as error:
        if "NO_OBSERVED_POSE" not in str(error):
            raise
        return {"prediction": "UNCERTAIN", "reason": "NO_OBSERVED_POSE", "input_mode": "HSiPu2_native_CSV_only"}
    model = payload["model"]
    p_bad = float(model.predict_proba(features[None, :])[0, list(model.classes_).index(1)])
    label = LABELS[int(p_bad >= payload["bad_probability_threshold"])]
    return {
        "prediction": label,
        "bad_model_score": p_bad,
        "score_is_calibrated_probability": False,
        "visible_point_fraction": fraction,
        "frame_ids": frame_ids,
        "input_mode": "HSiPu2_native_CSV_only",
        "rgb_adapter_supported": False,
        "exercise": "sit_up",
        "variant": "floor_mat_sit_up",
        "feature_schema": SCHEMA,
        "warning": "Dataset-specific experimental classifier; not a validated general exercise safety assessment.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("model.joblib"))
    args = parser.parse_args()
    print(json.dumps(predict_csv(args.csv, args.model), ensure_ascii=False, indent=2))
