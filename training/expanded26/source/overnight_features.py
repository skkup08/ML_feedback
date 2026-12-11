"""Frozen RGB input transform for NEW overnight candidates only.

Input is one MediaPipe IMAGE pose, 33 rows of normalized x/y/z/visibility,
plus the decoded image width and height. Coordinates are aspect-corrected,
shoulder-centered, and divided by torso/shoulder scale. This is NOT the old
MPED 24-D, legacy 24/79/99-D, temporal 200/204-D, or HSiPu2 680-D input.
No low confidence / missing person is relabelled BAD.
"""
from __future__ import annotations
import numpy as np

SCHEMA = "overnight26_pose12_xy24_aspect_v1"
DIMENSION = 24
LANDMARK_IDS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
UPPER = (11, 12, 13, 14, 15, 16, 23, 24)
LOWER = (11, 12, 23, 24, 25, 26, 27, 28)
ALL = LANDMARK_IDS
TORSO = (11, 12, 23, 24)
CRITICAL = {
    "treadmill_walk": LOWER, "recumbent_cycling": LOWER,
    "upright_cycling": LOWER, "elliptical_training": ALL,
    "seated_chest_press": UPPER, "pec_deck_fly": UPPER,
    "high_fly": UPPER, "machine_shoulder_press": UPPER,
    "seated_cable_row": UPPER, "machine_biceps_curl": UPPER,
    "abdominal_crunch": TORSO, "chin_up": UPPER,
    "rotary_torso": TORSO, "leg_extension": LOWER,
    "leg_curl": LOWER, "seated_leg_press": LOWER,
    "cable_crossover": UPPER, "smith_squat": LOWER,
    "mega_max_lat_pulldown": UPPER, "dip_station_dip": UPPER,
    "power_leg_press": LOWER, "power_rack_squat": LOWER,
    "sit_up": LOWER, "double_twist": TORSO,
    "hyperextension": LOWER, "flat_bench_press": UPPER,
}
VISIBILITY = 0.50


def landmark_objects_to_array(points):
    return np.asarray([[p.x, p.y, p.z, p.visibility] for p in points], dtype=np.float32)


def frame_feature(landmarks, exercise, image_width, image_height):
    a = np.asarray(landmarks, dtype=np.float32)
    if a.shape != (33, 4) or exercise not in CRITICAL:
        return None, "unsupported_landmark_shape_or_exercise"
    if not np.isfinite(a).all() or image_width <= 0 or image_height <= 0:
        return None, "nonfinite_pose_or_invalid_dimensions"
    required = CRITICAL[exercise]
    minimum = min(len(required), max(4, int(np.ceil(0.75 * len(required)))))
    if int(np.sum(a[list(required), 3] >= VISIBILITY)) < minimum:
        return None, "insufficient_visible_critical_joints"
    xy = a[list(LANDMARK_IDS), :2].copy()
    xy[:, 0] *= np.float32(image_width / image_height)
    shoulders = (xy[0] + xy[1]) * np.float32(0.5)
    hips = (xy[6] + xy[7]) * np.float32(0.5)
    torso = float(np.linalg.norm(shoulders - hips))
    width = float(np.linalg.norm(xy[0] - xy[1]))
    scale = max(torso, width)
    # These are measurement sanity filters, not correct-form angle rules.
    if scale < 0.025 or max(torso, width) > 3.0:
        return None, "degenerate_or_out_of_frame_torso"
    feature = np.ascontiguousarray(((xy - shoulders) / np.float32(scale)).reshape(-1), dtype=np.float32)
    if not np.isfinite(feature).all() or np.max(np.abs(feature)) > 15:
        return None, "numerically_implausible_pose_geometry"
    if float(np.std(feature)) < 1e-5:
        return None, "degenerate_pose"
    return feature, None


def associated_with_bbox(landmarks, bbox_xyxy_normalized, exercise):
    """Use a SOURCE annotation box if present; never invent a person box."""
    a = np.asarray(landmarks, dtype=np.float32)
    box = np.asarray(bbox_xyxy_normalized, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        return False
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return False
    ids = list(CRITICAL[exercise])
    p = a[ids]
    visible = p[:, 3] >= VISIBILITY
    if int(visible.sum()) < min(4, len(ids)):
        return False
    mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    inside = ((p[:, 0] >= max(0, x0 - mx)) & (p[:, 0] <= min(1, x1 + mx))
              & (p[:, 1] >= max(0, y0 - my)) & (p[:, 1] <= min(1, y1 + my)))
    return int((visible & inside).sum()) >= int(np.ceil(0.8 * visible.sum()))
