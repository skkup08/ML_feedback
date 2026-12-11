"""Versioned head-inclusive pose input for the reviewed chin-up example.

Same body normalization as the24D source pipeline, with nose, inner eye
landmarks and ears appended. Visibility filtering is numeric input checking,
not a rule-generated BAD label. This does not convert chin-up into pull-up.
"""
import numpy as np
from . import overnight_features as body

SCHEMA = "expanded26_pose17_xy34_aspect_v1"
DIMENSION = 34
CRITICAL = {"chin_up": body.CRITICAL["chin_up"]}
HEAD_IDS = (0, 2, 5, 7, 8)
landmark_objects_to_array = body.landmark_objects_to_array
associated_with_bbox = body.associated_with_bbox


def frame_feature(points, exercise, width, height):
    if exercise != "chin_up":
        return None, "head_schema_only_reviewed_for_chin_up"
    values, reason = body.frame_feature(points, exercise, width, height)
    if values is None:
        return None, reason
    a = np.asarray(points, np.float32)
    if np.count_nonzero(a[list(HEAD_IDS), 3] >= 0.5) < 2:
        return None, "insufficient_visible_head_landmarks"
    xy = a[:, :2].copy()
    xy[:, 0] *= float(width) / float(height)
    center = (xy[11] + xy[12]) * 0.5
    hips = (xy[23] + xy[24]) * 0.5
    scale = max(float(np.linalg.norm(center - hips)), float(np.linalg.norm(xy[11] - xy[12])))
    head = ((xy[list(HEAD_IDS)] - center) / scale).reshape(-1)
    result = np.concatenate((values, head)).astype(np.float32)
    if not np.isfinite(result).all():
        return None, "nonfinite_head_feature"
    return result, None
