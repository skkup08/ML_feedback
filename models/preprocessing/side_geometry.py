"""Five-feature input from the original November 25 round-two experiment."""

import numpy as np

UPPER_SIDES = ((11, 13, 15, 23), (12, 14, 16, 24))


def side_geometry(a, width, height):
    """Choose a visible side; use torso direction and scale-normalized distances."""
    side = max(UPPER_SIDES, key=lambda ids: a[list(ids), 3].min())
    pts = a[list((*side, 0))]
    # The nose is used to infer whether the subject faces left or right.
    if not np.isfinite(pts).all() or pts[:, 3].min() < .5:
        return None
    if np.any((pts[:, :2] < 0) | (pts[:, :2] > 1)):
        return None
    shoulder, elbow, wrist, hip, nose = pts[:, :2] * np.array([width / height, 1])
    torso = shoulder - hip
    scale = np.linalg.norm(torso)
    arm, forearm = elbow - shoulder, wrist - elbow
    lengths = np.linalg.norm(arm) * np.linalg.norm(forearm)
    if scale < .025 or lengths < .0001 or abs(nose[0]-shoulder[0]) < .03 * scale:
        return None
    facing = np.sign(nose[0]-shoulder[0])
    return [facing * torso[0] / scale, np.dot(arm, forearm) / lengths,
            facing * (wrist[0] - nose[0]) / scale,
            (wrist[1] - shoulder[1]) / scale,
            facing * (elbow[0] - shoulder[0]) / scale]
