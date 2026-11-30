"""Shared training/inference transform for MPED supervised candidate models.

Input: MediaPipe image-normalized pose_landmarks, shape (33,4), x,y,z,visibility.
The 24-D transform intentionally matches the recovered original frame geometry.
It is a new supervised classifier input, not the old 79-D video aggregation.
"""
import numpy as np

SCHEMA='mped_supervised_pose12_xy24_v1'
LANDMARK_IDS=(11,12,13,14,15,16,23,24,25,26,27,28)
EXERCISE_CRITICAL={
 'flat_bench_press':(11,12,13,14,15,16,23,24),
 'power_rack_squat':(11,12,23,24,25,26,27,28),
}

def frame_feature(landmarks,exercise):
    a=np.asarray(landmarks,dtype=np.float32)
    if a.shape!=(33,4):return None,'wrong_landmark_shape'
    if exercise not in EXERCISE_CRITICAL:return None,'unsupported_exercise'
    if not np.isfinite(a).all():return None,'nonfinite_landmarks'
    ids=EXERCISE_CRITICAL[exercise]
    if np.sum(a[list(ids),3]>.25)<6:return None,'insufficient_visible_critical_joints'
    xy=a[list(LANDMARK_IDS),:2]
    shoulder=(xy[0]+xy[1])/2
    hips=(xy[6]+xy[7])/2
    scale=max(float(np.linalg.norm(shoulder-hips)),float(np.linalg.norm(xy[0]-xy[1])),.08)
    feature=((xy-shoulder)/scale).flatten().astype(np.float32)
    if not np.isfinite(feature).all() or np.all(np.abs(feature)<1e-10):return None,'degenerate_pose'
    return feature,None

def landmark_objects_to_array(points):
    return np.asarray([[p.x,p.y,p.z,p.visibility] for p in points],dtype=np.float32)
