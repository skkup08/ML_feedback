"""Local side-view lat pulldown feedback for one visible error: trunk over-lean."""
import argparse
import json
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
LIMIT = 40.0
CLEAR = 32.0
MIN_SECONDS = 0.25
JOINT_PAIRS = ((11, 23), (12, 24))


def trunk_measurement(landmarks, width, height, facing):
    valid = [pair for pair in JOINT_PAIRS if all(
        0 <= landmarks[i].x <= 1 and 0 <= landmarks[i].y <= 1
        and landmarks[i].visibility >= .60 for i in pair)]
    if not valid:
        return None
    shoulder, hip = max(valid, key=lambda pair: min(landmarks[i].visibility for i in pair))
    top, base = landmarks[shoulder], landmarks[hip]
    dx, dy = (top.x - base.x) * width, (base.y - top.y) * height
    if dy <= 0 or math.hypot(dx, dy) < height * .045:
        return None
    # Facing left means screen-right tilt is rearward. The camera profile is set by the caller.
    lean = math.degrees(math.atan2(dx * (1 if facing == 'left' else -1), dy))
    return round(lean, 1), [[round(p.x, 5), round(p.y, 5)] for p in (top, base)]


def classify(samples, step):
    segments = []
    active = []
    for row in [*samples, {'t': None, 'lean': None}]:
        high = row['lean'] is not None and row['lean'] >= LIMIT
        if high:
            active.append(row)
            continue
        if len(active) >= 4 and active[-1]['t'] - active[0]['t'] >= MIN_SECONDS:
            peak = max(active, key=lambda item: item['lean'])
            segments.append({'start': active[0]['t'], 'end': active[-1]['t'], 'peakTime': peak['t'],
                             'peakAngle': peak['lean'], 'reasonCode': 'TRUNK_REARWARD_LEAN',
                             'reason': '바를 당기는 시범에서 어깨가 골반보다 뒤에 있어 몸통이 크게 기울었어요.',
                             'cue': '상체가 과하게 뒤로 젖혀지지 않게 몸통 각도를 유지하며 당겨보세요.'})
        active = []
    valid = [row['lean'] for row in samples if row['lean'] is not None]
    coverage = len(valid)/len(samples) if samples else 0
    clear = bool(valid) and coverage >= .8 and float(np.quantile(valid, .9)) <= CLEAR and max(valid) < LIMIT
    grade = 'BAD' if segments else ('GOOD' if clear else 'UNCERTAIN')
    return {'grade': grade, 'segments': segments, 'coverage': round(coverage, 3),
            'peakAngle': max(valid) if valid else None, 'sampleInterval': step, 'limit': LIMIT}


def analyze(file, facing):
    settings = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/pose_landmarker_full.task')),
        num_poses=2, min_pose_detection_confidence=.5, min_pose_presence_confidence=.5)
    cap = cv2.VideoCapture(str(file))
    samples = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps:
            raise ValueError(f'Cannot decode {file}')
        stride = max(1, round(fps/15))
        index = 0
        with mp.tasks.vision.PoseLandmarker.create_from_options(settings) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % stride == 0:
                    h, w = frame.shape[:2]
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    people = tracker.detect(image).pose_landmarks
                    result = trunk_measurement(people[0], w, h, facing) if len(people) == 1 else None
                    samples.append({'t': round(index/fps, 3), 'lean': result[0] if result else None,
                                    'line': result[1] if result else []})
                index += 1
    finally:
        cap.release()
    return classify(samples, stride/fps) | {'samples': samples}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('video', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--facing', choices=('left','right'), required=True)
    args = cli.parse_args()
    result = analyze(args.video, args.facing)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(',',':')), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'}, ensure_ascii=False))
