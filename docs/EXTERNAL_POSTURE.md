# 오류별 교정 TFLite 실행

통합 패키지의 스쿼트, 플랫 벤치프레스, 데드리프트, 오버헤드 프레스, 바이셉 컬 자세 분류기를 실행합니다. 각 모델은 자기 입력 특징과 출력 라벨을 사용합니다.

1. [Exercise_9_TFLite.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-778a6588e0d48191b787ca49d592eb87_1f7d36b5a4cc8191990e6ebea53bbcb6&account_id=personal)을 로컬에 저장합니다.
2. Python 환경에서 `python -m pip install numpy ai-edge-litert`를 실행합니다.
3. 모델과 같은 이름의 `*_labels.json`에 맞춰 숫자 특징을 JSON 배열이나 이름별 객체로 저장합니다.

```sh
python app/external_posture.py --bundle Exercise_9_TFLite.zip --exercise squat --features squat_frame.json
```

| 운동 ID | 입력 |
|---|---|
| `squat`, `benchpress`, `deadlift` | 한 프레임의 MediaPipe 정규화 관절 33점. 각 점은 x, y, z, visibility 순서입니다. |
| `overhead_press` | 완료한 반복 1회의 팔꿈치·어깨 각도별 최솟값, 최댓값, 평균, 표준편차, 범위 10개입니다. 원본 반복 분할과 특징 추출 방식에 맞춥니다. |
| `bicep_curl` | 한 프레임에서 원본 방식으로 좌표를 정리한 MediaPipe 관절 9점 × 4입니다. 저장 모델에 스케일링을 반영했으므로 별도로 스케일링하지 않습니다. |

결과의 `status`가 BAD이면 `feedback_ko`를 교정 문구로 표시할 수 있습니다. 이 실행기는 특징 JSON을 받습니다. 브라우저 데모의 랫풀다운 영상 분석은 기존 실행 경로를 사용합니다.

공개 영상 테스트에서 스쿼트·플랫 벤치프레스·데드리프트의 정상 시범 148프레임 중 145프레임이 BAD로 분류됐습니다. 센터 영상에서 검증하기 전에는 교정 문구를 실사용 기본값으로 연결하지 않습니다.

원본 모델과 특징 추출 코드: [PSLeon24](https://github.com/PSLeon24/AI_Exercise_Pose_Feedback), [오버헤드 프레스](https://github.com/sebastjanbas/machine-vision-exercise-monitoring), [바이셉 컬](https://github.com/NgoQuocBao1010/Exercise-Correction).
