# 랫풀다운 자세 피드백 · 11월 26일 시연본

첨부 ZIP의 자세 분석과 피드백 화면을 바탕으로 만든 공개판입니다. 사용자가 같은 영상과 분석 JSON을 선택하면 `GOOD`, `BAD`, `UNCERTAIN` 결과와 BAD 구간의 시각, 몸통 보조선, 측정 이유, 교정 문장을 표시합니다. 구간 버튼으로 영상의 시작 시각을 찾아갈 수 있고 한국어 음성 안내를 선택할 수 있습니다.

대상은 한 사람이 측면 또는 비스듬한 측면에서 수행하는 랫풀다운입니다. 화면에서 어깨와 골반을 연결한 몸통선의 뒤 기울기를 계산해, **40° 이상이 0.25초 이상** 유지된 구간을 시범 기준으로 표시합니다. 각도와 시간은 첨부본의 규칙입니다. 이 화면의 `GOOD`은 이 기준에서 큰 뒤 기울기가 관찰되지 않은 경우이며, 관절이 충분히 보이지 않거나 기준에 가까우면 `UNCERTAIN`을 표시합니다. [26종 학습·검증 현황](../docs/RESULTS.md)

## 영상과 결과 열기

1. Python 3.12 환경에서 `app` 폴더로 이동하고 `python -m pip install -r requirements.txt`를 실행합니다.
2. MediaPipe Full 포즈 모델을 받아 `models/pose_landmarker_full.task`에 둡니다. [공식 모델 파일](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)
3. 측면 랫풀다운 영상의 사람이 화면 왼쪽을 보고 있으면 아래처럼 분석합니다. 오른쪽을 보고 있으면 `--facing right`를 지정합니다.

```bash
python posture_analyze.py video.mp4 result.json --facing left
python -m http.server 8000 --bind 127.0.0.1
```

[로컬 피드백 화면](http://127.0.0.1:8000/)에서 같은 `video.mp4`와 `result.json`을 열면 됩니다. 화면은 선택한 파일을 브라우저에서 읽습니다. 공개 저장소에는 랫풀다운 자세 분석 코드와 파일 열기 화면이 들어 있습니다. 원본 ZIP의 시연 영상, 모델 파일 및 Android APK는 사용자 작업본에 따로 있습니다.

구간 규칙 검사는 `python -m unittest discover -s tests -p '*_test.py'`로 실행할 수 있습니다.
