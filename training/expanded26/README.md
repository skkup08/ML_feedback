# GOOD/BAD 학습 코드와 실행 기록

2026년 11월 25일의 확장 학습에서는 운동 15종을 새로 학습하고 이전에 학습한 3종을 보존했습니다. 새로 학습한 15종 중 11종은 GOOD 사진 1장과 BAD 사진 1장으로 진행한 실험입니다. 현재 공개 모델 22종의 학습 자료와 후속 평가는 [학습 자료](../../TRAINING_DATA.md)와 [평가 결과](../../docs/RESULTS.md)에 있습니다.

| 확인할 내용 | 파일 |
| --- | --- |
| 당시 코드를 Colab에서 실행 | [학습 노트북](Exercise26_GOOD_BAD_Expanded_Colab.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/skkup08/ML_feedback/blob/main/training/expanded26/Exercise26_GOOD_BAD_Expanded_Colab.ipynb) · [사용법](사용법.txt) |
| 자료 수집과 자세 특징 추출 | [자료 수집](source/expanded_sources.py) · [관절 추출](source/overnight_extract.py) · [좌표 보정](source/overnight_features.py) |
| 학습과 모델 변환 | [학습 실행 코드](source/overnight_train_worker.py) · [TFLite 변환](source/overnight_export_tflite.py) |
| 실제 학습과 캐시 재사용 구분 | [당시 실행 요약](records/ACTUAL_TRAINING_RESULTS_KO.txt) · [운동별 실행 기록](records/REAL_RUN_RESULTS.json) |

노트북은 당시 실행 코드와 입력 자료의 출처 목록을 내장합니다. Colab에서 코드 셀을 실행하면 외부 자료를 내려받고 Drive에 실행 결과를 저장합니다. 원본 자료의 공개 상태와 런타임에 따라 재실행 결과가 달라질 수 있습니다.

## 랫풀다운

공개 자료의 GOOD/BAD 라벨을 유지하고, 사전학습된 MediaPipe로 추출한 12개 관절의 x·y 좌표를 입력으로 사용했습니다. 프로젝트 실행 기록에는 서로 연결된 원본 그룹 4개, GOOD 63행과 BAD 179행, 랜덤 포레스트 학습 1회가 남아 있습니다. 이 분류기는 트리 300개를 사용했습니다. 해당 실행의 독립 평가 표본은 0행입니다. 11월 25일 확장 실행에서는 기존 학습 결과를 재사용했습니다. [랫풀다운 학습 기록 발췌](records/lat_pulldown_fit.json)

## 현재 공개 모델과의 관계

당시 보존·학습한 18개 TFLite를 현재 공개 파일과 SHA-256으로 대조했습니다. 랫풀다운을 포함한 14개가 일치합니다. 시티드 체스트 프레스, 펙덱 플라이, 머신 바이셉 컬, 레그 익스텐션은 현재 공개 파일이 당시 파일과 다릅니다. 트레드밀 걷기, 리컴번트 바이크, 일립티컬, 하이퍼 익스텐션은 이 18개에 포함되지 않습니다. [파일별 대조 결과](records/tflite_comparison.json) · [현재 공개 모델](../../models/)
