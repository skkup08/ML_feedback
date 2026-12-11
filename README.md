# 1398피트니스센터 운동 자세 피드백

운동 영상이나 관절 데이터에서 자세 특징을 뽑아 **GOOD·BAD**를 구분하는 프로젝트입니다. 아래에서 이미 학습해 TFLite로 내보낸 **22종**의 모델을 받을 수 있습니다. 기구 사진에서 종류를 찾는 기능은 [ML_division](https://github.com/skkup08/ML_division)에 있습니다.

[외부 모델 시험 방법](docs/research22.md)에서 랫풀다운, 시티드 케이블 로우, 파워랙 백스쿼트, 플랫 바벨 벤치프레스의 외부 모델을 실행할 수 있습니다. 아래 목록과 기본 설정은 기존 22종을 유지합니다.

## 공개 모델

운동 이름을 누르면 해당 TFLite 파일이 열립니다. 2026년 11월 30일 KST 기준, **22종 모두 연구용 후보**입니다. 센터 기구와 독립 참가자를 대상으로 실사용 검증을 마친 모델은 **0종**입니다.

11월 25일 통합 기록에서 지정한 모델을 운동당 하나씩 공개합니다. 트레드밀 걷기, 리컴번트 바이크, 일립티컬은 같은 날의 후속 실험에서 저장한 모델입니다. [파일 버전과 체크섬](models/index.json)

[유산소](#유산소) · [상체·복근](#상체복근) · [하체·케이블](#하체케이블) · [복합기구·프리웨이트](#복합기구프리웨이트)

### 유산소

| TFLite 모델 | 학습 자료 | 입력 |
| --- | --- | --- |
| [트레드밀 걷기](models/treadmill_walk.tflite) | 단일 촬영 시범 | `[1, 5]` |
| [리컴번트 바이크](models/recumbent_cycling.tflite) | 단일 촬영 시범 | `[1, 5]` |
| [일립티컬](models/elliptical_training.tflite) | 단일 촬영 시범 | `[1, 5]` |

### 상체·복근

| TFLite 모델 | 학습 자료 | 입력 |
| --- | --- | --- |
| [시티드 체스트 프레스](models/seated_chest_press.tflite) | 영상 시범 | `[1, 24]` |
| [펙덱 플라이](models/pec_deck_fly.tflite) | 영상 시범 | `[1, 24]` |
| [머신 숄더 프레스](models/machine_shoulder_press.tflite) | 설명 사진 2장 | `[1, 24]` |
| [시티드 케이블 로우](models/seated_cable_row.tflite) | 관절 데이터 | `[1, 24]` |
| [머신 바이셉 컬](models/machine_biceps_curl.tflite) | 영상 시범 | `[1, 24]` |
| [복근 머신 크런치](models/abdominal_crunch.tflite) | 설명 사진 2장 | `[1, 24]` |
| [친업](models/chin_up.tflite) | 설명 사진 2장 | `[1, 34]` |
| [로터리 토르소](models/rotary_torso.tflite) | 설명 사진 2장 | `[1, 24]` |

### 하체·케이블

| TFLite 모델 | 학습 자료 | 입력 |
| --- | --- | --- |
| [레그 익스텐션](models/leg_extension.tflite) | 영상 시범 | `[1, 24]` |
| [레그 컬](models/leg_curl.tflite) | 설명 사진 2장 | `[1, 24]` |
| [시티드 레그 프레스](models/seated_leg_press.tflite) | 설명 사진 2장 | `[1, 24]` |
| [케이블 크로스오버](models/cable_crossover.tflite) | 설명 사진 2장 | `[1, 24]` |

### 복합기구·프리웨이트

| TFLite 모델 | 학습 자료 | 입력 |
| --- | --- | --- |
| [메가맥스 랫풀다운](models/mega_max_lat_pulldown.tflite) | 관절 데이터 | `[1, 24]` |
| [딥스 스테이션](models/dip_station_dip.tflite) | 관절 데이터 | `[1, 24]` |
| [파워 레그 프레스](models/power_leg_press.tflite) | 관절 데이터 | `[1, 24]` |
| [파워랙 백스쿼트](models/power_rack_squat.tflite) | MPED 관절 데이터 | `[1, 24]` |
| [싯업](models/sit_up.tflite) | HSiPu2 연속 관절 데이터 | `[1, 680]` |
| [하이퍼 익스텐션](models/hyperextension.tflite) | 영상 시범 | `[1, 24]` |
| [플랫 바벨 벤치프레스](models/flat_bench_press.tflite) | MPED 관절 데이터 | `[1, 24]` |

## 필요한 자료 찾기

| 하려는 일 | 먼저 열 파일 |
| --- | --- |
| 운동별 정상 자세와 오류 자세를 확인하기 | [GOOD/BAD 예시](docs/GOOD_BAD_CRITERIA.md) |
| 어떤 오류가 BAD로 묶였는지 확인하기 | [운동별 BAD 유형과 근거](docs/BAD_TYPES.md) |
| 영상 진단의 정답 수와 BAD 탐지 건수를 확인하기 | [모델별 평가 결과](docs/RESULTS.md) |
| 학습 코드와 당시 실행 기록을 확인하기 | [학습 노트북·소스·랫풀다운 학습 기록](training/expanded26/README.md) |
| 앱의 운동별 관절 입력 예제를 실행하기 | [22종 입력 예제 및 검사 코드](app/model_inputs/README_KO.md) |
| 학습에 쓴 GOOD·BAD 표본 수를 확인하기 | [학습 자료와 표본 수](TRAINING_DATA.md) |
| 앱이나 Python에서 모델 입출력을 연결하기 | [TFLite 입력·출력과 전처리](models/README.md) · [모델 목록 JSON](models/index.json) |

## 펙덱 플라이로 보는 학습과 평가

1. **정답을 붙입니다.** 게시자가 교정 동작과 오류 동작을 표시한 영상을 사용했습니다. 손잡이 충돌, 복귀 속도, 가동 범위처럼 한 시범에 여러 특징이 함께 들어갈 수 있습니다. [오류 유형](docs/BAD_TYPES.md#상체와-복근)
2. **관절을 숫자로 바꿉니다.** MediaPipe 관절 중 12개에서 어깨 중심 기준의 x·y 좌표 24개를 만들었습니다. 학습에 쓴 특징 행은 GOOD 13개, BAD 11개였습니다. [전처리 코드](models/preprocessing/overnight_features.py) · [학습 표본](TRAINING_DATA.md)
3. **별도 영상 구간에서 평가합니다.** 두 촬영의 GOOD 2구간과 BAD 1구간에서 정답은 **0/3구간**이었습니다. GOOD 2구간은 보류됐고, BAD 1구간은 GOOD으로 나왔습니다. [영상 진단 결과](docs/RESULTS.md)

모델의 BAD는 자세나 입력 창 전체의 등급입니다. 예를 들어 체스트 프레스의 좌석 높이와 어깨 말림은 문서에서 구분하지만 모델 출력은 하나의 BAD 등급입니다. [GOOD/BAD 예시](docs/GOOD_BAD_CRITERIA.md) · [입출력 사양](models/README.md#결과-읽기)
