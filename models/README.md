# TFLite 모델 입력과 출력

[저장소의 모델 목록](../README.md#공개-모델)에서 운동을 먼저 고른 뒤 해당 TFLite와 전처리 코드를 함께 사용합니다. [모델 사양 JSON](index.json)에서 운동 ID별 입력 크기, 특징 순서, 출력, 파일 체크섬을 확인할 수 있습니다.

## 운동 영상을 모델에 넣는 과정

1. 사진이나 프레임에서 한 사람의 관절을 추출합니다. MediaPipe를 쓰는 모델은 관절 33개의 `x, y, z, visibility` 값을 입력 특징으로 변환합니다. HSiPu2 싯업에는 원본 포맷의 관절 10프레임을 사용합니다.
2. 선택한 모델의 전처리 함수로 아래 크기의 `float32` 배열을 만듭니다. 관절이 가려지거나 입력이 거부되면 해당 프레임은 판정을 보류합니다.
3. TFLite 출력에서 아래의 판정값을 읽습니다. 영상 진단은 따로 라벨을 붙인 **구간**으로 평가했으며, 아래 함수의 입력은 모델별 프레임 또는 창 단위입니다.

| 대상 운동 | TFLite 입력 | 전처리 함수 |
| --- | --- | --- |
| 트레드밀 걷기, 리컴번트 바이크, 일립티컬 | `[1, 5]` | 측면 또는 비스듬한 측면에서 방향과 몸통·팔의 상대 위치를 계산합니다. [side_geometry](preprocessing/side_geometry.py) |
| 친업 | `[1, 34]` | 몸통 기준점에 머리 관절을 더합니다. [head_features](preprocessing/head_features.py) |
| 파워랙 백스쿼트, 플랫 바벨 벤치프레스 | `[1, 24]` | MPED 학습에 사용한 관절 좌표 정규화를 적용합니다. [mped_features](preprocessing/mped_features.py) |
| 싯업 | `[1, 680]` | HSiPu2의 10프레임 × 17개 원본 슬롯을 `x, y, score, mask`로 변환합니다. [hsipu2_native680_features](preprocessing/hsipu2_native680_features.py) |
| 위에 열거한 운동을 제외한 15종 | `[1, 24]` | 관절 12개의 좌표에 이미지 종횡비를 적용하고 어깨 중심과 몸통 크기로 정규화합니다. [overnight_features](preprocessing/overnight_features.py) |

두 24차원 형식의 정규화 방식이 다르므로 모델에 지정된 함수를 사용합니다. HSiPu2 원본 슬롯에는 공개된 해부학적 매핑이 없어 일반 영상의 MediaPipe 관절을 그대로 넣을 수 없습니다.

## 결과 읽기

| 모델 | 결과를 읽는 방법 |
| --- | --- |
| 5차원 유산소 모델 3종 | 단일 `float32` BAD 점수가 **0.5 초과**면 BAD입니다. 측면이 확인되고 전처리를 통과한 입력만 사용합니다. |
| 나머지 19종 | `serving_default` 서명의 `features` 입력을 사용합니다. 출력 `class_id`의 **0은 GOOD, 1은 BAD, 2는 UNCERTAIN**입니다. |

`score`는 모델의 보정되지 않은 BAD 점수입니다. `input_valid`는 숫자 입력의 유효성 검사 결과입니다. 관절 가시성, 운동 일치 여부, 결과의 신뢰성은 실행 전에 별도로 판단합니다. BAD는 자세 전체에 붙는 등급입니다. 개별 오류와 사용한 라벨은 [운동별 BAD 유형](../docs/BAD_TYPES.md)에서 확인할 수 있습니다.
