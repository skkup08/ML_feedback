# 공개 모델 22종의 학습 자료

표의 수는 **현재 공개된 TFLite를 학습할 때 사용한 입력** 기준입니다. 관절 특징 행은 하나의 영상이나 원자료에서 여러 개 나올 수 있습니다. 싯업의 원본 관절 창도 같은 촬영이나 참가자를 공유할 수 있습니다.

| 모델 | GOOD | BAD | 세는 단위 |
| --- | ---: | ---: | --- |
| [트레드밀 걷기](models/treadmill_walk.tflite) | 25 | 25 | 관절 특징 행 |
| [리컴번트 바이크](models/recumbent_cycling.tflite) | 26 | 24 | 관절 특징 행 |
| [일립티컬](models/elliptical_training.tflite) | 27 | 21 | 관절 특징 행 |
| [시티드 체스트 프레스](models/seated_chest_press.tflite) | 11 | 9 | 관절 특징 행 |
| [펙덱 플라이](models/pec_deck_fly.tflite) | 13 | 11 | 관절 특징 행 |
| [머신 숄더 프레스](models/machine_shoulder_press.tflite) | 1 | 1 | 사진 |
| [시티드 케이블 로우](models/seated_cable_row.tflite) | 63 | 63 | 관절 특징 행 |
| [머신 바이셉 컬](models/machine_biceps_curl.tflite) | 18 | 7 | 관절 특징 행 |
| [복근 머신 크런치](models/abdominal_crunch.tflite) | 1 | 1 | 사진 |
| [친업](models/chin_up.tflite) | 1 | 1 | 사진 |
| [로터리 토르소](models/rotary_torso.tflite) | 1 | 1 | 사진 |
| [레그 익스텐션](models/leg_extension.tflite) | 5 | 6 | 관절 특징 행 |
| [레그 컬](models/leg_curl.tflite) | 1 | 1 | 사진 |
| [시티드 레그 프레스](models/seated_leg_press.tflite) | 1 | 1 | 사진 |
| [케이블 크로스오버](models/cable_crossover.tflite) | 1 | 1 | 사진 |
| [메가맥스 랫풀다운](models/mega_max_lat_pulldown.tflite) | 63 | 179 | 관절 특징 행 |
| [딥스 스테이션](models/dip_station_dip.tflite) | 113 | 60 | 관절 특징 행 |
| [파워 레그 프레스](models/power_leg_press.tflite) | 58 | 178 | 관절 특징 행 |
| [파워랙 백스쿼트](models/power_rack_squat.tflite) | 215 | 620 | 관절 특징 행 |
| [싯업](models/sit_up.tflite) | 662 | 2,460 | 원본 10프레임 창 |
| [하이퍼 익스텐션](models/hyperextension.tflite) | 5 | 3 | 관절 특징 행 |
| [플랫 바벨 벤치프레스](models/flat_bench_press.tflite) | 272 | 645 | 관절 특징 행 |

## 자료를 고른 기준

- **유산소 3종**의 GOOD과 BAD는 종목마다 한 원촬영에서 추출했습니다. 별도 시험 촬영은 학습 실행에 포함되지 않았습니다.
- **체스트 프레스, 펙덱 플라이, 머신 바이셉 컬, 레그 익스텐션, 하이퍼 익스텐션**은 게시자가 정상·오류를 표시한 시범 영상에서 전처리를 통과한 행을 사용했습니다.
- **설명 사진 기반 7종**은 한 운동당 GOOD 사진 한 장과 BAD 사진 한 장을 사용했습니다. 친업에는 머리 관절을 추가했습니다.
- **파워랙 백스쿼트와 플랫 바벨 벤치프레스**는 MPED의 `correct`와 각 운동의 자세 오류 라벨을 사용했습니다. [MPED 원자료](https://github.com/PSLeon24/AI_Exercise_Pose_Feedback)
- **싯업**은 HSiPu2의 `standard`와 `non-standard`를 사용했습니다. 순서를 유지한 원본 관절 10프레임이 한 입력입니다. [HSiPu2 원자료](https://github.com/mindayao/HSiPu2)

[운동별 라벨 기준](docs/GOOD_BAD_CRITERIA.md) · [모델 사양과 학습 표본 JSON](models/index.json) · [별도 영상 진단](docs/RESULTS.md)
