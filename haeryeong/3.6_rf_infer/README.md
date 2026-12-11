# rf_infer — RFbaseline v0.2 추론 모듈 (WBS 3.6)

합성 데이터 · 교육용 · 사후 분류 · 원인 확정 아님. AI 판정은 참고, 사람이 확인합니다.
상태: **참고 · 승인 전**. 공식 수치는 창민 승인을 받은 `RFbaseline_v0.2_{A,B}.csv/.json`만 씁니다.

## 1. 하는 일
코일 1건 이상의 공정 데이터를 받아 이상 점수(score), 이상 여부(pred_label), 정상 대비 이탈 변수 5개(top_features)를 인터페이스 명세서 v0.4의 ⑥ 형식으로 돌려줍니다. 학습(fit)도 같은 파일에서 하므로, 같은 입력이면 공식 전달본과 같은 결과가 나옵니다 (`verify_result_1208.csv`: 임계값·입력 열·score·pred_label·top_features·CSV SHA256 모두 일치).

## 2. 파일
| 파일 | 내용 |
|---|---|
| `rf_infer.py` | 학습·저장·추론·입력 검사·출력 검사 |
| `verify_reproduce.py` | 공식 전달본과 대조 |
| `MODEL_VERSION.json` | 모델 버전·임계값·재현 결과 |
| `model/` (선택) | 학습 결과 `.joblib`(A 2.2MB, B 9.9MB)와 기준값 `_reference.json`. Git에는 넣지 않고 fit으로 다시 만듭니다 |

## 3. 입력 규격
| 항목 | 규칙 |
|---|---|
| 형식 | CSV(UTF-8) 또는 DataFrame, 코일 1건 = 1행 |
| 필수 열 | `case_id`(중복 불가) + 원본 입력 46열: thickness_entry, thickness_exit, width, ys_entry, ys_exit, work_roll_diam_1~5, reduction_1~5, tension_0~5, roll_speed_1~5, force_1~5, torque_1~5, gap_1~5, motor_power_1~5 |
| 제품군 | 위 4키(투입 두께·최종 두께·폭·투입 항복강도)로 자동 계산. 별도 product_id 열은 필요 없음 |
| 빈 값 | 46열에 NaN이 있으면 오류 (조용히 채우지 않음) |
| 무시하는 열 | `work_roll_mileage_*`, `Anomaly_*`, `is_anomaly`, 기타 열은 있어도 점수에 영향 없음 (mileage를 바꿔도 점수 불변 확인) |
| 오류 | 필수 열 없음, case_id 중복, NaN → `ValueError`(문제 목록 포함) |

## 4. 출력 규격 (명세서 ⑥)
파일명 `RFbaseline_v0.2_{A|B}.csv`. UTF-8, 쉼표, 열 순서 고정.

| 열 | 형식 | 내용 |
|---|---|---|
| case_id | 문자 | 입력과 같음 |
| score | 실수 6자리 | 보정 전 점수. **화면에서 %로 표시하지 않음** |
| pred_label | 0/1 | score ≥ threshold |
| pred_type, pred_stand | 빈칸 | 검증 전 (FR-09) |
| top_features | JSON 문자 | `[{"var":…,"ratio":…}]` 5개. 정상 대비 이탈이며 모델 중요도가 아님. A는 같은 제품군 train 정상 중앙값 대비 배율, B는 물리 비율의 train 정상 중앙값 대비 |

DB 적재용 파일은 평가 test 구간 case_id와 정확히 같아야 합니다 (`check_output(csv, json, expect_ids=...)`).
A/B 선택만으로 파일명을 바꾸지 말고, 평가에 맞는 모델·임계값을 쓰세요.

## 5. 사용법
```bash
# 학습+저장 (평가 A: 분할 열 split_A, 평가 B: split_B)
python rf_infer.py fit --cases cases_D3-D6_r2.csv --split-col split_A --scheme A --out model/
# 새 코일 예측
python rf_infer.py predict --input new_coils.csv --scheme A --model model/ --out predictions/
# 출력 형식 검사
python rf_infer.py check --csv RFbaseline_v0.2_A.csv --json RFbaseline_v0.2_A.json
# 공식 전달본과 재현 대조
python verify_reproduce.py cases_D3-D6_r2.csv 공식전달폴더 작업폴더
```
```python
from rf_infer import load, predict_df, predict_one
b = load('model/', 'A')
predict_one(row, 'A', b)   # 화면용: {'score','pred_label','top_features'(리스트),'threshold',...}
```

## 6. 평가 A와 B의 차이
| | A | B |
|---|---|---|
| 입력 열 | 86 (46 + 제품군 배율 30 + 물리 비율 10) | 56 (46 + 물리 비율 10) |
| 임계값 | 0.296858 | 0.310415 |
| 처음 보는 제품군 | 배율 1.0(정상과 같음)으로 처리 | 제품군 열을 쓰지 않음 |
| 목표 판정(test) | Recall ≥ 0.70 그리고 Precision ≥ 0.30 → 달성 | Recall ≥ 0.70 그리고 PR-AUC ≥ 0.20 → 미달(Recall 0.672, PR-AUC 0.747) |

임계값은 valid에서만 고릅니다(Recall ≥ 0.70·Precision ≥ 0.30 중 F1 최대, 없으면 F1 최대). 목표 판정은 test에서 1회입니다.

## 7. 알려진 한계
- 합성 데이터에서 학습한 교육용 모델입니다. 실제 설비 판정에 쓰지 않습니다.
- A 모델에서 제품군이 학습에 없던 새 제품군이면 제품군 배율 30열이 1.0이 되어 점수가 낮아지기 쉽습니다(평가 A의 test는 전부 본 제품군).
- 저장 모델(.joblib)은 scikit-learn 1.9.1 기준이고 pickle이므로 출처를 아는 파일만 불러옵니다. 버전이 다르면 fit으로 다시 만드세요.
- 정상 비교 코일 찾기(주행거리 최근접)와 정상 기준값 계산은 이 모듈이 아니라 build_db.py/비교 모듈(4.1)의 일입니다.
- 스탠드·유형 예측(pred_type·pred_stand)은 아직 없습니다.
