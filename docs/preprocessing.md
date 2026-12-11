# 냉간압연(TCM) 데이터 전처리

5스탠드 냉간압연 **합성 데이터** 6개 파일을 이상 탐지 학습·교육에 쓸 `cases.csv` 하나로 정리합니다. 실제 설비의 데이터가 아닙니다.

| 파일 | 내용 |
|---|---|
| `scripts/tcm_pipeline.py` | 전처리 함수 |
| `scripts/build_cases.py` | 원본 CSV 6개로 `cases.csv`를 만드는 코드 |
| `requirements.txt` | 필요한 패키지와 버전 |

데이터 파일은 팀 규칙에 따라 올리지 않았습니다. 아래 순서대로 실행하면 만들 수 있습니다.

## 실행

1. https://zenodo.org/records/11469702 에서 `tcm5_dataset_1.csv` ~ `tcm5_dataset_6.csv`를 받아 `data/` 폴더에 넣습니다.
2. 실행합니다.

```bash
pip install -r requirements.txt
python scripts/build_cases.py data data/cases.csv
```

결과: 120,027행 × 81열, 약 64MB.

## 전처리 내용

1. 원본 6개 파일을 하나로 합치고 숫자 형식을 통일
2. 코일 번호 `case_id`(예: `D3-00012`)와 파일 안 순서 `seq` 추가
3. 제품군 `product_id` 추가: 투입 두께/최종 두께/폭/투입 강도 (58종)
4. 이상 라벨 16개를 0/1로 바꾸고 `is_anomaly`, `anomaly_type`, `anomaly_stand` 추가
5. 롤 교체 구간 `roll_campaign_1~5` 추가 (롤 사용량이 줄어드는 지점마다 +1)
6. 학습·검증·시험 구분 `split_A`, `split_B` 추가

## 열 구성 (81개)

| 묶음 | 개수 | 열 |
|---|---|---|
| 키 | 4 | `case_id`, `dataset_id`, `seq`, `product_id` |
| 원본 측정값 | 51 | `thickness_entry` ~ `motor_power_5` |
| 원본 라벨 | 16 | `Anomaly_*` (0/1) |
| 파생 라벨 | 3 | `is_anomaly`, `anomaly_type`, `anomaly_stand` (0 = 정상·압하율 이상, -1 = 복합 이상) |
| 롤 교체 구간 | 5 | `roll_campaign_1~5` |
| 분할 | 2 | `split_A`, `split_B` |

정상 114,056행 / 이상 5,971행 (압하율 3,022 · 전동기 1,123 · 작업 롤 1,048 · 베어링 688 · 복합 90)

## 주의

- `split_A`는 2026-11-30 기준입니다. 이후 확정된 모델 학습용 분할과 Dataset 3의 88행이 다릅니다.
- 모델 입력에는 라벨·파생 라벨과 `work_roll_mileage_1~5`를 쓰지 않습니다.
- `product_id`는 문자열로 읽습니다: `pd.read_csv("data/cases.csv", dtype={"product_id": str})`
- `requirements.txt`의 버전으로 실행하면 팀에 공유한 `cases.csv`와 똑같은 파일이 나옵니다 (MD5 `f916828579dafb7e7591fc81dcd00952`). 다른 버전을 쓰면 소수점 끝자리가 달라질 수 있습니다.

## 출처와 라이선스

원본: Jakubowski, Bobek, Nalepa, TCM 합성 데이터, Zenodo https://zenodo.org/records/11469702 (CC BY 4.0)
