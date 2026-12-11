# WBS 3.5 재현 방법 (12/10)

필요: Python, pandas, numpy, scikit-learn, scipy, python-docx, matplotlib. 3.6 추론 모듈(`3.6_추론 모듈.zip`을 푼 `rf_infer` 폴더, 안에 `model/`).

```
python -I val35_1210.py --csv-dir <tcm5_dataset_1~6.csv 폴더> --manifest <split_manifest_최종.csv> --rf-infer <rf_infer 폴더> --out out
python -I fig35.py      # out/fig35_데이터셋별.png
python -I doc35.py      # 12/8 문서 생성용 (12/10 문서는 이 스크립트로 만들지 않음)
```

결과 파일
- v1 원본·manifest 대조, v2 데이터 품질(12/10부터 case_id 중복·형식을 실제로 셈), v3 분포 비교, v4 이상 유형 구성
- v5 데이터셋별 성능, v7 전체 점수
- v6_유형별_Recall_복합포함_1210.csv: 문서에 쓰는 기준. 그 유형 라벨이 하나라도 켜진 코일 모두(복합 포함). 3.4·R.4와 같음
- v6_유형별_Recall_한유형만_참고.csv: 12/8 판 기준(한 유형만 있는 코일). 참고용

주의: 이 v1210 코드는 아직 다시 돌려 보지 않았습니다. 문서 수치는 12/8 점수 파일(v7)과 cases.csv로 다시 계산해 확인했습니다.
