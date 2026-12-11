# perf_full.py 실행 순서

1. `rf_v02_dump_valid.py`: rf_v02.py와 같은 설정으로 valid 점수만 추가 저장 (출력 폴더 `predictions_dump`, 예측 CSV는 원본과 SHA256 동일)
2. `python perf_full.py <cases_r2.csv> <split_manifest.csv> <v0.1 폴더> <v0.2 폴더> <valid 점수 폴더> <후보3 예측 B csv> full`
