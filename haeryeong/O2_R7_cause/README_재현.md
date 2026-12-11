# 12/7 코드 묶음 (참고 · 승인 전)
순서 (모두 `python -I`로 실행, scikit-learn 1.9.1)
1. `make_cases_r2.py <CSV 폴더> <split_manifest.csv> <preprocess_spec.json> src` : src/cases_r2.csv, src/pre.json 재구성
2. `rf_v02.py`(다빈 전달 원본)를 src 옆에서 실행(out/predictions 폴더 필요) → 예측 CSV·json 재현 (307/4/24, 641/403/313). 주석만 정정한 사본은 rf_v02_주석정정_v0.2.1.py
3. `check_v02_delivery.py <전달 폴더> <split_manifest.csv> --prefix RFbaseline_v0.2 --expect A=307/4/24,B=641/403/313 --write-sums` : 형식 점검 + SHA256SUMS
4. `baseline_compare.py src/cases_r2.csv src/pre.json <v0.1 폴더> <v0.2 폴더> outputs` : 기준선 비교 + 평가 B 후보 (약 8분)
5. `candidate3_check.py src/cases_r2.csv src/pre.json <v0.2 폴더> outputs` : 후보 3 견고성 (약 10분)
6. `cause_analysis.py <CSV 폴더> <split_manifest.csv> --pred A=..,B=.. --thr A=0.296858,B=0.310415 --tag v0.2_초안` : 원인 분석 인계 초안
7. `perf_detail_v02.py`, `ts_analysis.py`: 임계값 ±0.05, 시계열
cases_r2.csv 는 원본 데이터라 포함하지 않았습니다.
