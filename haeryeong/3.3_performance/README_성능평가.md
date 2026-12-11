# 성능 평가 상세 재현 (참고·승인 전)

필요한 원본: cases_D3-D6_r2.csv, RFbaseline_v0.2_해령전달_1207.zip, 코드와결과_1207.zip. 대용량 cases 원본과 예측 원본은 이 ZIP에 중복 포함하지 않았습니다.

Windows PowerShell, 세 파일과 스크립트가 같은 폴더에 있을 때:
```powershell
python -m pip install pandas numpy matplotlib scikit-learn
python .\성능평가_재현_v0.1_20261207.py .\cases_D3-D6_r2.csv .\RFbaseline_v0.2_해령전달_1207.zip .\코드와결과_1207.zip .\성능평가_결과
```

파일: 평가_요약.csv, 임계값_민감도.csv, 01_혼동행렬.png, 02_PR곡선.png, 03_임계값민감도.png.
A/B v0.2는 JSON 임계값과 test 예측을 대조하며, 후보3은 전달된 반올림 임계값 0.3187과 pred_label을 대조합니다. test 민감도 변경은 공식 임계값 재선정 근거가 아닙니다. v0.1 개별 점수 없음: 곡선 미생성.
