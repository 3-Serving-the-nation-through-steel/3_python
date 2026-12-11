# 네 그룹 다중 라벨 분석 재현

데이터: 공식 cases_D3-D6_r2.csv (80,017행); 선택: RFbaseline_v0.2_해령전달_1207.zip. 원본 42MB CSV와 원본 RF ZIP은 이 산출물에 포함되지 않습니다.

PowerShell에서 세 파일을 같은 폴더에 저장한 뒤:
```powershell
python -m pip install pandas numpy matplotlib
python .\다중라벨_4그룹_분석_v0.1_20261207.py .\cases_D3-D6_r2.csv .\RFbaseline_v0.2_해령전달_1207.zip .\분석결과
```

01 세트별 현황, 02 서로 다른 유형 조합, 03 동일 유형 복수 스탠드, 04 코일별 네 그룹 0/1 라벨, 05 이진 RF의 그룹별 이상 탐지율, 06 그림을 만듭니다. 그룹별 모델 유형 예측 성능은 포함되지 않습니다.
