"""rf_v02.py 가 읽는 src/cases_r2.csv, src/pre.json 을 해령의 원본 CSV 6개 중 D3~D6 + split_manifest(r2) + preprocess_spec.json 으로 다시 만든다.
사용법: python make_cases_r2.py <CSV 폴더> <split_manifest.csv> <preprocess_spec.json> <출력 폴더(src 가 될 곳)>
행 순서 = D3, D4, D5, D6 순서대로 이어 붙임(80,017행). product_id = manifest 의 product_group. 열: 원본 센서·사양 열 + case_id, product_id, is_anomaly, split_A, split_B, anomaly_type
주의: 팀이 쓴 cases_D3-D6_r2.csv(MD5 496ad3e8…)와 파일 자체는 다를 수 있다. 같은 결과가 나오는지는 rf_v02.py 출력(307/4/24, 641/403/313)과 예측 CSV 의 SHA256 으로 확인한다.
"""
import sys, json
from pathlib import Path
import pandas as pd
data, man, spec, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
M = pd.read_csv(man, low_memory=False); parts = []
for d in (3, 4, 5, 6):
    df = pd.read_csv(data / f"tcm5_dataset_{d}.csv"); m = M[M.dataset_id == d].sort_values("row_index").reset_index(drop=True); assert len(m) == len(df); L = [c for c in df if c.startswith("Anomaly_")]
    df.insert(0, "case_id", m.case_id.to_numpy()); df["product_id"] = m.product_group.to_numpy(); df["is_anomaly"] = m.is_anomaly.astype(bool).to_numpy(); df["split_A"] = m.split_A.to_numpy(); df["split_B"] = m.split_B.to_numpy()
    df["anomaly_type"] = ["+".join(c.replace("Anomaly_", "") for c in L if r[c]) for _, r in df[L].astype(bool).iterrows()]; parts.append(df)
D = pd.concat(parts, ignore_index=True); D.to_csv(out / "cases_r2.csv", index=False); json.dump({"features": json.load(open(spec, encoding="utf-8"))["features"]}, open(out / "pre.json", "w", encoding="utf-8"), ensure_ascii=False)
print(D.shape, D.split_A.value_counts().to_dict(), D.split_B.value_counts().to_dict())
