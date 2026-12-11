"""tcm5_dataset_1~6.csv -> cases.csv (전처리 전체 데이터)
사용: python scripts/build_cases.py data data/cases.csv
"""
import hashlib, sys
import numpy as np, pandas as pd
import tcm_pipeline as tp
GAP = 15
raw = tp.load_all(sys.argv[1]); assert len(raw) == 6, "원본 CSV 6개가 필요합니다"
df = tp.preprocess_all(raw)
df["case_id"] = "D" + df["dataset_id"].astype(str) + "-" + df["seq"].astype(int).map("{:05d}".format)
m = df["dataset_id"] == 3; n = int(m.sum()); seq = df.loc[m, "seq"]
b1, b2 = int(n * 0.55), int(n * 0.70)
s = pd.Series("unused", index=df.index)
s.loc[m] = np.select([seq < b1 - GAP, seq < b1 + GAP, seq < b2 - GAP, seq < b2 + GAP], ["train", "gap", "valid", "gap"], default="test")
df["split_A"] = s
df["split_B"] = df["dataset_id"].map({3: "train", 4: "train", 5: "valid", 6: "test"}).fillna("unused")
lab = [c for c in df.columns if c.startswith("Anomaly_")]
rc = [c for c in raw[3].columns if c not in ("dataset_id", "seq") and c not in lab]
out = df[["case_id", "dataset_id", "seq", "product_id"] + rc + lab + ["is_anomaly", "anomaly_type", "anomaly_stand"] + [f"roll_campaign_{i}" for i in tp.STANDS] + ["split_A", "split_B"]].copy()
out[lab] = out[lab].astype(int)
out.to_csv(sys.argv[2], index=False, encoding="utf-8", lineterminator="\r\n")
print(out.shape, hashlib.md5(open(sys.argv[2], "rb").read()).hexdigest())
