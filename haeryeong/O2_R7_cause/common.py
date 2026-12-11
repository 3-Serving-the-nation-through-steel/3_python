from pathlib import Path
import numpy as np, pandas as pd
def load(data_dir, manifest, ids=(3, 4, 5, 6)):
    M = pd.read_csv(manifest, low_memory=False); out = []
    for d in ids:
        df = pd.read_csv(Path(data_dir) / f"tcm5_dataset_{d}.csv"); m = M[M.dataset_id == d].sort_values("row_index").reset_index(drop=True); assert len(m) == len(df)
        for c in ("case_id", "dataset_id", "product_group", "split_A", "split_B"): df[c] = m[c].to_numpy()
        L = [c for c in df if c.startswith("Anomaly_")]; df["y"] = df[L].astype(bool).any(axis=1).astype(int); out.append(df)
    return pd.concat(out, ignore_index=True)
def types_of(row, L):
    t = []
    for c in L:
        if row[c]:
            n = c.replace("Anomaly_", ""); t.append("압하율" if n == "Reduction" else {"Electric": "전동기", "Bearing": "베어링", "WorkRoll": "작업 롤"}[n.split("_")[0]] + "_" + n.split("_")[1])
    return t
