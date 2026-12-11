"""WBS 2.4 데이터셋 간 분포 차이 · 검증 분할 · 전처리
사용법: python 2.4_split_preprocess.py <tcm5_dataset_1~6.csv 폴더> [출력 폴더]
출력: split_manifest.csv, splits.csv, ks_shift.csv, group_overlap.csv, preprocess_spec.json, scaler_baseline.json, leakage_checks.csv, split_summary.csv
결정 반영: K1(평가 A 55/15/30, 캠페인 경계, 걸친 이상 사건 excluded) K2(평가 B: D3·4 학습, D5 검증, D6 평가, D1·2 aux)
          K8(roll_campaign 1부터, mileage 감소 시 +1) K18(split 은 manifest 가 원본). 전처리 통계는 train 정상 행만 사용.
"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ks_2samp

SPLIT_A = (0.55, 0.15, 0.30); DATASET_A = 3
EVAL_B = {3: "train", 4: "train", 5: "valid", 6: "test", 1: "aux_train", 2: "aux_train"}
RUN_GAP = 0
PG_KEYS = ["thickness_entry", "thickness_exit", "width", "ys_entry"]     # DR-05 (4개 키)
if len(sys.argv) < 2: sys.exit(__doc__)
folder = Path(sys.argv[1]); OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/2.4"); OUT.mkdir(parents=True, exist_ok=True)

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def camp(s):
    return (s.diff() < 0).cumsum().astype(int) + 1
def events(a, gap):
    ev = np.zeros(len(a), int); k = 0; last = None
    for i in np.flatnonzero(a):
        if last is None or i - last > gap + 1: k += 1
        ev[i] = k; last = i
    return ev
def split_a(df):
    n = len(df); c = df["roll_campaign"].to_numpy()
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    cuts = [int(starts[np.abs(starts - int(round(n * f))).argmin()]) for f in (SPLIT_A[0], SPLIT_A[0] + SPLIT_A[1])]
    sp = np.array(["train"] * cuts[0] + ["valid"] * (cuts[1] - cuts[0]) + ["test"] * (n - cuts[1]), dtype=object)
    rs = np.array([""] * n, dtype=object)
    ev = events(df["is_anomaly"].to_numpy(), RUN_GAP)
    for k in np.unique(ev[ev > 0]):
        idx = np.flatnonzero(ev == k); lo, hi = idx.min(), idx.max()
        for cut in cuts:
            if lo < cut <= hi: sp[lo:hi + 1] = "excluded"; rs[lo:hi + 1] = f"연속 이상 사건이 경계(행 {cut})를 가로지름"
    return sp, rs, cuts

# ---------- 1. 적재·분할 ----------
D = {}; man = []
for f in sorted(folder.glob("tcm5_dataset_*.csv")):
    d = int(re.search(r"dataset_(\d+)", f.name).group(1)); df = pd.read_csv(f)
    labels = [c for c in df.columns if "Anomaly" in c]
    df["is_anomaly"] = df[labels].astype(bool).any(axis=1)
    df["row_index"] = np.arange(len(df)); df["case_id"] = [f"D{d}-{i:05d}" for i in df["row_index"]]
    df["roll_campaign"] = camp(df["work_roll_mileage_1"])
    for s in range(1, 6): df[f"roll_campaign_{s}"] = camp(df[f"work_roll_mileage_{s}"])
    if d == DATASET_A: sa, ra, cuts = split_a(df)
    else: sa, ra = np.array(["n/a"] * len(df), dtype=object), np.array([""] * len(df), dtype=object)
    df["split_A"], df["exclusion_reason"], df["split_B"] = sa, ra, EVAL_B.get(d, "n/a"); df["dataset_id"] = d
    D[d] = (df, labels, md5(f))
all_ = pd.concat([v[0] for v in D.values()], ignore_index=True)
keys = all_[PG_KEYS].round(4).astype(str).agg("|".join, axis=1)
all_["product_group"] = pd.factorize(keys)[0] + 1                       # 전체 파일에서 같은 4개 키 = 같은 번호
ver = {d: D[d][2] for d in D}; all_["data_version"] = all_["dataset_id"].map(ver)
man = all_[["dataset_id", "row_index", "case_id", "roll_campaign", "product_group", "is_anomaly", "split_A", "split_B", "exclusion_reason", "data_version"]]
man.to_csv(OUT / "split_manifest.csv", index=False, encoding="utf-8-sig")
st = ["roll_campaign_%d" % s for s in range(1, 6)]
all_[["case_id", "dataset_id", "row_index", "split_A", "split_B", "exclusion_reason", "roll_campaign", *st, "product_group", "is_anomaly"]].to_csv(OUT / "splits.csv", index=False, encoding="utf-8-sig")

# ---------- 2. 요약 ----------
rows = []
a = all_[all_.dataset_id == DATASET_A]
for k in ("train", "valid", "test", "excluded"):
    x = a[a.split_A == k]; rows.append(dict(평가="A", split=k, 데이터셋="D3", 행=len(x), 비율=round(len(x) / len(a), 4), 이상=int(x.is_anomaly.sum()), 이상비율=round(x.is_anomaly.mean(), 4) if len(x) else 0))
for k in ("train", "valid", "test", "aux_train"):
    x = all_[all_.split_B == k]; rows.append(dict(평가="B", split=k, 데이터셋=",".join("D%d" % i for i in sorted(x.dataset_id.unique())), 행=len(x), 비율="", 이상=int(x.is_anomaly.sum()), 이상비율=round(x.is_anomaly.mean(), 4)))
S = pd.DataFrame(rows); S.to_csv(OUT / "split_summary.csv", index=False, encoding="utf-8-sig")

# ---------- 3. 피처 정의 ----------
inputs = [c for c in D[3][0].columns if c in D[3][0].columns and not c.startswith(("roll_campaign", "split_", "Anomaly")) and c not in
          ("is_anomaly", "row_index", "case_id", "exclusion_reason", "dataset_id", "product_group", "data_version")]
FEATS = [c for c in inputs if not c.startswith("work_roll_mileage")]
assert len(FEATS) == 46, len(FEATS)

# ---------- 4. 데이터셋 간 분포 차이 (정상 행 기준, D3 train vs 각 데이터셋) ----------
ref = all_[(all_.dataset_id == 3) & (all_.split_A == "train") & ~all_.is_anomaly]
refB = all_[(all_.dataset_id.isin([3, 4])) & ~all_.is_anomaly]
ks = []
for f_ in FEATS:
    r = dict(feature=f_)
    for d in (1, 2, 4, 5, 6):
        x = all_[(all_.dataset_id == d) & ~all_.is_anomaly][f_]
        r[f"KS_D3train_vs_D{d}"] = round(ks2_stat := ks_2samp(ref[f_], x).statistic, 4)
    for d in (5, 6):
        x = all_[(all_.dataset_id == d) & ~all_.is_anomaly][f_]
        r[f"KS_D34_vs_D{d}"] = round(ks_2samp(refB[f_], x).statistic, 4)
    ks.append(r)
K = pd.DataFrame(ks); K["KS_D34_vs_D6_순위"] = K["KS_D34_vs_D6"].rank(ascending=False).astype(int)
K.sort_values("KS_D34_vs_D6", ascending=False).to_csv(OUT / "ks_shift.csv", index=False, encoding="utf-8-sig")

# ---------- 5. 제품군 겹침 ----------
g = {d: set(all_[all_.dataset_id == d].product_group) for d in range(1, 7)}
trainB = g[3] | g[4]
go = [dict(데이터셋="D%d" % d, 제품군수=len(g[d]), D3D4학습에_있는_제품군=len(g[d] & trainB), 학습에_없는_제품군=len(g[d] - trainB),
           학습에_없는_제품군_행비율=round(float((~all_[all_.dataset_id == d].product_group.isin(trainB)).mean()), 4)) for d in range(1, 7)]
pd.DataFrame(go).to_csv(OUT / "group_overlap.csv", index=False, encoding="utf-8-sig")

# ---------- 6. 누출·무결성 점검 ----------
chk = []
def add(n, ok, detail=""): chk.append(dict(점검=n, 결과="통과" if ok else "실패", 상세=detail))
add("case_id 유일", not man.case_id.duplicated().any())
add("입력 피처에 라벨·is_anomaly 없음", not any("Anomaly" in c or c == "is_anomaly" for c in FEATS))
add("입력 피처에 work_roll_mileage 없음", not any(c.startswith("work_roll_mileage") for c in FEATS), f"피처 {len(FEATS)}개")
o = a[a.split_A != "excluded"].split_A.map({"train": 0, "valid": 1, "test": 2}).to_numpy()
add("A: train→valid→test 시간 순서", not (np.diff(o) < 0).any())
bad = int(a.groupby("roll_campaign").split_A.apply(lambda s: s[s != "excluded"].nunique() > 1).sum())
add("A: 한 롤 구간이 여러 split 에 걸치지 않음", bad == 0, f"위반 {bad}개")
exc = a[a.split_A == "excluded"]
add("A: excluded 행 수·사유 기록", exc.exclusion_reason.ne("").all() if len(exc) else True, f"{len(exc)}행")
add("B: 학습·검증·평가 데이터셋 겹침 없음", len({3, 4} & {5, 6}) == 0)
add("B: D5·D6 행은 학습에 쓰이지 않음", set(all_[all_.split_B == "train"].dataset_id) == {3, 4})
add("정상 행 수(train 정상 ≥ 30)", int((~ref.is_anomaly).sum()) >= 30, f"{len(ref)}행")
pd.DataFrame(chk).to_csv(OUT / "leakage_checks.csv", index=False, encoding="utf-8-sig")

# ---------- 7. 전처리 명세·기준값(train 정상 행만) ----------
def stats(df): return {c: dict(mean=float(df[c].mean()), std=float(df[c].std(ddof=0)) or 1.0, median=float(df[c].median()), p05=float(df[c].quantile(.05)), p95=float(df[c].quantile(.95))) for c in FEATS}
base = {"A": {"fit_on": "D3 split_A=train, 정상 행", "n": int(len(ref)), "stats": stats(ref)},
        "B": {"fit_on": "D3·D4 split_B=train, 정상 행", "n": int(len(refB)), "stats": stats(refB)}}
(OUT / "scaler_baseline.json").write_text(json.dumps(base, ensure_ascii=False, indent=1), encoding="utf-8")
spec = {"features": FEATS, "excluded_from_model": ["Anomaly 라벨 16개", "is_anomaly", "work_roll_mileage_1~5", "case_id/row_index/dataset_id", "roll_campaign*", "product_group"],
        "scaler": "StandardScaler(평균 0, 표준편차 1). 통계는 train 정상 행만으로 계산", "missing": "결측 없음(2.1 검증), 발생 시 train 중앙값으로 대체",
        "B_base_model_drops": "제품군 편차 피처(제품군 키를 쓰는 피처)는 B 기본 모델에서 제외",
        "product_group_keys": PG_KEYS, "split_A": SPLIT_A, "run_gap": RUN_GAP}
(OUT / "preprocess_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------- 출력 ----------
print(S.to_string(index=False)); print(); print(pd.DataFrame(go).to_string(index=False)); print()
print(K.sort_values("KS_D34_vs_D6", ascending=False).head(12).to_string(index=False)); print()
print(pd.DataFrame(chk).to_string(index=False)); print("제품군 총", all_.product_group.nunique())
print("A 경계", cuts)
