"""3.1 후보 모델 예비 스크리닝 (검증 구간 valid 만 사용, test 는 열지 않는다).

실행: python 3.1_candidate_screening.py <CSV 폴더> <split_manifest.csv>
목적: SOA 초안의 후보 비교표에 넣을 '예비' 수치를 만든다. 최종 성능이 아니다(전처리·피처가 2.4·3.2 확정 전의 단순판).
입력 피처: 입력 51열 중 work_roll_mileage_1~5 제외 46열(G1 제안, K1 결정). 정답 라벨은 입력에 쓰지 않는다.
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 42
data_dir, manifest = Path(sys.argv[1]), Path(sys.argv[2])
OUT = Path("outputs/3.1"); OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(data_dir / "tcm5_dataset_3.csv")
m = pd.read_csv(manifest, low_memory=False); m = m[m.dataset_id == 3].reset_index(drop=True)
LABELS = [c for c in df.columns if c.startswith("Anomaly_")]
FEATS = [c for c in df.columns if c not in LABELS and not c.startswith("work_roll_mileage")]
y = df[LABELS].any(axis=1).to_numpy().astype(int)
sp = m["split_A"].to_numpy()
tr, va = sp == "train", sp == "valid"          # test 는 사용하지 않는다
X = df[FEATS].to_numpy(float)
sc = StandardScaler().fit(X[tr & (y == 0)])      # 정상 train 행으로만 스케일러 적합
Xs = sc.transform(X)

def feasible(y_true, score, rec=0.70, prec=0.30):
    p, r, t = precision_recall_curve(y_true, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    ok = (r >= rec) & (p >= prec)
    return float(f1[:-1].max()), bool(ok[:-1].any()), float(f1[:-1][ok[:-1]].max()) if ok[:-1].any() else None

rows = []
def run(name, kind, fit_pred):
    t0 = time.time(); s = fit_pred(); dt = time.time() - t0
    f1max, feas, f1_feas = feasible(y[va], s[va])
    rows.append({"모델": name, "구분": kind, "valid PR-AUC": round(average_precision_score(y[va], s[va]), 3),
                 "valid ROC-AUC": round(roc_auc_score(y[va], s[va]), 3), "valid F1 최대": round(f1max, 3),
                 "목표(R≥0.70,P≥0.30) 충족 임계값 존재": feas, "학습·추론 초": round(dt, 1)})
    print(rows[-1])

run("Dummy(무작위, 이상 비율)", "기준선", lambda: DummyClassifier(strategy="stratified", random_state=SEED).fit(X[tr], y[tr]).predict_proba(X)[:, 1])
run("Logistic Regression", "지도·기준선", lambda: LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xs[tr], y[tr]).predict_proba(Xs)[:, 1])
run("Random Forest", "지도", lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=2, random_state=SEED).fit(X[tr], y[tr]).predict_proba(X)[:, 1])
run("HistGradientBoosting", "지도", lambda: HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X)[:, 1])
run("Isolation Forest", "비지도(정상 학습)", lambda: -IsolationForest(n_estimators=300, random_state=SEED, n_jobs=2).fit(Xs[tr & (y == 0)]).score_samples(Xs))
run("LOF (novelty)", "비지도(정상 학습)", lambda: -LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=2).fit(Xs[tr & (y == 0)]).score_samples(Xs))
def ae():
    net = MLPRegressor(hidden_layer_sizes=(32, 12, 32), activation="relu", max_iter=200, random_state=SEED, early_stopping=True)
    net.fit(Xs[tr & (y == 0)], Xs[tr & (y == 0)])
    return ((net.predict(Xs) - Xs) ** 2).mean(axis=1)
run("Autoencoder (sklearn MLP)", "비지도(정상 학습)", ae)

res = pd.DataFrame(rows); res.to_csv(OUT / "screening_valid.csv", index=False, encoding="utf-8-sig")
info = {"n_features": len(FEATS), "excluded": "work_roll_mileage_1~5, 라벨 16개", "train_rows": int(tr.sum()), "valid_rows": int(va.sum()),
        "valid_anomalies": int(y[va].sum()), "valid_prevalence": round(float(y[va].mean()), 4), "test_used": False}
(OUT / "screening_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
print(info)
