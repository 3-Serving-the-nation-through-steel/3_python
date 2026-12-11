"""12/7 ② 기준선 모델 비교 + ④ 평가 B 개선 후보 (참고 · 승인 전)
사용법: python baseline_compare.py <cases_r2.csv> <pre.json> <v0.1 폴더> <v0.2 폴더> [출력 폴더]
공통 약속: 분할 = 공식 split_manifest(r2)  /  RF 설정 = v0.2 그대로(300그루·balanced_subsample·leaf 2·seed 42)  /  바꾸는 것은 입력 열 또는 임계값 규칙뿐.
임계값은 모든 모델에서 valid 로만 고른다: Recall≥0.70·Precision≥0.30 만족 점 중 F1 최대, 없으면 F1 최대('목표 미달'). test 는 모델마다 1회만 채점한다.
B 개선 후보는 valid(D5)로 순위를 매기고, test 는 참고로 같이 적는다(test 를 보고 고르지 않는다).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_curve, average_precision_score
cases, prej, v01, v02 = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]); OUT = Path(sys.argv[5] if len(sys.argv) > 5 else "outputs"); OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(cases, low_memory=False, dtype={"split_A": str, "split_B": str}); BASE = json.load(open(prej))["features"]; y = d.is_anomaly.astype(int).to_numpy()
V = ["reduction", "force", "torque", "motor_power", "roll_speed", "gap"]; PV = [f"{v}_{s}" for v in V for s in range(1, 6)]; SPEC = ["thickness_entry", "thickness_exit", "width", "ys_entry", "ys_exit"]
TYPES = {"압하율": "Reduction", "전동기": "Electric", "베어링": "Bearing", "작업 롤": "WorkRoll"}; ty = {k: d.anomaly_type.fillna("").str.contains(v).to_numpy() for k, v in TYPES.items()}
def pick(yv, sv, rmin=.7, pmin=.3):
    p, r, t = precision_recall_curve(yv, sv); p, r = p[:-1], r[:-1]; f1 = 2 * p * r / np.clip(p + r, 1e-12, None); ok = (r >= rmin) & (p >= pmin); i = np.argmax(np.where(ok, f1, -1)) if ok.any() else np.argmax(f1); return float(t[i]), bool(ok.any())
def physics(X):
    for s in range(1, 6): X[f"pw_per_tq_speed_{s}"] = d[f"motor_power_{s}"] / (d[f"torque_{s}"] * d[f"roll_speed_{s}"]); X[f"tq_per_force_{s}"] = d[f"torque_{s}"] / d[f"force_{s}"]
    return X
def ratio(col):
    med = d[(d[col] == "train") & (y == 0)].groupby("product_id")[PV].median(); M = med.reindex(d.product_id); has = M.notna().all(axis=1).to_numpy(); R = pd.DataFrame(index=d.index)
    for c in PV: R[f"ratio_{c}"] = np.where(has, d[c].to_numpy() / M[c].to_numpy(), 1.0)
    return R
def feats(col, sch):  # v0.2 와 같은 입력
    X = d[BASE].copy()
    if sch == "A": X = pd.concat([X, ratio(col)], axis=1)
    return physics(X)
def evaluate(sch, name, score, mask, rmin=.7, note=""):
    col = f"split_{sch}"; tr, va, te = [(d[col] == k).to_numpy() for k in ("train", "valid", "test")]; th, feas = pick(y[va], score[va], rmin); pr = score >= th
    tp = int((pr[te] & (y[te] == 1)).sum()); fp = int((pr[te] & (y[te] == 0)).sum()); fn = int(y[te].sum()) - tp; R = tp / (tp + fn); P = tp / max(tp + fp, 1); ap = average_precision_score(y[te], score[te]); vtp = int((pr[va] & (y[va] == 1)).sum())
    met = (R >= .7 and P >= .3) if sch == "A" else (R >= .7 and ap >= .2)
    row = dict(평가=sch, 모델=name, 임계값=round(th, 4), valid_목표가능=feas, valid_Recall=round(vtp / y[va].sum(), 4), valid_PR_AUC=round(average_precision_score(y[va], score[va]), 4), Recall=round(R, 4), Precision=round(P, 4), F1=round(2 * P * R / max(P + R, 1e-12), 4), PR_AUC=round(ap, 4), TP=tp, FP=fp, FN=fn, 목표판정="달성" if met else "미달", 비고=note)
    for k in TYPES: m = te & ty[k]; row[f"재현율_{k}"] = round(float((pr & m).sum() / max(m.sum(), 1)), 3); row[f"n_{k}"] = int(m.sum())
    if sch == "B":
        tr_groups = set(d.loc[tr, "product_id"]); un = te & ~d.product_id.isin(tr_groups).to_numpy(); se = te & ~un
        for nm, m in (("처음 보는 제품군", un), ("익숙한 제품군", se)): row[f"재현율_{nm}"] = round(float((pr & m & (y == 1)).sum() / max((m & (y == 1)).sum(), 1)), 3); row[f"오탐_{nm}"] = int((pr & m & (y == 0)).sum())
    print(sch, name, {k: row[k] for k in ("Recall", "Precision", "PR_AUC", "valid_PR_AUC", "목표판정")}, flush=True); return row
rows = []; rng = np.random.default_rng(42)
def rf(): return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=42)
Z = {}
for sch in ("A", "B"):
    col = f"split_{sch}"; tr, va, te = [(d[col] == k).to_numpy() for k in ("train", "valid", "test")]; nm = tr & (y == 0)
    # 1 Dummy
    rows.append(dict(평가=sch, 모델="Dummy-전부 정상", Recall=0.0, Precision=0.0, F1=0.0, PR_AUC=round(float(y[te].mean()), 4), TP=0, FP=0, FN=int(y[te].sum()), 목표판정="미달", 비고="항상 정상 → 이상 0건 탐지(PR-AUC는 이상 비율)"))
    rows.append(evaluate(sch, "Dummy-무작위 점수", rng.random(len(d)), None, note="점수를 무작위로 줌(운에 맡김)"))
    # 2 Z-score
    mu, sd = d.loc[nm, PV].mean(), d.loc[nm, PV].std()
    zg = ((d[PV] - mu) / sd).abs().max(axis=1).to_numpy(); rows.append(evaluate(sch, "Z-score(전체 정상 기준)", zg, None, note="30개 센서 변수 중 최대 |z|"))
    g = d.loc[nm].groupby("product_id")[PV]; gm, gs, gn = g.mean(), g.std(), g.size(); okg = gn[gn >= 30].index; M_ = gm.reindex(d.product_id).to_numpy(); S_ = gs.reindex(d.product_id).to_numpy(); has = d.product_id.isin(okg).to_numpy(); M_[~has] = mu.to_numpy(); S_[~has] = sd.to_numpy()
    zp = np.abs((d[PV].to_numpy() - M_) / S_).max(axis=1); rows.append(evaluate(sch, "Z-score(제품군 정상 기준)", zp, None, note="제품군별 정상 평균·표준편차, 30건 미만이면 전체 정상"))
    # 3 Isolation Forest (정상만 학습)
    X = feats(col, sch).to_numpy(float); iso = IsolationForest(n_estimators=300, random_state=42, n_jobs=-1).fit(X[nm]); si = -iso.score_samples(X); rows.append(evaluate(sch, "Isolation Forest(정상만 학습)", si, None, note="v0.2 입력 열 사용, 정상 코일로만 학습"))
    # 4 RF v0.1 / v0.2 (공식 예측 파일)
    for tag, folder in (("RF v0.1(공식)", v01), ("RF v0.2(승인 전)", v02)):
        P = pd.read_csv(folder / f"RFbaseline_{'v0.1' if 'v0.1' in tag else 'v0.2'}_{sch}.csv", encoding="utf-8-sig"); sc = np.full(len(d), np.nan); idx = pd.Series(np.arange(len(d)), index=d.case_id); sc[idx.loc[P.case_id].to_numpy()] = P.score.to_numpy()
        yt = y[te]; ps = pd.Series(P.pred_label.to_numpy(), index=P.case_id).reindex(d.case_id[te]).to_numpy(); tp = int(((ps == 1) & (yt == 1)).sum()); fp = int(((ps == 1) & (yt == 0)).sum()); fn = int(yt.sum()) - tp; R = tp / (tp + fn); Pq = tp / (tp + fp); ap = average_precision_score(yt, sc[te])
        vv = None
        row = dict(평가=sch, 모델=tag, Recall=round(R, 4), Precision=round(Pq, 4), F1=round(2 * Pq * R / (Pq + R), 4), PR_AUC=round(ap, 4), TP=tp, FP=fp, FN=fn, 목표판정="달성" if ((R >= .7 and Pq >= .3) if sch == "A" else (R >= .7 and ap >= .2)) else "미달", 비고="공식 예측 파일 그대로(임계값도 파일 기준)")
        pr = np.zeros(len(d), bool); pr[te] = ps == 1
        for k in TYPES: m = te & ty[k]; row[f"재현율_{k}"] = round(float((pr & m).sum() / max(m.sum(), 1)), 3); row[f"n_{k}"] = int(m.sum())
        if sch == "B":
            tr_groups = set(d.loc[tr, "product_id"]); un = te & ~d.product_id.isin(tr_groups).to_numpy(); se = te & ~un
            for nn, m in (("처음 보는 제품군", un), ("익숙한 제품군", se)): row[f"재현율_{nn}"] = round(float((pr & m & (y == 1)).sum() / max((m & (y == 1)).sum(), 1)), 3); row[f"오탐_{nn}"] = int((pr & m & (y == 0)).sum())
        rows.append(row)
    if sch == "A": continue
    # ===== 평가 B 개선 후보 (RF v0.2 B = 56열 기준에서 하나씩 바꿈)
    X0 = feats(col, "B"); m0 = rf().fit(X0.to_numpy(float)[tr], y[tr]); s0 = m0.predict_proba(X0.to_numpy(float))[:, 1]
    rows.append(evaluate("B", "[후보 0] v0.2 재현(기준)", s0, None, note="rf_v02.py 와 같은 56열"))
    rows.append(evaluate("B", "[후보 1] 임계값: Recall 하한 0.75", s0, None, rmin=.75, note="입력·모델 그대로, valid 에서 Recall≥0.75·Precision≥0.30 중 F1 최대"))
    # 후보 2 세트별 중앙값 정규화(분포 차이)
    R2 = pd.DataFrame(index=d.index)
    for c in PV: R2[f"setnorm_{c}"] = d[c] / d.groupby(d.case_id.str[:2])[c].transform("median")
    X2 = pd.concat([X0, R2], axis=1); m2 = rf().fit(X2.to_numpy(float)[tr], y[tr]); rows.append(evaluate("B", "[후보 2] 세트별 중앙값 정규화(분포 차이)", m2.predict_proba(X2.to_numpy(float))[:, 1], None, note="각 세트 전체 중앙값 대비 30열 추가(라벨 안 씀)"))
    # 후보 3 제품 조건 기대값 대비(새 제품군)
    L = np.log(d[SPEC].clip(lower=1e-6)); R3 = pd.DataFrame(index=d.index)
    for c in PV:
        mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)).fit(L[nm].to_numpy(), np.log(d.loc[nm, c].clip(lower=1e-9))); R3[f"exp_{c}"] = d[c] / np.exp(mdl.predict(L.to_numpy()))
    X3 = pd.concat([X0, R3], axis=1); m3 = rf().fit(X3.to_numpy(float)[tr], y[tr]); rows.append(evaluate("B", "[후보 3] 제품 조건 기대값 대비 비율(새 제품군)", m3.predict_proba(X3.to_numpy(float))[:, 1], None, note="두께·폭·항복강도로 정상 값을 예측한 뒤 실제/예측 30열 추가"))
    # 후보 4 Lag (직전 코일)
    PH = [c for c in X0.columns if c.startswith(("pw_per", "tq_per"))] + [f"force_{s}" for s in range(1, 6)]; grp = d.case_id.str[:2]; R4 = pd.DataFrame(index=d.index)
    for c in PH:
        pv = X0[c].groupby(grp).shift(1); R4[f"lag1_{c}"] = pv.fillna(X0[c]); R4[f"d1_{c}"] = X0[c] - R4[f"lag1_{c}"]; R4[f"ma3_{c}"] = X0[c].groupby(grp).transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).fillna(X0[c])
    X4 = pd.concat([X0, R4], axis=1); m4 = rf().fit(X4.to_numpy(float)[tr], y[tr]); rows.append(evaluate("B", "[후보 4] 직전 코일(Lag) 특징", m4.predict_proba(X4.to_numpy(float))[:, 1], None, note="직전 값·변화량·직전 3코일 평균 45열 추가(같은 세트 안 과거만)"))
    X5 = pd.concat([X0, R2, R3, R4], axis=1); m5 = rf().fit(X5.to_numpy(float)[tr], y[tr]); s5 = m5.predict_proba(X5.to_numpy(float))[:, 1]; rows.append(evaluate("B", "[후보 5] 후보 2+3+4 모두", s5, None, note="세 가지 입력을 모두 추가"))
T = pd.DataFrame(rows); T.to_csv(OUT / "baseline_compare_all.csv", index=False, encoding="utf-8-sig"); print(T[["평가", "모델", "Recall", "Precision", "PR_AUC", "valid_PR_AUC", "목표판정"]].to_string())
