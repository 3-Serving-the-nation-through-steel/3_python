"""[후보 3] 제품 조건 기대값 대비 비율 — 검증(valid)과 견고성 점검 (참고 · 승인 전)
사용법: python candidate3_check.py <cases_r2.csv> <pre.json> <v0.2 폴더> [출력 폴더]
점검: ① 시험 예측 파일 저장(원인 분석·형식 점검용) ② seed 3개 ③ 기대값 모델 설정(차수·alpha) 민감도 ④ 제품군 통째로 빼고 맞히기(학습 24개 제품군 4묶음) ⑤ 기대값 모델이 처음 보는 제품군의 정상 값을 얼마나 맞추나 ⑥ 작업 롤 단독 라벨 재현율(팀 258건 기준)
선택 근거는 valid(D5)와 학습 구간 점검뿐이다. 시험 값은 참고로만 적는다.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_curve, average_precision_score, r2_score
from sklearn.model_selection import GroupKFold
cases, prej, v02 = sys.argv[1], sys.argv[2], Path(sys.argv[3]); OUT = Path(sys.argv[4] if len(sys.argv) > 4 else "outputs"); OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(cases, low_memory=False, dtype={"split_A": str, "split_B": str}); BASE = json.load(open(prej))["features"]; y = d.is_anomaly.astype(int).to_numpy(); col = "split_B"
V = ["reduction", "force", "torque", "motor_power", "roll_speed", "gap"]; PV = [f"{v}_{s}" for v in V for s in range(1, 6)]; SPEC = ["thickness_entry", "thickness_exit", "width", "ys_entry", "ys_exit"]
tr, va, te = [(d[col] == k).to_numpy() for k in ("train", "valid", "test")]; nm = tr & (y == 0)
X0 = d[BASE].copy()
for s in range(1, 6): X0[f"pw_per_tq_speed_{s}"] = d[f"motor_power_{s}"] / (d[f"torque_{s}"] * d[f"roll_speed_{s}"]); X0[f"tq_per_force_{s}"] = d[f"torque_{s}"] / d[f"force_{s}"]
L = np.log(d[SPEC].clip(lower=1e-6)).to_numpy()
def pick(yv, sv):
    p, r, t = precision_recall_curve(yv, sv); p, r = p[:-1], r[:-1]; f1 = 2 * p * r / np.clip(p + r, 1e-12, None); ok = (r >= .7) & (p >= .3); i = np.argmax(np.where(ok, f1, -1)) if ok.any() else np.argmax(f1); return float(t[i]), bool(ok.any())
def expect(fit_mask, degree=2, alpha=1.0):
    R = {}
    for c in PV: mdl = make_pipeline(StandardScaler(), PolynomialFeatures(degree), Ridge(alpha=alpha)).fit(L[fit_mask], np.log(d.loc[fit_mask, c].clip(lower=1e-9))); R[c] = mdl.predict(L)
    return R
def ratios(E): return pd.DataFrame({f"exp_{c}": d[c].to_numpy() / np.exp(E[c]) for c in PV}, index=d.index)
def fit_eval(X, seed=42, trm=tr, vam=va, tem=te):
    m = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(X[trm], y[trm]); s = m.predict_proba(X)[:, 1]; th, feas = pick(y[vam], s[vam]); pr = s >= th
    tp = int((pr[tem] & (y[tem] == 1)).sum()); fp = int((pr[tem] & (y[tem] == 0)).sum()); fn = int(y[tem].sum()) - tp; return dict(valid_PR_AUC=round(average_precision_score(y[vam], s[vam]), 4), valid_Recall=round(float((pr[vam] & (y[vam] == 1)).sum() / y[vam].sum()), 4), 임계값=round(th, 4), Recall=round(tp / (tp + fn), 4), Precision=round(tp / max(tp + fp, 1), 4), PR_AUC=round(average_precision_score(y[tem], s[tem]), 4), TP=tp, FP=fp, FN=fn), s, pr, m
rows = []
# ① 기준 설정 + 예측 저장 + ⑥ 작업 롤 단독
E = expect(nm); X3 = pd.concat([X0, ratios(E)], axis=1); Xn = X3.to_numpy(float); r, s, pr, m = fit_eval(Xn); rows.append(dict(점검="기준(seed 42, 2차 다항, alpha 1)", **r))
pd.DataFrame({"case_id": d.case_id[te].to_numpy(), "score": np.round(s[te], 6), "pred_label": pr[te].astype(int)}).to_csv(OUT / "cand3_pred_B_test.csv", index=False, encoding="utf-8")
imp = pd.Series(m.feature_importances_, index=X3.columns).sort_values(ascending=False); imp.head(15).to_csv(OUT / "cand3_feature_importance_top15.csv", header=["중요도"], encoding="utf-8-sig")
at = d.anomaly_type.fillna(""); single = lambda k: te & at.str.fullmatch(rf"{k}_\d").to_numpy(); out = []
P2 = pd.read_csv(v02 / "RFbaseline_v0.2_B.csv"); p2 = pd.Series(P2.pred_label.to_numpy(), index=P2.case_id)
for nmk, k in (("작업 롤 단독", "WorkRoll"), ("전동기 단독", "Electric"), ("베어링 단독", "Bearing")):
    m_ = single(k); ids = d.case_id[m_]; out.append(dict(유형=nmk, n=int(m_.sum()), v02_탐지=int(p2.reindex(ids).sum()), cand3_탐지=int(pr[m_].sum())))
m_ = te & (at == "Reduction").to_numpy(); out.append(dict(유형="압하율 단독", n=int(m_.sum()), v02_탐지=int(p2.reindex(d.case_id[m_]).sum()), cand3_탐지=int(pr[m_].sum()))); pd.DataFrame(out).to_csv(OUT / "cand3_single_label_recall.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(out), flush=True)
# ② seed
for sd in (7, 2026):
    r, *_ = fit_eval(Xn, seed=sd); rows.append(dict(점검=f"seed {sd}", **r)); print(rows[-1], flush=True)
# ③ 기대값 모델 설정
for deg, al in ((1, 1.0), (2, 10.0), (3, 1.0)):
    E2 = expect(nm, deg, al); r, *_ = fit_eval(pd.concat([X0, ratios(E2)], axis=1).to_numpy(float)); rows.append(dict(점검=f"기대값 모델 차수 {deg}, alpha {al}", **r)); print(rows[-1], flush=True)
# ⑤ 기대값 모델이 처음 보는 제품군 정상 값을 맞히는 정도(R², 실제/예측 비율의 표준편차)
un = ~d.product_id.isin(set(d.loc[tr, "product_id"])).to_numpy(); chk = []
for nmk, mk in (("D5 정상(전부 처음 보는 제품군)", va & (y == 0)), ("D6 정상 중 처음 보는 제품군", te & (y == 0) & un), ("D6 정상 중 익숙한 제품군", te & (y == 0) & ~un), ("학습 정상(참고)", nm)):
    rr = [r2_score(np.log(d.loc[mk, c].clip(lower=1e-9)), E[c][mk]) for c in PV]; rt = [float((d.loc[mk, c] / np.exp(E[c][mk])).std()) for c in PV]; chk.append(dict(구간=nmk, 코일수=int(mk.sum()), R2_평균=round(float(np.mean(rr)), 4), 실제대예측비_표준편차_평균=round(float(np.mean(rt)), 4)))
pd.DataFrame(chk).to_csv(OUT / "cand3_expected_value_fit.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(chk), flush=True)
# ④ 제품군 묶음 빼기 (학습 구간 안, 기대값 모델도 묶음 안에서 다시 학습)
idx = np.flatnonzero(tr); gk = GroupKFold(n_splits=4); res = {"v0.2 56열": [], "후보 3": []}; oof = {k: np.zeros(len(d)) for k in res}
for a, b in gk.split(idx, groups=d.product_id.to_numpy()[idx]):
    fa = np.zeros(len(d), bool); fa[idx[a]] = True; fb = np.zeros(len(d), bool); fb[idx[b]] = True; fn_ = fa & (y == 0)
    for k, X in (("v0.2 56열", X0.to_numpy(float)), ("후보 3", pd.concat([X0, ratios(expect(fn_))], axis=1).to_numpy(float))):
        mm = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=42).fit(X[fa], y[fa]); sc = mm.predict_proba(X)[:, 1]; res[k].append(average_precision_score(y[fb], sc[fb]))
rows += [dict(점검=f"제품군 묶음 빼기 4묶음 PR-AUC · {k}", valid_PR_AUC=round(float(np.mean(v)), 4), 비고=f"묶음별 {', '.join(f'{x:.3f}' for x in v)}") for k, v in res.items()]; print(rows[-2:], flush=True)
pd.DataFrame(rows).to_csv(OUT / "cand3_robustness.csv", index=False, encoding="utf-8-sig")
