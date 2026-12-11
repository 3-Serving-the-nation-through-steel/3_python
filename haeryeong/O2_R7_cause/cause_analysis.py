"""O.2 오탐·미탐 원인 분석 → 교육 트랙 인계 파일 생성기.
사용법: python cause_analysis.py <CSV 폴더> <split_manifest.csv> --pred A=<A예측.csv>,B=<B예측.csv> --thr A=<임계값>,B=<임계값> --tag <v0.2 또는 DRYRUN_v0.1> [--out 폴더]
입력 예측 CSV 열: case_id, score, pred_label.  v0.2 예측 파일이 오면 같은 명령으로 인계본을 만든다.
출력: handoff_<tag>.csv (인계 형식: case_id, eval_scheme, 유형, 결과, score, 임계값과의 차이, 원인 한 줄, 교육 활용 제안 + 근거 열), cause_summary_<tag>.csv
원인 한 줄은 '데이터가 보여 주는 설명'이며 실제 원인의 증명이 아니다(공통 규칙). 기준값 = 그 평가의 학습 정상 코일의 제품군별 평균·표준편차(30건 미만이면 전체 정상).
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
from common import load, types_of
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("manifest"); ap.add_argument("--pred", required=True); ap.add_argument("--thr", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", default="outputs"); a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
pred = dict(p.split("=") for p in a.pred.split(",")); thr = {k: float(v) for k, v in (p.split("=") for p in a.thr.split(","))}
A = load(a.data, a.manifest); L = [c for c in A if c.startswith("Anomaly_")]
VK = {"reduction": "압하율", "roll_speed": "롤 속도", "force": "압연력", "torque": "토크", "gap": "롤 간격", "motor_power": "모터 전력"}; V = [f"{b}_{k}" for b in VK for k in range(1, 6)]
TYK = {"Electric": "전동기", "Bearing": "베어링", "WorkRoll": "작업 롤"}
for k in range(1, 6): m = A[f"work_roll_mileage_{k}"]; reset = (m.diff() < 0) | (A.dataset_id != A.dataset_id.shift()); A[f"since_{k}"] = A.groupby(reset.cumsum()).cumcount()
rows = []
for ev, col, ds, trs in (("A", "split_A", [3], [3]), ("B", "split_B", [6], [3, 4])):
    if ev not in pred: continue
    tr = A[A[col].eq("train") & A.dataset_id.isin(trs) & (A.y == 0)]; mu = tr.groupby("product_group")[V].mean(); sd = tr.groupby("product_group")[V].std(); n = tr.groupby("product_group").size(); ok = n[n >= 30].index
    gm, gs, gmed = tr[V].mean(), tr[V].std(), tr.groupby("product_group")[V].median()
    P = pd.read_csv(pred[ev], encoding="utf-8-sig"); T = A[A[col].eq("test") & A.dataset_id.isin(ds)].set_index("case_id").loc[P.case_id].reset_index(); T["score"] = P.score.to_numpy(); T["pred"] = P.pred_label.to_numpy(); T["pos"] = np.arange(len(T))
    seen = T.product_group.isin(ok).to_numpy(); M_ = mu.reindex(T.product_group).to_numpy(); S_ = sd.reindex(T.product_group).to_numpy(); M_[~seen] = gm.to_numpy(); S_[~seen] = gs.to_numpy()
    Z = (T[V].to_numpy() - M_) / np.where(S_ < 1e-9, 1, S_); Z = pd.DataFrame(Z, columns=V); MD = gmed.reindex(T.product_group).to_numpy(); MD[~seen] = tr[V].median().to_numpy(); REL = pd.DataFrame(T[V].to_numpy() / MD - 1, columns=V)
    y = T.y.to_numpy(); p = T.pred.to_numpy(); y_ = y.copy(); run = np.zeros(len(T), int)
    for i in range(len(T)): run[i] = (run[i - 1] + 1 if i and y[i - 1] and y[i] else 1) if y[i] else 0
    for i in np.flatnonzero(((y == 1) & (p == 0)) | ((y == 0) & (p == 1))):
        r = T.iloc[i]; lab = [c.replace("Anomaly_", "") for c in L if r[c]]; fn = y[i] == 1
        if fn:
            st = [int(t.split("_")[1]) for t in lab if "_" in t]; cand = [f"{b}_{k}" for k in (st or range(1, 6)) for b in (VK if st else ["reduction"])]
            ty = "+".join(("압하율" if t == "Reduction" else f"{TYK[t.split('_')[0]]}(스탠드 {t.split('_')[1]})") for t in lab)
        else: cand = V; ty = "정상"
        zz = Z.loc[i, cand]; v = zz.abs().idxmax(); zv = float(zz[v]); rv = float(REL.loc[i, v]); nm, stn = VK[v.rsplit("_", 1)[0]], v.rsplit("_", 1)[1]; d = float(r.score) - thr[ev]
        extra = []
        if fn and any(t.startswith("WorkRoll") for t in lab): k = int(next(t for t in lab if t.startswith("WorkRoll")).split("_")[1]); extra.append(f"롤 교체 후 {int(r[f'since_{k}']) + 1}번째 코일")
        if fn and run[i] >= 2: extra.append(f"연속 이상 {run[i]}번째 코일")
        if not seen[i]: extra.append("처음 보는 제품군(기준=전체 정상)")
        ex = (" · " + ", ".join(extra)) if extra else ""
        if fn: why = (f"{ty} 이상이지만 스탠드 {stn} {nm}이(가) 제품군 정상 대비 {rv * 100:+.0f}%(z {zv:+.1f})로 정상 범위 안이라 모델이 놓침" if abs(zv) < 2 else f"{ty} 이상이고 스탠드 {stn} {nm}이(가) 정상 대비 {rv * 100:+.0f}%(z {zv:+.1f}) 벗어났지만 점수 {r.score:.3f}가 임계값 {thr[ev]:.3f}에 못 미침")
        else: why = f"정상 코일이지만 스탠드 {stn} {nm}이(가) 제품군 정상 대비 {rv * 100:+.0f}%(z {zv:+.1f}) 벗어나 이상으로 표시됨"
        tip = (f"비교 화면에서 스탠드 {stn} {nm}를 정상 사례와 나란히 보고 '이 정도 차이면 이상인가' 묻는 문항" if fn else f"'AI 표시 ≠ 실제 이상' 사례: 스탠드 {stn} {nm} 차이가 정상 범위 변동인지 확인하는 문항")
        rows.append(dict(case_id=r.case_id, eval_scheme=ev, 유형=ty, 결과="미탐" if fn else "오탐", score=round(float(r.score), 4), 임계값과의_차이=round(d, 4), 원인_한줄=why + ex, 교육_활용_제안=tip, 근거_변수=v, z값=round(zv, 2), 단서=("약함(|z|<2)" if abs(zv) < 2 else "있음(|z|≥2)"), 제품군=("익숙한" if seen[i] else "처음 보는")))
H = pd.DataFrame(rows); H.to_csv(OUT / f"handoff_{a.tag}.csv", index=False, encoding="utf-8-sig")
S = H.assign(대표유형=H.유형.str.replace(r"\(스탠드 \d\)", "", regex=True).str.split("+").str[0]).groupby(["eval_scheme", "결과", "대표유형", "단서"]).size().rename("건수").reset_index(); S.to_csv(OUT / f"cause_summary_{a.tag}.csv", index=False, encoding="utf-8-sig"); print(S.to_string())
print(H.groupby(["eval_scheme", "결과"]).size())
