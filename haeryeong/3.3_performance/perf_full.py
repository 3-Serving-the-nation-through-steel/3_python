"""3.3 성능 평가 상세 — 혼동행렬 · PR 곡선 · 임계값 민감도 · 신뢰구간 · 유형/제품군/시점별 (공식 v0.1 · v0.2 + 참고 후보 3)
사용법: python perf_full.py <cases_r2.csv> <split_manifest.csv> <v0.1 폴더> <v0.2 폴더> <v0.2 valid 점수 폴더> <후보3 예측 B csv> [출력 폴더]
규칙: 임계값은 valid 에서 정한 공식 값 그대로. 임계값을 움직인 표는 민감도 설명용이며, test 를 보고 임계값·모델을 바꾸지 않는다. 시험은 1회 채점.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
GREEN, RED, INK, GREY, BLUE, GOLD = "#225E59", "#AC4E43", "#252E2D", "#8A9490", "#2F6DB5", "#D79B3A"
cases, man, v01, v02, vdir, c3p = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]; OUT = Path(sys.argv[7] if len(sys.argv) > 7 else "full"); OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(cases, low_memory=False, dtype={"split_A": str, "split_B": str}); d["y"] = d.is_anomaly.astype(int); d = d.set_index("case_id", drop=False); M = pd.read_csv(man, low_memory=False).set_index("case_id")
at = d.anomaly_type.fillna("")
for k in range(1, 6): m = d[f"work_roll_mileage_{k}"]; reset = (m.diff() < 0) | (d.case_id.str[:2] != d.case_id.str[:2].shift()); d[f"since_{k}"] = d.groupby(reset.cumsum()).cumcount()
meta1 = json.load(open(v01 / "RFbaseline_v0.1_metadata.json", encoding="utf-8")); th1 = {m["experiment"]: m["threshold_from_valid"] for m in meta1["metrics"]}
MOD = {}
for tag, f, thr in (("v0.1", v01, th1), ("v0.2", v02, {e: json.load(open(v02 / f"RFbaseline_v0.2_{e}.json", encoding="utf-8"))["threshold"] for e in "AB"})):
    for ev in "AB":
        T = pd.read_csv(f / f"RFbaseline_{tag}_{ev}.csv", encoding="utf-8-sig"); T["y"] = d.loc[T.case_id, "y"].to_numpy(); T["pred"] = T.pred_label.to_numpy()
        V = pd.read_csv(v01 / f"RFbaseline_v0.1_{ev}_valid.csv", encoding="utf-8-sig").rename(columns={"true_label": "y", "pred_label": "pred"}) if tag == "v0.1" else pd.read_csv(vdir / f"valid_scores_{ev}.csv"); V = V.copy()
        th_ = thr[ev]
        if tag == "v0.2":
            p_, r_, t_ = precision_recall_curve(V.y, V.score); p_, r_ = p_[:-1], r_[:-1]; f_ = 2 * p_ * r_ / np.clip(p_ + r_, 1e-12, None); ok_ = (r_ >= .7) & (p_ >= .3); i_ = int(np.argmax(np.where(ok_, f_, -1))) if ok_.any() else int(np.argmax(f_)); th_ = float(t_[i_]); V["pred"] = (V.score >= th_).astype(int)
        MOD[(tag, ev)] = dict(T=T, V=V, th=th_)
C3 = pd.read_csv(c3p); C3["y"] = d.loc[C3.case_id, "y"].to_numpy(); C3["pred"] = C3.pred_label.to_numpy(); MOD[("후보3(참고)", "B")] = dict(T=C3, V=None, th=None)
def cm(y, p): tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum()); return tp, fp, fn, tn
# ---- 1 혼동행렬
rows = []
for (tag, ev), o in MOD.items():
    y = o["T"].y.to_numpy(); p = o["T"].pred.to_numpy(); s = o["T"].score.to_numpy(); tp, fp, fn, tn = cm(y, p); R = tp / (tp + fn); P = tp / max(tp + fp, 1); ap = average_precision_score(y, s); met = (R >= .7 and P >= .3) if ev == "A" else (R >= .7 and ap >= .2)
    rows.append(dict(모델=tag, 평가=ev, 임계값=None if o["th"] is None else round(o["th"], 6), 행수=len(y), 이상=int(y.sum()), TP=tp, FP=fp, FN=fn, TN=tn, Recall=round(R, 4), Precision=round(P, 4), F1=round(2 * P * R / (P + R), 4), PR_AUC=round(ap, 4), ROC_AUC=round(roc_auc_score(y, s), 4), 오탐률=round(fp / (fp + tn), 4), 미탐률=round(fn / (tp + fn), 4), 정상_맞힘률=round(tn / (tn + fp), 4), 목표판정="달성" if met else "미달"))
CMT = pd.DataFrame(rows); CMT.to_csv(OUT / "full1_confusion.csv", index=False, encoding="utf-8-sig"); print(CMT.to_string())
fig, ax = plt.subplots(2, 2, figsize=(8.6, 7.4))
for i, tag in enumerate(("v0.1", "v0.2")):
    for j, ev in enumerate("AB"):
        r = CMT[(CMT.모델 == tag) & (CMT.평가 == ev)].iloc[0]; c = np.array([[r.TN, r.FP], [r.FN, r.TP]]); a = ax[i, j]; a.imshow(np.array([[0, 1], [1, 0]]) * 0 + c / c.sum(1, keepdims=True), cmap="Greens", vmin=0, vmax=1)
        for u in range(2):
            for w in range(2): a.text(w, u, f"{c[u, w]:,}\n({c[u, w] / c[u].sum() * 100:.1f}%)", ha="center", va="center", fontsize=12, color="white" if c[u, w] / c[u].sum() > .55 else INK, weight="bold" if (u != w) else "normal")
        a.set_xticks([0, 1], ["예측 정상", "예측 이상"]); a.set_yticks([0, 1], ["실제 정상", "실제 이상"]); a.set_title(f"{tag} · 평가 {ev} (임계값 {r.임계값:.3f})\nRecall {r.Recall:.3f} · Precision {r.Precision:.3f}", fontsize=9.5)
fig.suptitle("혼동행렬 (시험 구간 · 괄호 = 실제 행 기준 비율)", fontsize=11); fig.tight_layout(); fig.savefig(OUT / "full_fig1_confusion.png", dpi=190); plt.close(fig)
# ---- 2 PR 곡선
fig, ax = plt.subplots(1, 2, figsize=(10, 4.1))
for j, ev in enumerate("AB"):
    a = ax[j]
    for tag, col, ls in (("v0.1", GREY, "-"), ("v0.2", GREEN, "-"), ("후보3(참고)", BLUE, "--")):
        if (tag, ev) not in MOD: continue
        T = MOD[(tag, ev)]["T"]; p, r, _ = precision_recall_curve(T.y, T.score); ap = average_precision_score(T.y, T.score); a.plot(r, p, color=col, ls=ls, lw=1.8, label=f"{tag} (PR-AUC {ap:.3f})"); rr = CMT[(CMT.모델 == tag) & (CMT.평가 == ev)].iloc[0]; a.scatter([rr.Recall], [rr.Precision], color=col, s=42, zorder=5, edgecolor="white")
    a.axhline(MOD[("v0.1", ev)]["T"].y.mean(), color="gray", ls=":", lw=1, label="무작위 수준(이상 비율)"); a.axvline(.7, color=RED, ls=":", lw=1); a.text(.705, .02, "Recall 0.70", color=RED, fontsize=7.5)
    if ev == "A": a.axhline(.3, color=GOLD, ls=":", lw=1); a.text(.02, .31, "Precision 0.30", color=GOLD, fontsize=7.5)
    a.set_xlabel("Recall"); a.set_ylabel("Precision"); a.set_title(f"평가 {ev} PR 곡선 (점 = 공식 임계값)", fontsize=10); a.legend(fontsize=7.5, loc="lower left"); a.set_ylim(0, 1.03); a.set_xlim(0, 1.0)
fig.tight_layout(); fig.savefig(OUT / "full_fig2_pr.png", dpi=190); plt.close(fig)
# ---- 3 임계값 민감도 (valid + test)
rows = []
for (tag, ev), o in MOD.items():
    if o["V"] is None: continue
    for nm, df in (("valid", o["V"]), ("test", o["T"])):
        y = df.y.to_numpy(); s = df.score.to_numpy()
        for dd in (-.10, -.05, 0, .05, .10):
            p = (df.pred.to_numpy() == 1) if dd == 0 else (s >= o["th"] + dd); tp, fp, fn, tn = cm(y, p.astype(int)); rows.append(dict(모델=tag, 평가=ev, 구간=nm, 임계값이동=dd, 임계값=round(o["th"] + dd, 4), TP=tp, FP=fp, FN=fn, Recall=round(tp / (tp + fn), 4), Precision=round(tp / max(tp + fp, 1), 4), F1=round(2 * tp / max(2 * tp + fp + fn, 1), 4)))
S = pd.DataFrame(rows); S.to_csv(OUT / "full3_sensitivity.csv", index=False, encoding="utf-8-sig")
fig, ax = plt.subplots(2, 2, figsize=(10, 6.6)); ts = np.linspace(.02, .75, 74)
for j, ev in enumerate("AB"):
    o = MOD[("v0.2", ev)]
    for nm, df, ls in (("valid", o["V"], "--"), ("test", o["T"], "-")):
        y = df.y.to_numpy(); s = df.score.to_numpy(); R = []; P = []; F = []; FP = []; FN = []
        for t in ts: tp, fp, fn, tn = cm(y, (s >= t).astype(int)); R.append(tp / (tp + fn)); P.append(tp / max(tp + fp, 1)); F.append(2 * tp / max(2 * tp + fp + fn, 1)); FP.append(fp); FN.append(fn)
        ax[0, j].plot(ts, R, color=GREEN, ls=ls, label=f"Recall {nm}"); ax[0, j].plot(ts, P, color=RED, ls=ls, label=f"Precision {nm}"); ax[0, j].plot(ts, F, color=GREY, ls=ls, lw=1, label=f"F1 {nm}")
        if nm == "test": ax[1, j].plot(ts, FP, color=RED, label="오탐 건수"); ax[1, j].plot(ts, FN, color=GREEN, label="미탐 건수")
    for r_ in (0, 1): ax[r_, j].axvspan(o["th"] - .05, o["th"] + .05, color=GOLD, alpha=.2); ax[r_, j].axvline(o["th"], color="k", ls="--", lw=.8)
    ax[0, j].axhline(.7, color="gray", ls=":", lw=.8); ax[0, j].set_title(f"v0.2 평가 {ev}: 임계값별 Recall·Precision·F1", fontsize=9.5); ax[0, j].legend(fontsize=6.5, ncol=2); ax[0, j].set_ylim(0, 1.03); ax[1, j].set_title("임계값별 오탐·미탐 건수(시험)", fontsize=9.5); ax[1, j].set_xlabel("임계값"); ax[1, j].legend(fontsize=7)
    if ev == "B": ax[1, j].set_ylim(0, 2500)
fig.suptitle("임계값 민감도 (노란 띠 = 공식 임계값 ±0.05, 점선 = 공식 임계값)", fontsize=10.5); fig.tight_layout(); fig.savefig(OUT / "full_fig3_sensitivity.png", dpi=190); plt.close(fig)
# 임계값 선택 규칙 점검 (valid)
rows = []
for (tag, ev), o in MOD.items():
    if o["V"] is None: continue
    pmin = 0.0 if (tag == "v0.1" and ev == "B") else .3; y = o["V"].y.to_numpy(); s = o["V"].score.to_numpy(); p, r, t = precision_recall_curve(y, s); p, r = p[:-1], r[:-1]; f1 = 2 * p * r / np.clip(p + r, 1e-12, None); ok = (r >= .7) & (p >= pmin); i = int(np.argmax(np.where(ok, f1, -1))) if ok.any() else int(np.argmax(f1))
    vp = (o["V"].pred.to_numpy() == 1); tp, fp, fn, tn = cm(y, vp.astype(int)); rows.append(dict(모델=tag, 평가=ev, 공식임계값=round(o["th"], 6), 선택규칙="Recall≥0.70" if pmin == 0 else "Recall≥0.70·Precision≥0.30", valid_조건만족_후보수=int(ok.sum()), valid_Recall=round(tp / (tp + fn), 4), valid_Precision=round(tp / max(tp + fp, 1), 4), valid_F1=round(2 * tp / (2 * tp + fp + fn), 4), 규칙재계산_임계값=round(float(t[i]), 6), 규칙재계산_일치=("예" if abs(float(t[i]) - o["th"]) < 1e-5 else "아니오(점수 반올림 차이 가능)")))
pd.DataFrame(rows).to_csv(OUT / "full3b_rule_check.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).to_string())
# ---- 4 부트스트랩(롤 구간 단위)
rows = []; rng = np.random.default_rng(42)
for tag in ("v0.2",):
    for ev in "AB":
        T = MOD[(tag, ev)]["T"]; camp = M.loc[T.case_id, "roll_campaign"].to_numpy(); ids = np.unique(camp); by = {c: np.flatnonzero(camp == c) for c in ids}; y = T.y.to_numpy(); pr = T.pred.to_numpy(); sc = T.score.to_numpy(); out = []
        for _ in range(1000):
            ii = np.concatenate([by[c] for c in rng.choice(ids, len(ids))])
            if y[ii].sum() == 0: continue
            tp = int(((pr[ii] == 1) & (y[ii] == 1)).sum()); out.append((average_precision_score(y[ii], sc[ii]), tp / max(pr[ii].sum(), 1), tp / y[ii].sum()))
        o = np.array(out)
        for j, n in enumerate(("PR_AUC", "Precision", "Recall")): rows.append(dict(모델=tag, 평가=ev, 지표=n, 하한2_5=round(float(np.percentile(o[:, j], 2.5)), 4), 상한97_5=round(float(np.percentile(o[:, j], 97.5)), 4)))
B1 = pd.read_csv("../3.3v/outputs/test_bootstrap_ci_v0.1.csv"); B1.insert(0, "모델", "v0.1"); BS = pd.concat([B1, pd.DataFrame(rows)]); BS.to_csv(OUT / "full4_bootstrap.csv", index=False, encoding="utf-8-sig"); print(BS.to_string())
# ---- 5 유형·스탠드·제품군
tr_groups = set(d[(d.split_B == "train")].product_id); rows = []
for (tag, ev), o in MOD.items():
    T = o["T"].set_index("case_id"); a = at.loc[T.index]; y = T.y; p = T.pred
    for nm, k in (("압하율", "Reduction"), ("전동기", "Electric"), ("베어링", "Bearing"), ("작업 롤", "WorkRoll")):
        m = a.str.contains(k) & (y == 1); rows.append(dict(모델=tag, 평가=ev, 구분=nm, 기준="라벨에 포함", 이상수=int(m.sum()), 탐지=int(p[m].sum()), 재현율=round(float(p[m].sum() / max(m.sum(), 1)), 4)))
        m = a.str.fullmatch(rf"{k}(_\d)?") & (y == 1); rows.append(dict(모델=tag, 평가=ev, 구분=nm, 기준="단독 라벨", 이상수=int(m.sum()), 탐지=int(p[m].sum()), 재현율=round(float(p[m].sum() / max(m.sum(), 1)), 4)))
    for s_ in range(1, 6):
        m = (a == f"WorkRoll_{s_}") & (y == 1); rows.append(dict(모델=tag, 평가=ev, 구분=f"작업 롤 스탠드 {s_}", 기준="단독 라벨", 이상수=int(m.sum()), 탐지=int(p[m].sum()), 재현율=round(float(p[m].sum() / max(m.sum(), 1)), 4)))
    if ev == "B":
        un = ~d.loc[T.index, "product_id"].isin(tr_groups)
        for nm, m in (("처음 보는 제품군", un), ("익숙한 제품군", ~un)):
            yy = y[m]; pp = p[m]; tp, fp, fn, tn = cm(yy.to_numpy(), pp.to_numpy()); rows.append(dict(모델=tag, 평가=ev, 구분=nm, 기준="제품군", 이상수=int(yy.sum()), 탐지=tp, 재현율=round(tp / max(tp + fn, 1), 4), 행수=int(m.sum()), 오탐=fp, 정밀도=round(tp / max(tp + fp, 1), 4)))
TY = pd.DataFrame(rows); TY.to_csv(OUT / "full5_type_group.csv", index=False, encoding="utf-8-sig")
# ---- 6 시점별 (롤 교체 후, 연속 이상 안 위치)
rows = []; BINS = [(0, 4, "0~4"), (5, 9, "5~9"), (10, 10 ** 6, "10 이상")]
for (tag, ev), o in MOD.items():
    T = o["T"].set_index("case_id"); a = at.loc[T.index]; y = T.y; p = T.pred
    for lo, hi, lb in BINS[:2]:
        tot = det = 0
        for s_ in range(1, 6):
            m = a.str.contains(f"WorkRoll_{s_}") & (y == 1) & d.loc[T.index, f"since_{s_}"].between(lo, hi); tot += int(m.sum()); det += int(p[m].sum())
        rows.append(dict(모델=tag, 평가=ev, 구분="작업 롤 · 롤 교체 후 코일 순서", 구간=lb, 이상수=tot, 탐지=det, 재현율=round(det / max(tot, 1), 4)))
    yv = y.to_numpy(); pv = p.to_numpy(); st = np.flatnonzero(np.diff(np.r_[0, yv]) == 1); en = np.flatnonzero(np.diff(np.r_[yv, 0]) == -1); ep = []
    for s_, e_ in zip(st, en):
        for j in range(e_ - s_ + 1): ep.append((e_ - s_ + 1, j + 1, pv[s_ + j]))
    ep = pd.DataFrame(ep, columns=["len", "pos", "det"]); ep["pos_bin"] = ep.pos.map(lambda v: "1번째" if v == 1 else ("2번째" if v == 2 else "3번째 이후")); ep["len_bin"] = ep.len.map(lambda v: "단발(1)" if v == 1 else ("2~3" if v <= 3 else "4 이상"))
    for col, nm in (("pos_bin", "연속 이상 안 순서"), ("len_bin", "연속 이상 길이")):
        for k, g in ep.groupby(col): rows.append(dict(모델=tag, 평가=ev, 구분=nm, 구간=k, 이상수=len(g), 탐지=int(g.det.sum()), 재현율=round(float(g.det.mean()), 4)))
TS = pd.DataFrame(rows); TS.to_csv(OUT / "full6_time.csv", index=False, encoding="utf-8-sig")
# ---- 7 점수 분포
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for j, ev in enumerate("AB"):
    T = MOD[("v0.2", ev)]["T"]; b = np.linspace(0, 1, 41); ax[j].hist(T.score[T.y == 0], bins=b, color=GREY, alpha=.8, label="정상", log=True); ax[j].hist(T.score[T.y == 1], bins=b, color=RED, alpha=.7, label="이상", log=True); ax[j].axvline(MOD[("v0.2", ev)]["th"], color="k", ls="--", lw=1); ax[j].set_title(f"v0.2 평가 {ev} 점수 분포 (세로축 로그, 점선 = 공식 임계값)", fontsize=9.5); ax[j].set_xlabel("모델 점수"); ax[j].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "full_fig4_score_hist.png", dpi=190); plt.close(fig)
print(TY[TY.기준.isin(["단독 라벨", "제품군"])].to_string()); print(TS.to_string())
