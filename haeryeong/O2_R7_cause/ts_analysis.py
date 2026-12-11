"""R.3 시계열 분석 (해령 협업): 코일 순서(=시간 순서로 가정)·롤 교체(주행거리 리셋) 기준으로 이상이 어떻게 분포하는지 본다.
사용법: python ts_analysis.py <CSV 폴더> <split_manifest.csv> <RFbaseline_v0.1 폴더> [출력 폴더]
한계: 데이터에 실제 시각(타임스탬프)이 없다. 행 순서를 코일 처리 순서로, 롤 주행거리가 줄어드는 지점을 롤 교체로 본다(가정).
①~⑤는 6개 CSV 전체의 기술 통계(EDA). ⑥은 공식 v0.1 시험 예측의 사후 진단으로, 모델·임계값 선택에 쓰지 않는다.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from common import load, types_of
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
G, R, B, GR, BL = "#225E59", "#AC4E43", "#2F6DB5", "#8A9490", "#D79B3A"
data, man, v01 = sys.argv[1], sys.argv[2], Path(sys.argv[3]); OUT = Path(sys.argv[4] if len(sys.argv) > 4 else "outputs"); OUT.mkdir(parents=True, exist_ok=True)
A = load(data, man, ids=(1, 2, 3, 4, 5, 6)); A["pos_in_file"] = A.groupby("dataset_id").cumcount()
TY = {"압하율": ["Anomaly_Reduction"], "전동기": [f"Anomaly_Electric_{k}" for k in range(1, 6)], "베어링": [f"Anomaly_Bearing_{k}" for k in range(1, 6)], "작업 롤": [f"Anomaly_WorkRoll_{k}" for k in range(1, 6)]}
for t, cols in TY.items(): A[f"t_{t}"] = A[cols].astype(bool).any(axis=1).astype(int)
# 스탠드별 롤 교체 이후 코일 수
for k in range(1, 6):
    m = A[f"work_roll_mileage_{k}"]; reset = (m.diff() < 0) | (A.dataset_id != A.dataset_id.shift()); A[f"camp_{k}"] = reset.cumsum(); A[f"since_{k}"] = A.groupby(f"camp_{k}").cumcount()
# ① 데이터셋별 이상률
t1 = A.groupby("dataset_id").agg(코일수=("y", "size"), 제품군수=("product_group", "nunique"), 이상률=("y", "mean"), **{f"{t}_이상률": (f"t_{t}", "mean") for t in TY}).round(4)
t1["롤교체횟수(스탠드1)"] = [int(((A[A.dataset_id == d].work_roll_mileage_1.diff() < 0)).sum()) for d in t1.index]; t1.to_csv(OUT / "ts1_dataset_rates.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(7, 3.6)); w = .2; cols = {"압하율": GR, "전동기": B, "베어링": BL, "작업 롤": R}
for i, (t, c) in enumerate(cols.items()): ax.bar(np.arange(6) + (i - 1.5) * w, t1[f"{t}_이상률"] * 100, w, label=t, color=c)
ax.set_xticks(range(6), [f"D{d}" for d in t1.index]); ax.set_ylabel("이상 코일 비율 (%)"); ax.set_title("세트별 유형별 이상률 (한 코일에 여러 유형 가능)", fontsize=10); ax.legend(fontsize=8, ncol=4); fig.tight_layout(); fig.savefig(OUT / "fig1_dataset_rates.png", dpi=200); plt.close(fig)
# ② 롤 주행거리 구간별 이상률 (스탠드별 자기 스탠드 라벨 vs 자기 스탠드 주행거리)
BINS = [-.1, 5, 10, 20, 40, 60, 80, 120.1]; LAB = ["0~5", "5~10", "10~20", "20~40", "40~60", "60~80", "80~120"]; rows = []
for k in range(1, 6):
    b = pd.cut(A[f"work_roll_mileage_{k}"], BINS, labels=LAB)
    for nm, col in (("작업 롤", f"Anomaly_WorkRoll_{k}"), ("전동기", f"Anomaly_Electric_{k}"), ("베어링", f"Anomaly_Bearing_{k}")):
        for lb, g in A.groupby(b, observed=True): rows.append(dict(스탠드=k, 유형=nm, 주행거리구간=lb, 코일수=len(g), 이상수=int(g[col].astype(bool).sum())))
for lb, g in A.groupby(pd.cut(A.work_roll_mileage_1, BINS, labels=LAB), observed=True): rows.append(dict(스탠드=0, 유형="압하율", 주행거리구간=lb, 코일수=len(g), 이상수=int(g.Anomaly_Reduction.astype(bool).sum())))
t2 = pd.DataFrame(rows); t2["이상률"] = (t2.이상수 / t2.코일수).round(5); t2.to_csv(OUT / "ts2_mileage_bin_rates.csv", index=False, encoding="utf-8-sig")
P = t2.groupby(["유형", "주행거리구간"], observed=True)[["코일수", "이상수"]].sum(); P["이상률"] = P.이상수 / P.코일수
fig, ax = plt.subplots(figsize=(7, 3.6))
for nm, c in (("작업 롤", R), ("전동기", B), ("베어링", BL)): s = P.loc[nm].reindex(LAB); ax.plot(LAB, s.이상률 * 100, "o-", color=c, label=nm)
ax.set_xlabel("해당 스탠드 롤 주행거리 구간"); ax.set_ylabel("이상 비율 (%)"); ax.set_title("롤 주행거리별 이상률 (스탠드 1~5 합산, 6개 세트)", fontsize=10); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "fig2_mileage_rates.png", dpi=200); plt.close(fig)
# ③ 롤 교체 후 코일 순서별 작업 롤 이상률 + 압연력 변화율(롤 교체 정렬 평균)
SB = [-1, 4, 9, 19, 39, 79, 1000]; SL = ["0~4", "5~9", "10~19", "20~39", "40~79", "80+"]; rows = []
nm_ref = A[A.y == 0]; 
for k in range(1, 6):
    b = pd.cut(A[f"since_{k}"], SB, labels=SL)
    for lb, g in A.groupby(b, observed=True): rows.append(dict(스탠드=k, 교체후코일순서=lb, 코일수=len(g), 작업롤이상수=int(g[f"Anomaly_WorkRoll_{k}"].astype(bool).sum())))
t3 = pd.DataFrame(rows); t3s = t3.groupby("교체후코일순서")[["코일수", "작업롤이상수"]].sum().reindex(SL); t3s["이상률"] = (t3s.작업롤이상수 / t3s.코일수).round(5); t3s.to_csv(OUT / "ts3_since_reset_rates.csv", encoding="utf-8-sig")
med = nm_ref.groupby("product_group")[[f"force_{k}" for k in range(1, 6)]].median()
ev = []
for k in range(1, 6):
    rel = A[f"force_{k}"] / med[f"force_{k}"].reindex(A.product_group).to_numpy() - 1; pos = A[f"Anomaly_WorkRoll_{k}"].astype(bool)
    x = A[f"since_{k}"].clip(upper=30); ev.append(pd.DataFrame(dict(k=k, since=x, rel=rel, wr=pos, normal=(A.y == 0))))
E = pd.concat(ev); e1 = E[E.normal].groupby("since").rel.mean(); e2 = E[E.wr].groupby("since").rel.agg(["mean", "size"])
pd.DataFrame({"정상_평균_압연력변화율": e1, "작업롤이상_평균_압연력변화율": e2["mean"], "작업롤이상_코일수": e2["size"]}).round(4).to_csv(OUT / "ts3b_force_after_reset.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6)); ax[0].bar(SL, t3s.이상률 * 100, color=R); ax[0].set_xlabel("롤 교체 후 코일 순서"); ax[0].set_ylabel("작업 롤 이상 비율 (%)"); ax[0].set_title("롤 교체 직후에 집중", fontsize=10)
ax[1].plot(e1.index, e1 * 100, color=GR, label="정상 코일"); ax[1].plot(e2.index, e2["mean"] * 100, color=R, label="작업 롤 이상 코일"); ax[1].set_xlabel("롤 교체 후 코일 순서 (30 이상은 30)"); ax[1].set_ylabel("압연력 변화율 평균 (%)"); ax[1].set_title("같은 제품군 정상 대비 압연력", fontsize=10); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig3_since_reset.png", dpi=200); plt.close(fig)
# ④ 이상의 시간적 군집성
rows = []
for d, g in A.groupby("dataset_id"):
    y = g.sort_values("pos_in_file").y.to_numpy(); base = y.mean(); c1 = y[1:][y[:-1] == 1].mean(); ac = [np.corrcoef(y[:-l], y[l:])[0, 1] for l in range(1, 31)]
    cc = np.flatnonzero(np.diff(np.r_[0, y, 0])); runs = cc[1::2] - cc[0::2]; ex = 1 / (1 - base)
    rows.append(dict(dataset_id=d, 이상률=round(base, 4), 직전이상일때_이상률=round(c1, 4), 연속이상_최대길이=int(runs.max()) if len(runs) else 0, 연속이상_평균길이=round(float(runs.mean()), 3), 독립일때_기대평균길이=round(ex, 3), lag1_자기상관=round(ac[0], 4), 자기상관_절댓값_lag1_30_최대=round(float(np.abs(ac).max()), 4)))
t4 = pd.DataFrame(rows); t4.to_csv(OUT / "ts4_clustering.csv", index=False, encoding="utf-8-sig")
y3 = A[A.dataset_id == 3].sort_values("pos_in_file").y.to_numpy(); ac = [np.corrcoef(y3[:-l], y3[l:])[0, 1] for l in range(1, 31)]
fig, ax = plt.subplots(figsize=(7, 3.2)); ax.bar(range(1, 31), ac, color=G); ax.axhline(2 / np.sqrt(len(y3)), ls=":", c=R); ax.axhline(-2 / np.sqrt(len(y3)), ls=":", c=R); ax.set_xlabel("코일 간격 (lag)"); ax.set_ylabel("이상 여부 자기상관"); ax.set_title("D3 이상 여부의 자기상관 (점선 = 우연 범위)", fontsize=10); fig.tight_layout(); fig.savefig(OUT / "fig4_autocorr.png", dpi=200); plt.close(fig)
# ⑤ 세트 간 분포 이동 (KS, D3 기준)
KV = ["thickness_entry", "thickness_exit", "width", "ys_entry", "reduction_1", "force_1", "torque_1", "motor_power_1", "roll_speed_1", "tension_1"]; rows = []
base = A[(A.dataset_id == 3) & (A.y == 0)]
for d in (1, 2, 4, 5, 6):
    g = A[(A.dataset_id == d) & (A.y == 0)]
    for v in KV: rows.append(dict(세트=f"D{d}", 변수=v, KS=round(ks_2samp(base[v], g[v]).statistic, 3), 중앙값_D3대비_변화=round(g[v].median() / base[v].median() - 1, 4)))
t5 = pd.DataFrame(rows); t5.to_csv(OUT / "ts5_shift_vs_D3.csv", index=False, encoding="utf-8-sig"); H = t5.pivot(index="변수", columns="세트", values="KS").reindex(KV)
fig, ax = plt.subplots(figsize=(6.4, 3.9)); im = ax.imshow(H.to_numpy(), cmap="Greens", vmin=0, vmax=.7, aspect="auto"); ax.set_xticks(range(H.shape[1]), H.columns); ax.set_yticks(range(len(KV)), KV)
for i in range(H.shape[0]):
    for j in range(H.shape[1]): ax.text(j, i, f"{H.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if H.iloc[i, j] > .35 else "black")
ax.set_title("세트별 정상 코일 분포 차이 (D3 대비 KS, 클수록 다름)", fontsize=10); fig.colorbar(im, fraction=.04); fig.tight_layout(); fig.savefig(OUT / "fig5_shift.png", dpi=200); plt.close(fig)
# ⑥ v0.1 시험 예측: 롤 교체 후 코일 순서별 작업 롤 재현율, 시험 구간 점수 시계열
meta = json.load(open(v01 / "RFbaseline_v0.1_metadata.json", encoding="utf-8")); thr = {m["experiment"]: m["threshold_from_valid"] for m in meta["metrics"]}; rows = []; S = {}
for ev, col, ds in (("A", "split_A", 3), ("B", "split_B", 6)):
    Pr = pd.read_csv(v01 / f"RFbaseline_v0.1_{ev}.csv", encoding="utf-8-sig"); T = A[(A.dataset_id == ds) & (A[col] == "test")].set_index("case_id").loc[Pr.case_id]; T = T.assign(score=Pr.score.to_numpy(), pred=Pr.pred_label.to_numpy()); S[ev] = T
    for k in range(1, 6):
        g = T[T[f"Anomaly_WorkRoll_{k}"].astype(bool)]; b = pd.cut(g[f"since_{k}"], SB, labels=SL)
        for lb, h in g.groupby(b, observed=True): rows.append(dict(평가=ev, 스탠드=k, 교체후코일순서=lb, 이상수=len(h), 탐지수=int(h.pred.sum())))
t6 = pd.DataFrame(rows).groupby(["평가", "교체후코일순서"], observed=True)[["이상수", "탐지수"]].sum().reset_index(); t6["재현율"] = (t6.탐지수 / t6.이상수).round(3); t6.to_csv(OUT / "ts6_v01_workroll_recall_by_since.csv", index=False, encoding="utf-8-sig"); print(t6)
fig, ax = plt.subplots(figsize=(7, 3.4)); w = .38
for i, (ev, c) in enumerate((("A", G), ("B", R))): s = t6[t6.평가 == ev].set_index("교체후코일순서").reindex(SL); ax.bar(np.arange(6) + (i - .5) * w, s.재현율 * 100, w, color=c, label=f"평가 {ev}")
ax.set_xticks(range(6), SL); ax.set_xlabel("롤 교체 후 코일 순서"); ax.set_ylabel("작업 롤 재현율 (%)"); ax.set_title("공식 v0.1: 롤 교체 후 시점별 작업 롤 탐지율 (시험 구간)", fontsize=10); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "fig6_recall_by_since.png", dpi=200); plt.close(fig)
T = S["A"]; seg = T.iloc[:500]; fig, ax = plt.subplots(figsize=(9, 3.2)); ax.plot(range(len(seg)), seg.score, color=GR, lw=.8); ax.axhline(thr["A"], ls="--", c=G, label=f"임계값 {thr['A']:.3f}")
for k in range(1, 6): r = np.flatnonzero((seg[f"since_{k}"] == 0).to_numpy()); ax.vlines(r, 0, 1, color=BL, alpha=.25, lw=.8)
a = seg[seg.y == 1]; ax.scatter(np.flatnonzero((seg.y == 1).to_numpy()), a.score, c=np.where(a.pred == 1, G, R), s=18, zorder=4, label="이상 코일(초록=탐지, 빨강=미탐)")
ax.set_xlabel("평가 A 시험 구간 코일 순서 (앞 500개)"); ax.set_ylabel("모델 점수"); ax.set_title("시험 구간 점수의 시간 흐름 (연한 세로선 = 어느 스탠드든 롤 교체)", fontsize=10); ax.legend(fontsize=7, loc="upper right"); fig.tight_layout(); fig.savefig(OUT / "fig7_score_timeline.png", dpi=200); plt.close(fig)
for f in (t1, t3s, t4): print(f.to_string()); print()
print(pd.read_csv(OUT / "ts3b_force_after_reset.csv").head(8)); print(t5.pivot(index="변수", columns="세트", values="KS"))
# ⑦ 이상 연속 구간(에피소드) 안에서의 위치별 v0.1 탐지율 + 유형별 연속성
rows = []
for ev in ("A", "B"):
    T = S[ev]; y = T.y.to_numpy(); p = T.pred.to_numpy(); start = np.flatnonzero(np.diff(np.r_[0, y]) == 1); end = np.flatnonzero(np.diff(np.r_[y, 0]) == -1)
    for s, e in zip(start, end):
        L = e - s + 1
        for j in range(L): rows.append(dict(평가=ev, 에피소드길이=L, 에피소드내순서=j + 1, 탐지=int(p[s + j]), 점수=float(T.score.iloc[s + j])))
X = pd.DataFrame(rows); X["순서구간"] = X.에피소드내순서.map(lambda v: "1번째" if v == 1 else ("2번째" if v == 2 else "3번째 이후")); X["길이구간"] = X.에피소드길이.map(lambda v: "1개(단발)" if v == 1 else ("2~3개" if v <= 3 else "4개 이상"))
t7 = X.groupby(["평가", "순서구간"]).agg(이상수=("탐지", "size"), 탐지수=("탐지", "sum")).reset_index(); t7["재현율"] = (t7.탐지수 / t7.이상수).round(3); t7.to_csv(OUT / "ts7_v01_recall_by_episode_pos.csv", index=False, encoding="utf-8-sig")
t7b = X.groupby(["평가", "길이구간"]).agg(이상수=("탐지", "size"), 탐지수=("탐지", "sum")).reset_index(); t7b["재현율"] = (t7b.탐지수 / t7b.이상수).round(3); t7b.to_csv(OUT / "ts7b_v01_recall_by_episode_len.csv", index=False, encoding="utf-8-sig")
EP = X.groupby("평가").apply(lambda d: d.drop_duplicates(["에피소드길이"]).shape[0], include_groups=False); print(t7, t7b, sep="\n")
rows = []
for t in TY:
    for d in (3, 4, 5, 6):
        y = A[A.dataset_id == d].sort_values("pos_in_file")[f"t_{t}"].to_numpy(); rows.append(dict(유형=t, 세트=f"D{d}", 이상률=round(y.mean(), 4), 직전이상일때_이상률=round(float(y[1:][y[:-1] == 1].mean()), 4)))
pd.DataFrame(rows).to_csv(OUT / "ts8_type_persistence.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).groupby("유형")[["이상률", "직전이상일때_이상률"]].mean().round(3))
