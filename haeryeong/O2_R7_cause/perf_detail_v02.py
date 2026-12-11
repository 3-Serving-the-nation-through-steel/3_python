"""공식 v0.2 예측 파일로 임계값 ±0.05 민감도 표 (valid 는 예측 파일에 없어서 test 만, 공식 임계값은 json).
사용법: python perf_detail_v02.py <split_manifest.csv> <v0.2 폴더> [출력 폴더]
임계값은 valid 에서 정한 값 그대로가 공식이며, 여기서 움직여 본 것은 민감도 설명용이다(test 를 보고 임계값을 바꾸지 않는다).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
man, f = sys.argv[1], Path(sys.argv[2]); OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "outputs"); OUT.mkdir(parents=True, exist_ok=True); M = pd.read_csv(man, low_memory=False); rows = []; cur = {}
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))
for i, (ev, col) in enumerate((("A", "split_A"), ("B", "split_B"))):
    P = pd.read_csv(f / f"RFbaseline_v0.2_{ev}.csv"); J = json.load(open(f / f"RFbaseline_v0.2_{ev}.json", encoding="utf-8")); th = J["threshold"]; y = M[M[col] == "test"].set_index("case_id").is_anomaly.astype(int).reindex(P.case_id).to_numpy(); s = P.score.to_numpy()
    def cm(t): pr = s >= t; tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); fn = int(y.sum()) - tp; return tp, fp, fn, tp / (tp + fn), tp / max(tp + fp, 1)
    for dd in (-.10, -.05, 0, .05, .10): tp, fp, fn, r, p = cm(th + dd); rows.append(dict(평가=ev, 임계값이동=dd, 임계값=round(th + dd, 4), TP=tp, FP=fp, FN=fn, Recall=round(r, 4), Precision=round(p, 4)))
    ts = np.linspace(.02, .7, 69); c = np.array([(t, *cm(t)[3:]) for t in ts]); ax[i].plot(c[:, 0], c[:, 1], color="#225E59", label="Recall"); ax[i].plot(c[:, 0], c[:, 2], color="#AC4E43", label="Precision"); ax[i].axvspan(th - .05, th + .05, color="#D79B3A", alpha=.2, label="공식 임계값 ±0.05"); ax[i].axvline(th, c="k", ls="--", lw=.8); ax[i].axhline(.7, c="gray", ls=":", lw=.8); ax[i].set_xlabel("임계값"); ax[i].set_title(f"평가 {ev} (시험 구간)", fontsize=10); ax[i].legend(fontsize=7); ax[i].set_ylim(0, 1.02)
fig.suptitle("RFbaseline_v0.2: 임계값을 움직이면 Recall·Precision이 얼마나 변하는가", fontsize=10); fig.tight_layout(); fig.savefig(OUT / "fig_perf_sensitivity_v0.2.png", dpi=200); S = pd.DataFrame(rows); S.to_csv(OUT / "perf_threshold_pm005_v0.2.csv", index=False, encoding="utf-8-sig"); print(S.to_string())
