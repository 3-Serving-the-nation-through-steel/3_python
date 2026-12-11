"""공식 r2 cases, v0.2 예측 ZIP, 후보3 결과 ZIP으로 성능 상세 재계산.

사용: python 성능평가_재현_v0.1_20261207.py cases_D3-D6_r2.csv RFbaseline_v0.2_전달.zip 코드와결과_1207.zip 출력폴더
v0.1 예측 파일은 입력에 없으므로 v0.1 점수 곡선을 생성하지 않는다.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

font_file = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(font_file).exists():
    font_manager.fontManager.addfont(font_file)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_file).get_name()
plt.rcParams["axes.unicode_minus"] = False


def read_zip_csv(z: zipfile.ZipFile, name: str) -> pd.DataFrame:
    return pd.read_csv(z.open(name))


def align(cases: pd.DataFrame, pred: pd.DataFrame, scheme: str):
    expected = cases.loc[cases[f"split_{scheme}"].eq("test"), ["case_id", "is_anomaly"]]
    assert pred.case_id.is_unique and expected.case_id.is_unique
    assert len(pred) == len(expected) and set(pred.case_id) == set(expected.case_id)
    joined = expected.merge(pred, on="case_id", validate="one_to_one")
    assert joined[["score", "pred_label", "is_anomaly"]].notna().all().all()
    return joined


def metrics(y, s, pred):
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * p * r / (p + r) if p + r else 0.
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, Precision=p, Recall=r, F1=f1,
                AP=average_precision_score(y, s), prevalence=float(np.mean(y)))


def draw_confusion(records, out):
    fig, axes = plt.subplots(1, len(records), figsize=(4.25 * len(records), 4.0), layout="constrained")
    for ax, (name, r) in zip(np.atleast_1d(axes), records.items()):
        m = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(m, cmap="Blues", vmin=0)
        for (i, j), n in np.ndenumerate(m):
            ax.text(j, i, f"{n:,}", ha="center", va="center", fontsize=13,
                    color="white" if n > m.max() * .6 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["정상", "이상"],
               yticklabels=["정상", "이상"], xlabel="모델 예측", ylabel="실제 라벨", title=name)
    fig.savefig(out, dpi=190, bbox_inches="tight"); plt.close(fig)


def draw_pr(data, records, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, schemes in zip(axes, [("A v0.2",), ("B v0.2", "B 후보3")]):
        for name in schemes:
            d = data[name]; y = d.is_anomaly.to_numpy(); s = d.score.to_numpy()
            precision, recall, _ = precision_recall_curve(y, s)
            ax.step(recall, precision, where="post", label=f"{name}, AP={records[name]['AP']:.3f}")
        baseline = data[schemes[0]].is_anomaly.mean()
        ax.axhline(baseline, color="gray", linestyle=":", label=f"이상 비율={baseline:.3f}")
        ax.set(xlim=(0, 1.01), ylim=(0, 1.02), xlabel="Recall (재현율)",
               ylabel="Precision (정밀도)", title=f"평가 {schemes[0][0]} 시험 구간")
        ax.grid(alpha=.18); ax.legend(loc="lower left", fontsize=9)
    fig.savefig(out, dpi=190, bbox_inches="tight"); plt.close(fig)


def draw_sensitivity(data, centers, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, schemes in zip(axes, [("A v0.2",), ("B v0.2", "B 후보3")]):
        for name in schemes:
            d = data[name]; y = d.is_anomaly.to_numpy(); s = d.score.to_numpy()
            c = centers[name]; ts = np.linspace(max(0, c - .15), min(1, c + .15), 201)
            rr, pp = [], []
            for t in ts:
                z = metrics(y, s, s >= t); rr.append(z["Recall"]); pp.append(z["Precision"])
            ax.plot(ts, rr, label=f"{name} Recall")
            ax.plot(ts, pp, linestyle="--", label=f"{name} Precision")
            ax.axvline(c, color="black", alpha=.28, linewidth=.7)
        ax.axhline(.70, color="firebrick", linestyle=":", linewidth=.8)
        ax.set(xlabel="시험 구간에서 가정한 임계값 (변경 실험)", ylabel="지표",
               ylim=(0, 1.02), title=f"평가 {schemes[0][0]} · 실험용 민감도")
        ax.grid(alpha=.16); ax.legend(fontsize=8)
    fig.savefig(out, dpi=190, bbox_inches="tight"); plt.close(fig)


def main(cases_path, official_zip, candidate_zip, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(cases_path, usecols=["case_id", "split_A", "split_B", "is_anomaly"])
    data, centers, result = {}, {}, {}
    with zipfile.ZipFile(official_zip) as z:
        for sch in ("A", "B"):
            name = f"{sch} v0.2"
            pred = read_zip_csv(z, f"RFbaseline_v0.2_{sch}.csv")
            meta = json.loads(z.read(f"RFbaseline_v0.2_{sch}.json"))
            data[name] = align(cases, pred, sch)
            centers[name] = float(meta["threshold"])
            assert np.array_equal((data[name].score >= centers[name]).astype(int), data[name].pred_label)
            result[name] = metrics(data[name].is_anomaly, data[name].score, data[name].pred_label)
            assert all(result[name][k] == meta["metrics"][k] for k in ("TN", "FP", "FN", "TP"))
    with zipfile.ZipFile(candidate_zip) as z:
        pred = read_zip_csv(z, "code/outputs/cand3_pred_B_test.csv")
        data["B 후보3"] = align(cases, pred, "B")
        # 후보3 전달표에는 임계값이 소수 넷째 자리까지만 제공됨.
        centers["B 후보3"] = .3187
        assert np.array_equal((data["B 후보3"].score >= centers["B 후보3"]).astype(int), data["B 후보3"].pred_label)
        result["B 후보3"] = metrics(data["B 후보3"].is_anomaly,
                                    data["B 후보3"].score, data["B 후보3"].pred_label)
    assert [(result[k]["TP"], result[k]["FP"], result[k]["FN"]) for k in result] == [
        (307, 4, 24), (641, 403, 313), (826, 16, 128)]
    summary = []
    for name, r in result.items():
        sch = name[0]; met = (r["Recall"] >= .7 and
                          (r["Precision"] >= .3 if sch == "A" else r["AP"] >= .2))
        summary.append({"모델": name, "평가": sch, "시험건수": len(data[name]), "임계값": centers[name],
                        **r, "시험_목표달성": met})
    pd.DataFrame(summary).to_csv(out / "평가_요약.csv", index=False, encoding="utf-8-sig")
    sweep = []
    for name, d in data.items():
        c = centers[name]
        for delta in (-.10, -.05, 0., .05, .10):
            t = c + delta
            # 중앙 행은 제공한 pred_label 그대로 기록한다.
            p = d.pred_label if delta == 0 else d.score >= t
            r = metrics(d.is_anomaly, d.score, p)
            sweep.append({"모델": name, "임계값변화": delta, "시험용_임계값": t,
                          **{k: r[k] for k in ("TN", "FP", "FN", "TP", "Recall", "Precision", "F1")},
                          "주의": "공식/전달 예측" if delta == 0 else "test 민감도 시연: 선택 근거로 사용 금지"})
    pd.DataFrame(sweep).to_csv(out / "임계값_민감도.csv", index=False, encoding="utf-8-sig")
    draw_confusion(result, out / "01_혼동행렬.png")
    draw_pr(data, result, out / "02_PR곡선.png")
    draw_sensitivity(data, centers, out / "03_임계값민감도.png")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
