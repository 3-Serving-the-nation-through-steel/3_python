"""K18 분할표로 새 RF 기준선을 학습하고 평가 A/B의 예측 파일을 출력한다.

실행: python 01_export_rf_predictions.py --cases ../upload/cases.zip \
    --manifest '../upload/split_manifest (2).csv' --out outputs
기존 EDA/최종 RF 모델을 불러오는 코드가 아니다. 결과 파일명에 baseline을 명시한다.
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)


def load_cases(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith("cases.csv")]
            if len(names) != 1:
                raise ValueError("ZIP 안에 cases.csv가 정확히 하나 있어야 합니다.")
            with archive.open(names[0]) as stream:
                return pd.read_csv(stream, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def threshold_on_validation(y, scores, experiment):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    rows = pd.DataFrame({"threshold": thresholds, "precision": precision[:-1],
                         "recall": recall[:-1]})
    rows["f1"] = (2 * rows.precision * rows.recall /
                  (rows.precision + rows.recall).replace(0, np.nan)).fillna(0)
    eligible = rows[rows.recall >= .70]
    if experiment == "A":
        eligible = eligible[eligible.precision >= .30]
    met = len(eligible) > 0
    pool = eligible if met else rows
    if pool.empty:
        raise ValueError("검증 구간에서 임계값을 선택할 수 없습니다.")
    best = pool.sort_values(["f1", "precision", "threshold"], ascending=False).iloc[0]
    return float(best.threshold), bool(met)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = load_cases(args.cases)
    manifest = pd.read_csv(args.manifest, low_memory=False, keep_default_na=False)
    required = {"case_id", "dataset_id", "row_index", "is_anomaly"}
    if not required.issubset(cases) or not required.issubset(manifest):
        raise ValueError("cases 및 manifest의 필수 키/라벨 열이 없습니다.")
    if cases.case_id.duplicated().any() or manifest.case_id.duplicated().any():
        raise ValueError("case_id가 중복됩니다.")
    if set(cases.case_id) != set(manifest.case_id):
        raise ValueError("cases와 manifest의 case_id 집합이 다릅니다.")
    check = cases[["case_id", "dataset_id", "row_index", "is_anomaly"]].merge(
        manifest[["case_id", "dataset_id", "row_index", "is_anomaly"]],
        on="case_id", suffixes=("_cases", "_manifest"), validate="one_to_one")
    for col in ("dataset_id", "row_index", "is_anomaly"):
        if not check[f"{col}_cases"].astype(str).eq(check[f"{col}_manifest"].astype(str)).all():
            raise ValueError(f"cases와 manifest의 {col}이(가) 다릅니다.")

    # 센서와 제품 조건만 사용하며 라벨·분할 정보·사후 식별자를 입력에서 제외한다.
    prohibited = {"case_id", "dataset_id", "row_index", "product_group", "is_anomaly",
                  "split_A", "split_B", "exclusion_reason", "roll_campaign"}
    features = [c for c in cases if c not in prohibited and not c.startswith(("Anomaly_", "roll_campaign_"))
                and pd.api.types.is_numeric_dtype(cases[c]) and not pd.api.types.is_bool_dtype(cases[c])]
    if not features or any(c.startswith("Anomaly_") for c in features):
        raise ValueError("모델 입력 열을 확인하세요.")
    X = cases[features].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("센서 입력에 결측/무한대가 있습니다. 원본을 확인하고 학습 구간만으로 결측 처리를 설계하세요.")
    y = cases.is_anomaly.astype(int).to_numpy()
    index = manifest.set_index("case_id").loc[cases.case_id]

    metrics = []
    for exp in ("A", "B"):
        split = index[f"split_{exp}"].to_numpy()
        if exp == "A":
            valid_sets = {"train": {3}, "valid": {3}, "test": {3}}
        else:
            valid_sets = {"train": {3, 4}, "valid": {5}, "test": {6}}
        masks = {s: split == s for s in valid_sets}
        for s, allowed in valid_sets.items():
            if not masks[s].any() or set(cases.loc[masks[s], "dataset_id"]) != allowed:
                raise ValueError(f"{exp}의 {s} 분할 데이터셋을 확인하세요.")
        ids = {s: set(cases.loc[masks[s], "case_id"]) for s in masks}
        if any(ids[a] & ids[b] for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]):
            raise ValueError(f"{exp}: 같은 case_id가 둘 이상의 분할에 있습니다.")

        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                       class_weight="balanced_subsample", random_state=42, n_jobs=-1)
        model.fit(X.loc[masks["train"]], y[masks["train"]])
        valid_score = model.predict_proba(X.loc[masks["valid"]])[:, 1]
        cutoff, valid_goal_met = threshold_on_validation(y[masks["valid"]], valid_score, exp)
        pd.DataFrame({"case_id": cases.loc[masks["valid"], "case_id"].to_numpy(), "score": valid_score, "pred_label": (valid_score >= cutoff).astype(int), "true_label": y[masks["valid"]]}).to_csv(args.out / f"RFbaseline_v0.1_{exp}_valid.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
        test_score = model.predict_proba(X.loc[masks["test"]])[:, 1]
        pred = (test_score >= cutoff).astype(int)
        output = pd.DataFrame({"case_id": cases.loc[masks["test"], "case_id"].to_numpy(),
                               "score": test_score, "pred_label": pred})
        path = args.out / f"RFbaseline_v0.1_{exp}.csv"
        output.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")
        actual = y[masks["test"]]
        metrics.append({"experiment": exp, "test_rows": len(actual), "test_positive": int(actual.sum()),
                        "threshold_from_valid": cutoff, "validation_goal_met": valid_goal_met,
                        "recall": recall_score(actual, pred, zero_division=0),
                        "precision": precision_score(actual, pred, zero_division=0),
                        "f1": f1_score(actual, pred, zero_division=0),
                        "average_precision": average_precision_score(actual, test_score),
                        "test_goal_met": bool(recall_score(actual, pred) >= .70 and
                                              (exp == "B" or precision_score(actual, pred) >= .30)),
                        "file": path.name})
        print(f"{exp}: {path} ({len(output):,}행, 검증 임계값 {cutoff:.4f})")

    pd.DataFrame(metrics).to_csv(args.out / "RFbaseline_v0.1_metrics.csv", index=False, encoding="utf-8-sig")
    (args.out / "RFbaseline_v0.1_metadata.json").write_text(
        json.dumps({"model": "새 RF 기준선(기존 EDA/최종 모델과 별개)",
                    "target": "코일 단위 이상 1개 이상 여부", "features": features,
                    "score": "이상 클래스 예측 확률", "pred_label": "검증 구간 임계값 적용(0 정상, 1 이상)",
                    "output_scope": "각 실험의 평가 구간 코일만", "metrics": metrics},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
