# =====================================================================
# TCM 5스탠드 냉간압연 — 공통 전처리 모듈 (3인 과반수 확정 기준, 2026-11-25)
#
#  기준 문서: 전처리EDA_확정기준_3인과반수_공유용_20261125.docx
#  바탕 코드: 팀원 tcm_preprocess_EDA.py (구조·함수 이름 최대한 유지)
#
#  확정 사항 → 코드 위치
#   Q1 평가 A(파일별 시간순 70/30) + 평가 B(학습에 안 쓴 파일)  → add_split_A, add_split_B
#   Q2 경계 양쪽 15행 제외                                     → add_split_A(gap=15)
#   Q3 세트 1·2는 정상/이상 구분에만                            → add_split_B (type 학습은 3·4)
#   Q4 롤 교체 구간 스탠드별                                    → add_keys (roll_campaign_1~5)
#   Q5 롤 사용량은 주 결과에서 제외                              → FEATURES_MAIN / FEATURES_MILEAGE
#   Q6 변화율(%) 중심, 기준이 0에 가까우면 차이값                  → make_rel_features
#   Q7 처음 보는 제품군은 학습 전체 정상 중앙값으로 대체            → baseline_B
#   Q10 Multi는 유형 분류에서 제외                              → build_labels (single_type)
# =====================================================================
import re
from pathlib import Path

import numpy as np
import pandas as pd

N_STAND = 5
STANDS = range(1, N_STAND + 1)
PRODUCT_KEY = ["thickness_entry", "thickness_exit", "width", "ys_entry"]   # 제품군 = 형상 + 투입 강도 (58종)
ANOM_TYPES = ["Reduction", "Electric", "Bearing", "WorkRoll"]
RATIO_BASE = ["reduction", "roll_speed", "force", "torque", "gap", "motor_power"]
RATIO_VARS = [f"{v}_{i}" for v in RATIO_BASE for i in STANDS]                # 변화율을 만들 30개 변수
FEATURES_MAIN = [f"{v}_rel" for v in RATIO_VARS]                            # Q5: 주 결과 입력 (롤 사용량 없음)
FEATURES_MILEAGE = FEATURES_MAIN + [f"work_roll_mileage_{i}" for i in STANDS] + [f"roll_campaign_{i}" for i in STANDS]
GAP_ROWS = 15            # Q2: 경계 양쪽 제외 행 수
TRAIN_RATIO = 0.7        # Q1: 평가 A 학습 비율
NEAR_ZERO = 1e-9         # Q6: 기준값이 이보다 작으면 변화율 대신 차이값


# ---------------------------------------------------------------- 읽기
def load_one(path: Path) -> pd.DataFrame:
    """CSV 1개를 읽고 dataset_id, seq(파일 안 시간 순서)를 붙인다."""
    ds_id = int(re.search(r"dataset_(\d+)", path.name).group(1))
    df = pd.read_csv(path)
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].astype("float64")       # ds3만 일부 정수형 → float 통일
    df.insert(0, "dataset_id", ds_id)
    df.insert(1, "seq", np.arange(len(df)))
    return df


def load_all(data_dir: Path) -> dict:
    paths = sorted(Path(data_dir).glob("*tcm5_dataset_*.csv"))
    raw = {int(re.search(r"dataset_(\d+)", p.name).group(1)): load_one(p) for p in paths}
    return dict(sorted(raw.items()))


# ---------------------------------------------------------------- 검증
def physics_check(df: pd.DataFrame) -> pd.Series:
    """도메인 규칙 위반 건수. 0이 아니면 해당 행을 직접 열어볼 것."""
    out = {}
    h = df["thickness_entry"].copy()
    for i in STANDS:
        h *= (1 - df[f"reduction_{i}"])
    out["thickness_mismatch"] = int(((h / df["thickness_exit"] - 1).abs() > 1e-3).sum())
    out["reduction_out_of_range"] = int(sum(((df[f"reduction_{i}"] <= 0) | (df[f"reduction_{i}"] >= 1)).sum() for i in STANDS))
    for v in ["gap", "roll_speed", "force", "torque", "motor_power"]:
        out[f"{v}_nonpositive"] = int(sum((df[f"{v}_{i}"] <= 0).sum() for i in STANDS))
    speed = df[[f"roll_speed_{i}" for i in STANDS]].to_numpy()
    out["speed_not_increasing"] = int((np.diff(speed, axis=1) <= 0).any(axis=1).sum())
    return pd.Series(out)


# ---------------------------------------------------------------- 라벨 (Q10)
def build_labels(df: pd.DataFrame) -> pd.DataFrame:
    """16개 라벨 → is_anomaly / n_anomaly / anomaly_type / anomaly_stand / single_type"""
    df = df.copy()
    anom_cols = [c for c in df.columns if c.startswith("Anomaly_")]
    lab = df[anom_cols].astype(bool)
    df["n_anomaly"] = lab.sum(axis=1)
    df["is_anomaly"] = (df["n_anomaly"] > 0).astype(int)
    first = lab.idxmax(axis=1).where(df["n_anomaly"] == 1)          # 라벨 1개짜리만 이름을 꺼냄
    parts = first.str.split("_")
    df["anomaly_type"] = np.select([df["n_anomaly"] == 0, df["n_anomaly"] > 1], ["Normal", "Multi"], default=parts.str[1])
    stand = parts.str[2].fillna("0")
    df["anomaly_stand"] = np.select([df["n_anomaly"] == 0, df["n_anomaly"] > 1], [0, -1], default=pd.to_numeric(stand, errors="coerce").fillna(0)).astype(int)
    df["single_type"] = (df["n_anomaly"] == 1).astype(int)           # Q10: 유형 분류는 이 행만 사용 (Multi 제외)
    return df


# ---------------------------------------------------------------- 키 (Q4)
def add_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["product_id"] = df[PRODUCT_KEY].astype(str).agg("/".join, axis=1)
    for i in STANDS:   # Q4: 스탠드마다 롤 사용량이 줄어드는 지점 = 교체 → 구간 번호 +1 (실제 롤 고유번호 아님). K8(11/30): 1부터 시작
        df[f"roll_campaign_{i}"] = (df[f"work_roll_mileage_{i}"].diff() < 0).cumsum() + 1
    return df


def preprocess_all(raw: dict) -> pd.DataFrame:
    df = pd.concat([add_keys(build_labels(d)) for d in raw.values()], ignore_index=True)
    df["ds_product"] = "ds" + df["dataset_id"].astype(str) + "|" + df["product_id"]
    return df


# ---------------------------------------------------------------- 분할 (Q1·Q2·Q3)
def add_split_A(df: pd.DataFrame, ratio=TRAIN_RATIO, gap=GAP_ROWS, val_ratio=0.15) -> pd.DataFrame:
    """평가 A: 파일별 시간순 앞 70% train / 뒤 30% test, 경계 양쪽 gap행 제외.
    train의 마지막 15%는 임계값 결정용 val (테스트로 임계값을 고르지 않기 위해)."""
    df = df.copy()
    n = df.groupby("dataset_id")["seq"].transform("size")
    cut = (n * ratio).astype(int)
    vcut = (cut * (1 - val_ratio)).astype(int)
    s = df["seq"]
    df["split_A"] = np.select(
        [s < vcut, s < cut - gap, s < cut + gap],
        ["train", "val", "gap"], default="test")
    return df


def add_split_B(df: pd.DataFrame, val_ratio=0.15) -> pd.DataFrame:
    """평가 B: 세트 5·6은 test. 정상/이상 구분은 세트 1~4로 학습, 유형 분류는 세트 3·4로 학습(Q3).
    학습 세트 각 파일의 마지막 15%는 임계값 결정용 val."""
    df = df.copy()
    n = df.groupby("dataset_id")["seq"].transform("size")
    is_val = df["seq"] >= (n * (1 - val_ratio)).astype(int)
    df["split_B"] = np.where(df["dataset_id"].isin([5, 6]), "test", np.where(is_val, "val", "train"))
    df["type_train_B"] = df["dataset_id"].isin([3, 4]).astype(int)    # Q3: 유형 분류 학습 대상
    return df


# ---------------------------------------------------------------- 기준값·변화율 (Q6·Q7)
def baseline_A(df: pd.DataFrame) -> pd.DataFrame:
    """평가 A 기준값: (파일+제품군)별 train+val 구간 정상 행 중앙값 (팀원 방식 유지)."""
    ref = df[df["split_A"].isin(["train", "val"]) & (df["is_anomaly"] == 0)]
    base = ref.groupby("ds_product")[RATIO_VARS].median()
    out = base.reindex(df["ds_product"]).set_index(df.index)
    return out


def baseline_B(df: pd.DataFrame):
    """평가 B 기준값: 제품군별 학습(세트 1~4) 정상 행 중앙값.
    Q7: 학습에 없는 제품군은 학습 전체 정상 중앙값으로 대체하고 is_new_product=1로 표시."""
    ref = df[df["split_B"].isin(["train", "val"]) & (df["is_anomaly"] == 0)]
    base = ref.groupby("product_id")[RATIO_VARS].median()
    glob = ref[RATIO_VARS].median()
    out = base.reindex(df["product_id"]).set_index(df.index)
    is_new = out.isna().any(axis=1)
    out.loc[is_new] = glob.values
    return out, is_new.astype(int)


def make_rel_features(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Q6: 변화율 = 값 / 기준 − 1. |기준| < NEAR_ZERO 이면 차이값(값 − 기준)."""
    val = df[RATIO_VARS].to_numpy(); b = base[RATIO_VARS].to_numpy()
    near0 = np.abs(b) < NEAR_ZERO
    rel = np.where(near0, val - b, val / np.where(near0, 1, b) - 1)
    out = pd.DataFrame(rel, columns=[f"{v}_rel" for v in RATIO_VARS], index=df.index)
    out.attrs["near_zero_cells"] = int(near0.sum())
    return out
