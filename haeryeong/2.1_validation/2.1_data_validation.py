# %% [markdown]
# # 2.1 6개 CSV 구조·라벨·출처 검증
# - 목적: TCM 6개 CSV가 계약(입력 51열 + 이상 라벨 16열 = 67열)대로인지, 결측·중복이 없는지, 팀 문서 값과 일치하는지 확인하고 데이터 명세를 만든다.
# - 사용법: 6개 파일이 있는 폴더를 `DATA_DIR`에 지정하고 위에서부터 실행한다. 결과는 `OUT_DIR`에 저장된다.
# - 출처: Jakubowski 외, TCM: Benchmark Datasets for Predictive Maintenance in Steel Manufacturing, Zenodo 11469702, CC BY 4.0.

# %%
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else Path(".")
OUT_DIR = Path("outputs/2.1"); OUT_DIR.mkdir(parents=True, exist_ok=True)
FILES = {n: DATA_DIR / f"tcm5_dataset_{n}.csv" for n in range(1, 7)}

# Zenodo 게시표(행 수·이상 행·제품 수·이상 유형 수)와 팀 문서의 집계값
ZENODO = {1: (20009, 1045, 4, 1), 2: (20001, 1035, 20, 1), 3: (20003, 981, 4, 4),
          4: (20001, 925, 20, 4), 5: (20005, 1031, 5, 4), 6: (20008, 954, 25, 4)}
TEAM_MULTI = {3: 22, 4: 17, 5: 19, 6: 32}                 # 다중 라벨 행 (최종본 1-5)
TEAM_GROUP = {                                              # 이상 그룹별 이상 행 (최종본 4-3)
    "Anomaly_Reduction": {3: 239, 4: 261, 5: 243, 6: 233},
    "Anomaly_Electric": {3: 329, 4: 237, 5: 316, 6: 291},
    "Anomaly_Bearing": {3: 152, 4: 185, 5: 204, 6: 171},
    "Anomaly_WorkRoll": {3: 280, 4: 255, 5: 287, 6: 280}}
# 변수군 → (구간, 의미, 단위). 단위는 최종본 1-3 컬럼 정의(Zenodo 설명 기반). roll_speed 는 단위 미기재.
SPEC = {
    "thickness_entry": ("Entry", "투입 강판 두께", "mm"), "width": ("Entry", "강판 폭", "mm"),
    "ys_entry": ("Entry", "투입 항복강도", "MPa"), "thickness_exit": ("Exit", "최종 두께", "mm"),
    "ys_exit": ("Exit", "최종 항복강도(가공경화 후)", "MPa"),
    "work_roll_diam": ("Stand", "작업 롤 지름", "mm"), "work_roll_mileage": ("Stand", "작업 롤 누적 주행거리(교체 시 0)", "km"),
    "reduction": ("Stand", "스탠드별 압하율", "비율"), "tension": ("Stand 0~5", "스탠드 앞뒤 장력(0 = 1번 앞)", "N"),
    "roll_speed": ("Stand", "작업 롤 선속도", "미기재"), "force": ("Stand", "압연력", "N"),
    "torque": ("Stand", "압연 토크", "N·m"), "gap": ("Stand", "롤갭", "mm"), "motor_power": ("Stand", "전동기 출력", "kW")}
checks = []          # (항목, 결과, 세부)
def check(name, ok, detail=""):
    checks.append({"항목": name, "결과": "통과" if ok else "불일치", "세부": detail})
    print(("[통과] " if ok else "[불일치] ") + name + (f" — {detail}" if detail else ""))

# %% [markdown]
# ## 1. 파일 존재·원본 해시(MD5)
# 팀원끼리 같은 파일인지 확인하는 기준이다(최종본 1-4 원본 관리 규칙).

# %%
missing = [str(p) for p in FILES.values() if not p.exists()]
if missing: sys.exit("없는 파일: " + ", ".join(missing))
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
meta = pd.DataFrame([{"dataset": n, "file": p.name, "bytes": p.stat().st_size, "md5": md5(p)} for n, p in FILES.items()])
print(meta.to_string(index=False))

# %% [markdown]
# ## 2. 구조: 67열(입력 51 + 라벨 16), 6개 파일 동일, 자료형

# %%
D = {n: pd.read_csv(p) for n, p in FILES.items()}
cols0 = list(D[1].columns)
LABELS = [c for c in cols0 if c.startswith("Anomaly_")]
INPUTS = [c for c in cols0 if c not in LABELS]
check("열 수 67 = 입력 51 + 라벨 16", len(cols0) == 67 and len(INPUTS) == 51 and len(LABELS) == 16, f"{len(cols0)} = {len(INPUTS)} + {len(LABELS)}")
check("6개 파일 열 이름·순서 동일", all(list(d.columns) == cols0 for d in D.values()))
check("입력 열은 모두 숫자형", all(pd.api.types.is_numeric_dtype(D[n][c]) for n in D for c in INPUTS))
check("라벨 16열은 모두 True/False(bool)", all(D[n][c].dtype == bool for n in D for c in LABELS))
fam = lambda c: re.sub(r"_\d+$", "", c)
spec_missing = sorted({fam(c) for c in INPUTS} - set(SPEC))
check("모든 입력 열의 의미·단위가 명세에 정의됨", not spec_missing, str(spec_missing))

# %% [markdown]
# ## 3. 결측·무한값·중복·상수열

# %%
rows = []
for n, d in D.items():
    x = d[INPUTS]
    rows.append({"dataset": n, "rows": len(d), "결측 셀": int(d.isna().sum().sum()), "무한값": int(np.isinf(x.to_numpy(dtype=float)).sum()),
                 "중복 행": int(d.duplicated().sum()), "상수 열": int((x.nunique() <= 1).sum())})
integrity = pd.DataFrame(rows); print(integrity.to_string(index=False))
check("결측 0, 무한값 0, 중복 행 0, 상수 열 0 (6개 파일)", int(integrity[["결측 셀", "무한값", "중복 행", "상수 열"]].to_numpy().sum()) == 0)

# %% [markdown]
# ## 4. 행 수·이상 행·제품 수·이상 유형 수를 Zenodo 게시표와 대조
# 제품 수는 (투입 두께, 최종 두께, 폭, 투입 항복강도) 조합 수다. Zenodo 의 제품 수는 3개 키와 4개 키가 모두 같게 나오는지도 확인한다.

# %%
rows = []
for n, d in D.items():
    anom = d[LABELS].any(axis=1)
    groups = [g for g in ["Anomaly_Reduction", "Anomaly_Electric", "Anomaly_Bearing", "Anomaly_WorkRoll"]
              if d[[c for c in LABELS if c.startswith(g)]].any().any()]
    k3 = d[["thickness_entry", "thickness_exit", "width"]].drop_duplicates().shape[0]
    k4 = d[["thickness_entry", "thickness_exit", "width", "ys_entry"]].drop_duplicates().shape[0]
    r = {"dataset": n, "rows": len(d), "anomaly_rows": int(anom.sum()), "anomaly_%": round(100 * anom.mean(), 2),
         "products_3key": k3, "products_4key": k4, "anomaly_groups": len(groups)}
    rows.append(r)
    z = ZENODO[n]
    check(f"D{n}: 행 수·이상 행·제품 수·이상 유형 수 = Zenodo 게시값", (len(d), int(anom.sum()), k4, len(groups)) == z,
          f"파일 {(len(d), int(anom.sum()), k4, len(groups))} / 게시 {z}")
overview = pd.DataFrame(rows); print(overview.to_string(index=False))
print("제품 수 합계(전체 파일 4키 조합 고유값):", pd.concat([d[["thickness_entry", "thickness_exit", "width", "ys_entry"]] for d in D.values()]).drop_duplicates().shape[0],
      "/ 3키:", pd.concat([d[["thickness_entry", "thickness_exit", "width"]] for d in D.values()]).drop_duplicates().shape[0])

# %% [markdown]
# ## 5. 라벨 구조: 그룹별 이상 행, 다중 라벨 행을 팀 문서(최종본 1-5, 4-3)와 대조

# %%
rows = []
for n, d in D.items():
    row = {"dataset": n}
    for g in TEAM_GROUP:
        row[g] = int(d[[c for c in LABELS if c.startswith(g)]].any(axis=1).sum())
    row["multi_label_rows"] = int((d[LABELS].sum(axis=1) > 1).sum())
    rows.append(row)
    if n in TEAM_MULTI:
        check(f"D{n}: 다중 라벨 행 = 팀 문서 {TEAM_MULTI[n]}", row["multi_label_rows"] == TEAM_MULTI[n], f"파일 {row['multi_label_rows']}")
        for g, t in TEAM_GROUP.items():
            check(f"D{n}: {g} 이상 행 = 팀 문서 {t[n]}", row[g] == t[n], f"파일 {row[g]}")
labels_tbl = pd.DataFrame(rows); print(labels_tbl.to_string(index=False))
stand = pd.DataFrame({n: D[n][LABELS].sum() for n in D}); stand.index.name = "label"

# %% [markdown]
# ## 6. 값의 범위와 물리 상식 점검, 정수값으로만 이루어진 열
# 정수값 열은 CSV 에 실수로 저장돼 있지만 값이 모두 정수다(예: width, ys, 장력, 압연력). 6개 파일이 같은 열 집합인지 본다.

# %%
all_in = pd.concat([d[INPUTS] for d in D.values()])
neg = {c: int((all_in[c] < 0).sum()) for c in INPUTS if c != "gap_1" and (all_in[c] < 0).any()}
check("음수 값 없음(전 열)", not neg, str(neg))
mil = [c for c in INPUTS if c.startswith("work_roll_mileage")]
check("work_roll_mileage 범위 0~120 km", all_in[mil].min().min() >= 0 and all_in[mil].max().max() <= 120, f"{all_in[mil].min().min()}~{all_in[mil].max().max()}")
check("압하율 reduction 0~1", ((all_in.filter(like='reduction') >= 0) & (all_in.filter(like='reduction') <= 1)).all().all())
int_cols = {n: [c for c in INPUTS if (D[n][c] == D[n][c].round()).all()] for n in D}
check("정수값 열 집합이 6개 파일에서 동일", all(int_cols[n] == int_cols[1] for n in D), f"{len(int_cols[1])}개: {int_cols[1][:6]}...")
print("행 순서와 롤 교체(mileage_1 감소) 횟수:", {n: int((D[n]['work_roll_mileage_1'].diff() < 0).sum()) for n in D})

# %% [markdown]
# ## 7. 데이터 명세표(data_spec.csv)와 검증 결과 저장

# %%
spec = []
for c in INPUTS:
    f = fam(c); sec, meaning, unit = SPEC[f]
    s = all_in[c]
    spec.append({"column": c, "group": f, "section": sec, "meaning": meaning, "unit": unit,
                 "dtype": "float64(정수값)" if c in int_cols[1] else "float64", "min": s.min(), "median": s.median(), "max": s.max(), "n_unique": s.nunique()})
for c in LABELS:
    spec.append({"column": c, "group": "label", "section": "Label", "meaning": "이상 라벨(" + ("압하율 스케줄" if "Reduction" in c else {"Electric": "전동기 효율 저하", "Bearing": "베어링(토크 증가)", "WorkRoll": "작업 롤 마찰 증가"}[c.split('_')[1]]) + ")",
                 "unit": "True/False", "dtype": "bool", "min": "", "median": "", "max": "", "n_unique": 2})
spec = pd.DataFrame(spec)
spec.to_csv(OUT_DIR / "data_spec.csv", index=False, encoding="utf-8-sig")
meta.to_csv(OUT_DIR / "file_manifest.csv", index=False, encoding="utf-8-sig")
overview.to_csv(OUT_DIR / "dataset_overview.csv", index=False, encoding="utf-8-sig")
labels_tbl.to_csv(OUT_DIR / "label_counts.csv", index=False, encoding="utf-8-sig")
res = pd.DataFrame(checks); res.to_csv(OUT_DIR / "validation_results.csv", index=False, encoding="utf-8-sig")
ok = (res["결과"] == "통과").all()
report = ["# 2.1 데이터 명세·검증 결과", "", f"- 검증 항목 {len(res)}개 중 통과 {int((res['결과']=='통과').sum())}개, 불일치 {int((res['결과']!='통과').sum())}개",
          "- 출처: Zenodo 11469702 (CC BY 4.0, 합성 데이터)", "- 한계: 합성 데이터이며 타임스탬프·코일 ID가 없다. 단위는 Zenodo 설명 기준이고 roll_speed 는 단위 미기재.",
          "", "## 파일(MD5)", "", meta.to_markdown(index=False) if hasattr(meta, "to_markdown") else meta.to_string(index=False), "",
          "## 데이터셋 개요", "", overview.to_string(index=False), "", "## 검증 결과", "", res.to_string(index=False)]
(OUT_DIR / "validation_report.md").write_text("\n".join(report), encoding="utf-8")
print("\n전체 판정:", "통과" if ok else "불일치 있음", "→", OUT_DIR.resolve())
