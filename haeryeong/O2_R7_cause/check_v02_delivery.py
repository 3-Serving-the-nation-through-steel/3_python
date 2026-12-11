"""v0.2 공식 전달본 형식 점검 + SHA256SUMS 생성.
사용법: python check_v02_delivery.py <전달 폴더> <split_manifest.csv> [--prefix RFbaseline_v0.2] [--expect A=307/4/24,B=641/403/313] [--write-sums]
점검(전달 형식 표 기준): ① 파일 이름 모델이름_버전_평가  ② CSV 열 case_id, score, pred_label, top_features(JSON 목록)
 ③ CSV 행 = split_manifest 의 평가 test 행과 case_id 집합이 정확히 같음(A 6,017 / B 20,008), 중복 없음  ④ JSON: feature_set 에 mileage 없음, threshold·decision_rule·metrics 포함
 ⑤ pred_label 이 score>=threshold 와 일치  ⑥ 기대한 TP/FP/FN 과 일치(--expect). 전부 통과하고 --write-sums 이면 SHA256SUMS 를 씁니다. JSON 의 status 는 바꾸지 않습니다(창민 님 결정 후 채택으로 변경).
"""
import argparse, hashlib, json, sys
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("manifest"); ap.add_argument("--prefix", default="RFbaseline_v0.2"); ap.add_argument("--expect", default=""); ap.add_argument("--write-sums", action="store_true"); a = ap.parse_args()
F = Path(a.folder); M = pd.read_csv(a.manifest, low_memory=False); res = []
def chk(name, ok, note=""): res.append((name, bool(ok), note)); print(("통과 " if ok else "실패 ") + name + (f" — {note}" if note else ""))
exp = {k: tuple(int(x) for x in v.split("/")) for k, v in (p.split("=") for p in a.expect.split(",") if p)}
jsons = sorted(F.glob(f"{a.prefix}*.json")); chk("JSON 파일 존재", jsons, ", ".join(j.name for j in jsons))
J = {}
for j in jsons:
    try: J[j.name] = json.load(open(j, encoding="utf-8"))
    except Exception as e: chk(f"{j.name} 읽기", False, str(e))
def find(o, keys):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in keys: return v
            r = find(v, keys)
            if r is not None: return r
    if isinstance(o, list):
        for v in o:
            r = find(v, keys)
            if r is not None: return r
    return None
for n, o in J.items():
    fs = o.get("features") if isinstance(o.get("features"), list) else find(o, {"feature_set", "features"}); chk(f"{n}: features(열 목록) 있음", fs is not None)
    if fs is not None: bad = [x for x in json.loads(json.dumps(fs)) if "mileage" in str(x).lower()] if isinstance(fs, list) else (["mileage"] if "mileage" in json.dumps(fs).lower() else []); chk(f"{n}: feature_set 에 mileage 없음", not bad, f"포함된 열 {len(bad)}개" if bad else "")
    for k in ("threshold", "decision_rule", "metrics"):
        chk(f"{n}: {k} 포함", find(o, {k, k + "_from_valid"}) is not None or (k == "threshold" and find(o, {"threshold_from_valid"}) is not None))
    print(f"   참고 {n}: status = {find(o, {'status'})!r}")
for ev, col, n_exp in (("A", "split_A", 6017), ("B", "split_B", 20008)):
    f = F / f"{a.prefix}_{ev}.csv"; chk(f"{f.name} 존재(이름 규칙)", f.exists())
    if not f.exists(): continue
    D = pd.read_csv(f, encoding="utf-8-sig"); need = ["case_id", "score", "pred_label", "top_features"]; miss = [c for c in need if c not in D]; chk(f"{f.name}: 필수 열", not miss, f"없는 열 {miss}" if miss else "")
    if "top_features" in D:
        def ok(v):
            try: return isinstance(json.loads(v), list)
            except Exception: return False
        chk(f"{f.name}: top_features 가 JSON 목록", D.top_features.map(ok).all())
    T = M[M[col] == "test"]; s1, s2 = set(D.case_id), set(T.case_id)
    chk(f"{f.name}: 행 수 {n_exp:,}", len(D) == n_exp, f"실제 {len(D):,}"); chk(f"{f.name}: case_id 중복 없음", D.case_id.is_unique)
    chk(f"{f.name}: case_id 집합 = manifest test", s1 == s2, f"부족 {len(s2 - s1)} / 초과 {len(s1 - s2)}")
    ie = {"A": 0, "B": 0}
    thr = None
    for n, o in J.items():
        ms = find(o, {"metrics"}); cand = [m for m in ms if isinstance(m, dict) and m.get("experiment", m.get("eval")) == ev] if isinstance(ms, list) else []
        t = (cand[0].get("threshold_from_valid", cand[0].get("threshold")) if cand else None)
        if t is None and n.endswith(f"_{ev}.json"): t = find(o, {"threshold", "threshold_from_valid"})
        if isinstance(t, (int, float)): thr = t
    if thr is not None and {"score", "pred_label"} <= set(D): chk(f"{f.name}: pred_label = (score >= threshold {thr:.6f})", ((D.score >= thr).astype(int) == D.pred_label).all(), f"불일치 {int(((D.score >= thr).astype(int) != D.pred_label).sum())}행")
    if ev in exp and s1 == s2:
        y = T.set_index("case_id").is_anomaly.astype(int).reindex(D.case_id).to_numpy(); p = D.pred_label.to_numpy(); tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
        chk(f"{f.name}: 정탐/오탐/미탐 = {exp[ev]}", (tp, fp, fn) == exp[ev], f"계산값 {tp}/{fp}/{fn}")
allok = all(r[1] for r in res); print(f"\n전체 {'통과' if allok else '실패'}: {sum(r[1] for r in res)}/{len(res)}")
if a.write_sums:
    if not allok: print("실패 항목이 있어 SHA256SUMS 를 쓰지 않았습니다."); sys.exit(1)
    fl = sorted(list(F.glob(f"{a.prefix}_*.csv")) + jsons); (F / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in fl)); print("SHA256SUMS 작성:", len(fl), "개 파일")
