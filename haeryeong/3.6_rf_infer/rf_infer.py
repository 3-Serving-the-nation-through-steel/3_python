"""RFbaseline v0.2 추론 모듈 (WBS 3.6) — 학습·저장·추론·출력 검사를 한 파일에.
합성 데이터 · 교육용 · 사후 분류 · 원인 확정 아님. AI 판정은 참고, 사람이 확인.

쓰는 법
  학습+저장 : python rf_infer.py fit     --cases cases_D3-D6_r2.csv --manifest-col split_A --scheme A --out model/
  예측       : python rf_infer.py predict --input new_coils.csv --scheme A --model model/ --out predictions/
  출력 검사  : python rf_infer.py check   --csv RFbaseline_v0.2_A.csv --json RFbaseline_v0.2_A.json
  파이썬에서 : from rf_infer import load, predict_df, predict_one
설정(RF 300그루·balanced_subsample·min_samples_leaf 2·seed 42, 입력 열, 임계값 선택 규칙)은 RFbaseline_v0.2와 같다.
"""
import argparse, json, os, sys, warnings
import numpy as np, pandas as pd

MODEL_NAME, MODEL_VERSION = 'RFbaseline', 'v0.2'
KEY = ['thickness_entry', 'thickness_exit', 'width', 'ys_entry']          # 제품군 4키
V = ['reduction', 'force', 'torque', 'motor_power', 'roll_speed', 'gap']
GROUP_COLS = [f'{v}_{s}' for v in V for s in range(1, 6)]                 # A의 제품군 비교 30열
BASE = ['thickness_entry', 'thickness_exit', 'width', 'ys_entry', 'ys_exit'] \
    + [f'work_roll_diam_{s}' for s in range(1, 6)] + [f'reduction_{s}' for s in range(1, 6)] \
    + [f'tension_{s}' for s in range(0, 6)] + [f'roll_speed_{s}' for s in range(1, 6)] \
    + [f'force_{s}' for s in range(1, 6)] + [f'torque_{s}' for s in range(1, 6)] \
    + [f'gap_{s}' for s in range(1, 6)] + [f'motor_power_{s}' for s in range(1, 6)]
assert len(BASE) == 46
FORBIDDEN_PREFIX = ('Anomaly_', 'is_anomaly', 'work_roll_mileage')          # 입력으로 쓰지 않음
OUT_COLS = ['case_id', 'score', 'pred_label', 'pred_type', 'pred_stand', 'top_features']
TARGET = {'A': 'Recall ≥ 0.70 그리고 Precision ≥ 0.30', 'B': 'Recall ≥ 0.70 그리고 PR-AUC ≥ 0.20'}


def _key(df):
    return list(zip(*[df[c].astype(float).round(6) for c in KEY]))


def input_check(df):
    """입력 표 검사. 문제 목록을 돌려준다(빈 목록이면 통과)."""
    errs = [f'필수 열 없음: {c}' for c in BASE if c not in df.columns]
    if 'case_id' not in df.columns: errs.append('필수 열 없음: case_id')
    elif df.case_id.duplicated().any(): errs.append('case_id 중복')
    ok = [c for c in BASE if c in df.columns]
    if ok and df[ok].isna().any().any(): errs.append(f'빈 값(NaN) 있음: {int(df[ok].isna().any(axis=1).sum())}행')
    return errs


def features(df, scheme, ref):
    """모델 입력 만들기. A = 46 + 제품군 배율 30 + 물리 비율 10, B = 46 + 물리 비율 10.
    A에서 train 정상이 없는 제품군은 배율 1.0(=정상과 같음)으로 둔다(학습 때와 같은 처리)."""
    X = df[BASE].copy()
    if scheme == 'A':
        med = pd.DataFrame(ref['group_median']['values'], index=pd.MultiIndex.from_tuples([tuple(k) for k in ref['group_median']['keys']]), columns=GROUP_COLS)
        M = med.reindex(pd.MultiIndex.from_tuples(_key(df)))
        has = M.notna().all(axis=1).to_numpy()
        for c in GROUP_COLS:
            X[f'ratio_{c}'] = np.where(has, df[c].to_numpy() / M[c].to_numpy(), 1.0)
    for s in range(1, 6):
        X[f'pw_per_tq_speed_{s}'] = df[f'motor_power_{s}'] / (df[f'torque_{s}'] * df[f'roll_speed_{s}'])
        X[f'tq_per_force_{s}'] = df[f'torque_{s}'] / df[f'force_{s}']
    return X


def _topfeat(X, scheme, ref, n=5):
    """정상 대비 이탈이 큰 변수 5개. 모델 중요도가 아님."""
    cols = list(X.columns)
    if scheme == 'A':
        rc = [c for c in cols if c.startswith('ratio_')]; R = X[rc].to_numpy(float); names = [c[6:] for c in rc]
    else:
        rc = [c for c in cols if c.startswith(('pw_per', 'tq_per'))]
        R = (X[rc] / pd.Series(ref['physics_base'])[rc]).to_numpy(float); names = rc
    L = np.abs(np.log(np.clip(R, 1e-9, None))); out = []
    for i in range(len(X)):
        o = np.argsort(-L[i])[:n]
        out.append(json.dumps([{"var": names[j], "ratio": round(float(R[i, j]), 3)} for j in o], ensure_ascii=False))
    return out


def pick_threshold(y, s):
    """valid에서 Recall≥0.70·Precision≥0.30을 만족하는 점 중 F1 최대. 없으면 F1 최대(feasible=False)."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s); p, r = p[:-1], r[:-1]
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None); ok = (r >= .7) & (p >= .3)
    i = np.argmax(np.where(ok, f1, -1)) if ok.any() else np.argmax(f1)
    return float(t[i]), bool(ok.any())


def fit(cases, scheme, split_col, out):
    """학습. train으로만 학습·기준값 계산, valid로만 임계값 선택. 모델·기준값을 out 폴더에 저장."""
    import joblib, sklearn
    from sklearn.ensemble import RandomForestClassifier
    d = cases.reset_index(drop=True); y = d.is_anomaly.astype(int).to_numpy()
    tr = (d[split_col] == 'train').to_numpy(); va = (d[split_col] == 'valid').to_numpy()
    ref = {}
    if scheme == 'A':
        med = d[tr & (y == 0)].assign(_k=_key(d[tr & (y == 0)])).groupby('_k')[GROUP_COLS].median()
        ref['group_median'] = {'keys': [list(k) for k in med.index], 'values': med.to_numpy().tolist()}
    else:
        P = pd.DataFrame({f'{a}_{s}': 0 for a in ('pw_per_tq_speed', 'tq_per_force') for s in range(1, 6)}, index=d.index)
        X0 = features(d, 'B', {})
        pc = [c for c in X0.columns if c.startswith(('pw_per', 'tq_per'))]
        ref['physics_base'] = X0.loc[tr & (y == 0), pc].median().to_dict()
    X = features(d, scheme, ref); cols = list(X.columns)
    m = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample', min_samples_leaf=2, n_jobs=-1, random_state=42).fit(X.to_numpy(float)[tr], y[tr])
    s = m.predict_proba(X.to_numpy(float))[:, 1]
    th, feas = pick_threshold(y[va], s[va])
    ref.update(scheme=scheme, features=cols, threshold=round(th, 6), valid_target_feasible=feas, sklearn=sklearn.__version__,
               model_name=MODEL_NAME, model_version=MODEL_VERSION, status='참고 · 승인 전', target_rule=TARGET[scheme])
    os.makedirs(out, exist_ok=True)
    joblib.dump(m, os.path.join(out, f'{MODEL_NAME}_{MODEL_VERSION}_{scheme}.joblib'), compress=3)
    json.dump(ref, open(os.path.join(out, f'{MODEL_NAME}_{MODEL_VERSION}_{scheme}_reference.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    return ref, s


def load(model_dir, scheme):
    import joblib
    m = joblib.load(os.path.join(model_dir, f'{MODEL_NAME}_{MODEL_VERSION}_{scheme}.joblib'))
    ref = json.load(open(os.path.join(model_dir, f'{MODEL_NAME}_{MODEL_VERSION}_{scheme}_reference.json'), encoding='utf-8'))
    return m, ref


def predict_df(df, scheme, bundle, with_top=True):
    """여러 코일 예측 → 인터페이스 명세서 ⑥ 형식(case_id, score, pred_label, pred_type, pred_stand, top_features)."""
    m, ref = bundle
    errs = input_check(df)
    if errs: raise ValueError('입력 오류: ' + '; '.join(errs))
    X = features(df, scheme, ref)
    if list(X.columns) != ref['features']: raise ValueError('입력 열 목록이 학습 때와 다름')
    s = m.predict_proba(X.to_numpy(float))[:, 1]
    return pd.DataFrame({'case_id': df.case_id.to_numpy(), 'score': np.round(s, 6),
                         'pred_label': (s >= ref['threshold']).astype(int), 'pred_type': '', 'pred_stand': '',
                         'top_features': _topfeat(X, scheme, ref) if with_top else ''})


def predict_one(row, scheme, bundle):
    """코일 1건(dict 또는 Series). 화면용: score는 %로 표시하지 않는다. 판정은 참고용."""
    df = pd.DataFrame([dict(row)])
    r = predict_df(df, scheme, bundle).iloc[0].to_dict()
    r['top_features'] = json.loads(r['top_features']); r['threshold'] = bundle[1]['threshold']
    return r


def check_output(csv, js, expect_ids=None):
    """예측 CSV·JSON이 명세서 ⑥ 규칙에 맞는지 검사. 문제 목록 반환."""
    p = pd.read_csv(csv, encoding='utf-8-sig'); j = json.load(open(js, encoding='utf-8')); e = []
    if list(p.columns) != OUT_COLS: e.append(f'열 이름/순서 다름: {list(p.columns)}')
    if p.case_id.duplicated().any(): e.append('case_id 중복')
    if not p.pred_label.isin([0, 1]).all(): e.append('pred_label이 0/1이 아님')
    if not ((p.score >= j['threshold']).astype(int) == p.pred_label).all(): e.append('pred_label ≠ (score ≥ threshold)')
    if any('mileage' in f for f in j['features']): e.append('입력 열에 mileage 포함')
    if j.get('feature_set', '') and 'mileage' in j['feature_set']: e.append('feature_set에 mileage')
    if j['n_features'] != len(j['features']): e.append('n_features 불일치')
    if expect_ids is not None and set(p.case_id) != set(expect_ids): e.append('case_id가 평가 test 구간과 다름')
    n = os.path.basename(csv)
    if not n.startswith(f'{MODEL_NAME}_{MODEL_VERSION}_') and not n.endswith(('_A.csv', '_B.csv')): e.append('파일 이름 규칙 위반')
    return e


def _cli():
    a = argparse.ArgumentParser(); sp = a.add_subparsers(dest='cmd', required=True)
    f = sp.add_parser('fit'); f.add_argument('--cases', required=True); f.add_argument('--split-col', required=True); f.add_argument('--scheme', required=True, choices='AB'); f.add_argument('--out', required=True)
    p = sp.add_parser('predict'); p.add_argument('--input', required=True); p.add_argument('--scheme', required=True, choices='AB'); p.add_argument('--model', required=True); p.add_argument('--out', required=True)
    c = sp.add_parser('check'); c.add_argument('--csv', required=True); c.add_argument('--json', required=True)
    g = a.parse_args()
    if g.cmd == 'fit':
        ref, _ = fit(pd.read_csv(g.cases, low_memory=False), g.scheme, g.split_col, g.out); print('저장 완료. 임계값', ref['threshold'], '입력 열', len(ref['features']))
    elif g.cmd == 'predict':
        out = predict_df(pd.read_csv(g.input), g.scheme, load(g.model, g.scheme)); os.makedirs(g.out, exist_ok=True)
        fn = os.path.join(g.out, f'{MODEL_NAME}_{MODEL_VERSION}_{g.scheme}.csv'); out.to_csv(fn, index=False, encoding='utf-8'); print('저장', fn, len(out), '행')
    else:
        e = check_output(g.csv, g.json); print('통과' if not e else '\n'.join(e)); sys.exit(1 if e else 0)

if __name__ == '__main__': _cli()
