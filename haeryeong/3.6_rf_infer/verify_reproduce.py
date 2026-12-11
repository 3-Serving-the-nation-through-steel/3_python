"""공식 전달본과 추론 모듈 결과가 같은지 대조. 사용: python verify_reproduce.py cases.csv 공식전달폴더 작업폴더"""
import sys, json, hashlib, os, pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rf_infer as R
cases, off, work = sys.argv[1:4]
d = pd.read_csv(cases, low_memory=False); rows = []
for sch, col in (('A', 'split_A'), ('B', 'split_B')):
    ref, _ = R.fit(d, sch, col, os.path.join(work, 'model')); b = R.load(os.path.join(work, 'model'), sch)
    te = d[d[col] == 'test']; out = R.predict_df(te, sch, b)
    os.makedirs(os.path.join(work, 'pred'), exist_ok=True); fn = os.path.join(work, 'pred', f'RFbaseline_v0.2_{sch}.csv'); out.to_csv(fn, index=False, encoding='utf-8')
    o = pd.read_csv(os.path.join(off, f'RFbaseline_v0.2_{sch}.csv'), encoding='utf-8-sig'); oj = json.load(open(os.path.join(off, f'RFbaseline_v0.2_{sch}.json')))
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    rows.append((sch, '임계값', ref['threshold'], oj['threshold'], ref['threshold'] == oj['threshold']))
    rows.append((sch, '입력 열 목록', len(ref['features']), len(oj['features']), ref['features'] == oj['features']))
    rows.append((sch, 'score 최대 차이', float(np.abs(out.score.values - o.score.values).max()), 0, bool((out.score.values == o.score.values).all())))
    rows.append((sch, 'pred_label 일치', int((out.pred_label.values != o.pred_label.values).sum()), 0, bool((out.pred_label.values == o.pred_label.values).all())))
    rows.append((sch, 'top_features 일치', int((out.top_features.values != o.top_features.values).sum()), 0, bool((out.top_features.values == o.top_features.values).all())))
    rows.append((sch, 'CSV SHA256', sha(fn)[:12], sha(os.path.join(off, f'RFbaseline_v0.2_{sch}.csv'))[:12], sha(fn) == sha(os.path.join(off, f'RFbaseline_v0.2_{sch}.csv'))))
    e = R.check_output(fn, os.path.join(off, f'RFbaseline_v0.2_{sch}.json'), expect_ids=te.case_id)
    rows.append((sch, '출력 형식 검사', '통과' if not e else e, '통과', not e))
r = pd.DataFrame(rows, columns=['평가', '항목', '추론 모듈', '공식 전달본', '일치']); print(r.to_string()); r.to_csv(os.path.join(work, 'verify_result.csv'), index=False, encoding='utf-8-sig')
