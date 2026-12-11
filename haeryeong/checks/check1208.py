import pandas as pd, numpy as np, json, hashlib, sys
D='/tmp/claude-0/deliv02/'; M='/tmp/claude-0/deliver_manifest.csv'
man=pd.read_csv('SCRATCH/deliver/2.4/outputs/2.4/split_manifest.csv'.replace('SCRATCH',sys.argv[1]))
cases=pd.read_csv('/tmp/claude-0/repro/src/cases_r2.csv')
out=[]
# 1 SHA
import subprocess
for l in open(D+'SHA256SUMS'):
    h,f=l.split(); f=f.lstrip('*')
    ok=hashlib.sha256(open(D+f,'rb').read()).hexdigest()==h
    out.append(('SHA256',f,'일치' if ok else '불일치'))
for ev,sp,n,tp in [('A','split_A',6017,'307/4/24/5682'),('B','split_B',20008,'641/403/313/18651')]:
    p=pd.read_csv(D+f'RFbaseline_v0.2_{ev}.csv',encoding='utf-8-sig'); j=json.load(open(D+f'RFbaseline_v0.2_{ev}.json'))
    ids=set(man[man[sp]=='test'].apply(lambda r:f"D{r.dataset_id}-{r.row_index:05d}",axis=1))
    out.append((ev,'case_id=공식 test',f"{len(p)}행/{len(ids)}행, 집합일치={set(p.case_id)==ids}, 중복={p.case_id.duplicated().sum()}"))
    y=cases.set_index('case_id').loc[p.case_id,'is_anomaly'].values
    thr=j['threshold']; lab=(p.score>=thr).astype(int).values
    cm=((lab&y).sum(),(lab&(1-y)).sum(),((1-lab)&y).sum(),((1-lab)&(1-y)).sum())
    out.append((ev,'임계값(JSON 원값)',repr(thr)))
    out.append((ev,'pred_label=score≥thr 재계산 일치',str((lab==p.pred_label.values).all())))
    out.append((ev,'TP/FP/FN/TN 현물',"/".join(map(str,cm))+f" (문서 {tp})"))
    m=j['metrics']; out.append((ev,'JSON metrics',json.dumps({k:m[k] for k in m if k in('recall','precision','pr_auc','f1','tp','fp','fn','tn','TP','FP','FN','TN')},ensure_ascii=False)))
    out.append((ev,'features 수 / mileage 포함',f"{j.get('n_features')} / {any('mileage' in f for f in j['features'])}"))
    out.append((ev,'status',j.get('status')))
    out.append((ev,'target_rule/target_met',f"{j.get('target_rule')} / {j.get('target_met')}"))
    out.append((ev,'cases_md5(JSON)',str(j.get('cases_md5'))))
    out.append((ev,'valid_target_feasible',str(j.get('valid_target_feasible'))))
pd.DataFrame(out,columns=['평가','항목','결과']).to_csv('out/check1_공식파일대조.csv',index=False,encoding='utf-8-sig')
print(pd.DataFrame(out).to_string())
