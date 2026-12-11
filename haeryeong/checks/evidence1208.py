import pandas as pd, numpy as np, re, sys
S=sys.argv[1]
c=pd.read_csv('/tmp/claude-0/repro/src/cases_r2.csv',low_memory=False).set_index('case_id')
h=pd.read_csv(f'{S}/deliver/ts/outputs/handoff_v0.2_초안.csv',encoding='utf-8-sig')
def run(h,ev,sp):
    tr=c[(c[sp]=='train')&(c.is_anomaly==0)]; g={k:v for k,v in tr.groupby('product_id')}
    refs=[];gap=[];stz=[]
    for _,r in h.iterrows():
        m=re.search(r'_(\d)$',str(r['근거_변수'])); k=int(m.group(1)) if m else None
        row=c.loc[r.case_id]
        for kk in range(1,6):
            if row[f'Anomaly_Electric_{kk}'] or row[f'Anomaly_Bearing_{kk}'] or row[f'Anomaly_WorkRoll_{kk}']: k=kk;break
        else:
            if row['Anomaly_Reduction']: k=1
        pid=row.product_id; ref=g.get(pid)
        if ref is None or len(ref)<30 or k is None: refs.append('비교 불가');gap.append(np.nan);stz.append(k);continue
        d=np.abs(ref[f'work_roll_mileage_{k}']-row[f'work_roll_mileage_{k}']); refs.append(d.idxmin());gap.append(d.min());stz.append(k)
    h=h.copy(); h['비교_스탠드']=stz; h['비교_정상코일']=refs; h['주행거리_차']=gap; return h
hb=h[h.eval_scheme=='B']; o=run(hb,'B','split_B')
o['D6_본제품군']=np.where(o.비교_정상코일=='비교 불가','처음 본 제품군(비교 불가)','본 제품군')
o.to_csv('out/B_오탐미탐_근거표_비교코일포함_v0.1_1208.csv',index=False,encoding='utf-8-sig')
print(o.groupby(['결과','D6_본제품군']).size()); print(o.columns.tolist())
# numeric check
print(307/331,641/954,307/311,641/1044)
