import pandas as pd, numpy as np, sys
c=pd.read_csv('/tmp/claude-0/repro/src/cases_r2.csv',low_memory=False)
c['ds']=c.case_id.str[1].astype(int)
st=[1,2,3,4,5]
def stand(r):
    for k in st:
        if r[f'Anomaly_Electric_{k}'] or r[f'Anomaly_Bearing_{k}'] or r[f'Anomaly_WorkRoll_{k}']: return k
    return 1 if r['Anomaly_Reduction'] else 0
res=[];det=[]
for ev,sp in [('A','split_A'),('B','split_B')]:
    tr=c[(c[sp]=='train')&(c.is_anomaly==0)]
    te=c[c[sp]=='test']
    cnt=tr.groupby('product_id').size()
    # leakage checks
    res.append((ev,'기준 풀 행 수(train 정상)',len(tr)))
    res.append((ev,'기준 풀에 valid/test 섞임',int(tr[sp].isin(['valid','test']).sum())))
    res.append((ev,'기준 풀에 이상 행 섞임',int(tr.is_anomaly.sum())))
    n=te.product_id.map(cnt).fillna(0)
    res.append((ev,'test 행 수',len(te)))
    res.append((ev,'test 중 train 정상 0건 제품군(비교 불가)',int((n==0).sum())))
    res.append((ev,'test 중 train 정상 1~29건 제품군(비교 불가)',int(((n>0)&(n<30)).sum())))
    res.append((ev,'test 중 train 정상 ≥30건 제품군(기준 가능)',int((n>=30).sum())))
    ta=te[te.is_anomaly==1]; na=ta.product_id.map(cnt).fillna(0)
    res.append((ev,'test 이상 코일 중 비교 불가',f"{int((na<30).sum())}/{len(ta)}"))
    # nearest mileage on anomalous stand
    ta=ta.copy(); ta['stand']=ta.apply(stand,axis=1)
    res.append((ev,'이상 스탠드 판별 불가(stand=0) 이상 코일',int((ta.stand==0).sum())))
    ok=ta[(na>=30).values & (ta.stand>0).values]
    gaps=[]
    g=tr.groupby('product_id')
    for pid,sub in ok.groupby('product_id'):
        ref=g.get_group(pid)
        for _,r in sub.iterrows():
            k=int(r.stand); m=ref[f'work_roll_mileage_{k}'].values
            gaps.append(np.abs(m-r[f'work_roll_mileage_{k}']).min())
    gaps=np.array(gaps)
    res.append((ev,'최근접 롤 주행거리 차(이상 코일 N)',len(gaps)))
    for q in (50,90,99,100): res.append((ev,f'  주행거리 차 {q}분위',round(float(np.percentile(gaps,q)),1)))
    rng=tr[[f'work_roll_mileage_{k}' for k in st]].agg(['min','max']).T
    res.append((ev,'  참고: train 정상 주행거리 범위(스탠드1)',f"{rng.iloc[0,0]:.0f}~{rng.iloc[0,1]:.0f}"))
    # ask for roll-campaign overlap: same group & near mileage but different campaign? skip
r=pd.DataFrame(res,columns=['평가','항목','값']); r.to_csv('out/check2_정상비교규칙.csv',index=False,encoding='utf-8-sig'); print(r.to_string())
