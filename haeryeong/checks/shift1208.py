import pandas as pd, numpy as np
c=pd.read_csv('/tmp/claude-0/repro/src/cases_r2.csv',low_memory=False); c['ds']=c.case_id.str[1].astype(int)
tr=c[(c.split_B=='train')&(c.is_anomaly==0)]
vars_=[f'{v}_{k}' for v in ['force','torque','motor_power','tension','roll_speed','gap'] for k in range(1,6)]+[f'reduction_{k}' for k in range(1,6)]
med=tr.groupby('product_id')[vars_].median()
p=pd.read_csv('/tmp/claude-0/deliv02/RFbaseline_v0.2_B.csv',encoding='utf-8-sig').set_index('case_id')
rows=[]
for name,df in [('D3·D4 train 정상(자기 자신)',tr),('D5 valid 정상(처음 본 제품군)',None),('D6 test 정상(본 제품군)',c[(c.split_B=='test')&(c.is_anomaly==0)])]:
    if df is None: continue
    d=df[df.product_id.isin(med.index)]
    for fam in ['force','torque','motor_power','tension','gap','reduction']:
        cols=[v for v in vars_ if v.startswith(fam)]
        ratio=(d[cols].values/med.loc[d.product_id,cols].values-1)
        rows.append((name,fam,len(d),np.nanmedian(ratio)*100,np.nanpercentile(np.abs(ratio),95)*100))
# D4 vs D3 within train too
for ds in (3,4):
    d=tr[tr.ds==ds]
    for fam in ['force','torque','motor_power']:
        cols=[v for v in vars_ if v.startswith(fam)]
        ratio=(d[cols].values/med.loc[d.product_id,cols].values-1)
        rows.append((f'train 중 D{ds} 정상',fam,len(d),np.nanmedian(ratio)*100,np.nanpercentile(np.abs(ratio),95)*100))
r=pd.DataFrame(rows,columns=['집합','변수군','행수','중앙값_편차%','|편차|95분위%']).round(2)
r.to_csv('out/check3_D6_분포이동.csv',index=False,encoding='utf-8-sig'); print(r.to_string())
# FP rate by shift among D6 normals seen groups
te=c[(c.split_B=='test')].set_index('case_id'); te['pl']=p.pred_label; te['sc']=p.score
n=te[(te.is_anomaly==0)&te.product_id.isin(med.index)].copy()
cols=[v for v in vars_ if v.startswith(('force','torque','motor_power'))]
n['shift']=np.nanmedian(np.abs(n[cols].values/med.loc[n.product_id,cols].values-1),axis=1)*100
n['bin']=pd.qcut(n['shift'],5,labels=False,duplicates='drop')
g=n.groupby('bin').agg(건수=('pl','size'),평균이탈=('shift','mean'),오탐=('pl','sum')); g['오탐률%']=g.오탐/g.건수*100
print(g.round(2)); g.round(3).to_csv('out/check3b_D6_정상_이탈수준별_오탐률.csv',encoding='utf-8-sig')
# unseen vs seen FP and miss
te['seen']=te.product_id.isin(med.index)
t=te.groupby(['seen','is_anomaly']).agg(건수=('pl','size'),예측1=('pl','sum')).reset_index(); print(t)
t.to_csv('out/check3c_D6_본제품군_여부별.csv',index=False,encoding='utf-8-sig')
