"""WBS 3.5 검증 v1210: 12/8 val35.py에서 경로를 인자로 바꾸고, case_id 중복을 실제로 세고, 유형별 재현율(복합 포함 기준)을 추가. 계산은 12/8과 같음."""
import sys, os, json, hashlib, numpy as np, pandas as pd
import argparse
ap=argparse.ArgumentParser(description='WBS 3.5 나머지 5개 데이터셋 동일 파이프라인 검증 (v1210)')
ap.add_argument('--csv-dir',required=True,help='tcm5_dataset_1~6.csv 폴더')
ap.add_argument('--manifest',required=True,help='공식 split_manifest.csv (r2)')
ap.add_argument('--rf-infer',required=True,help='3.6 추론 모듈 rf_infer 폴더 (rf_infer.py 위치)')
ap.add_argument('--out',default='out',help='결과 폴더')
ARGS=ap.parse_args()
sys.path.insert(0,ARGS.rf_infer); import rf_infer as R
from sklearn.metrics import average_precision_score
from scipy.stats import ks_2samp
OUT=ARGS.out.rstrip('/')+'/'; os.makedirs(OUT,exist_ok=True)
man=pd.read_csv(ARGS.manifest,low_memory=False)
raw={}; 
for i in range(1,7):
    p=os.path.join(ARGS.csv_dir,f'tcm5_dataset_{i}.csv'); d=pd.read_csv(p,low_memory=False); d['ds']=i; d['case_id']=[f'D{i}-{r:05d}' for r in range(len(d))]
    d['md5']=hashlib.md5(open(p,'rb').read()).hexdigest(); raw[i]=d
A=[c for c in raw[1].columns if c.startswith('Anomaly_')]
def typ(r):
    t=set()
    if r['Anomaly_Reduction']:t.add('Reduction')
    for k in range(1,6):
        for n in('Electric','Bearing','WorkRoll'):
            if r[f'Anomaly_{n}_{k}']:t.add(n)
    return 'Normal' if not t else (list(t)[0] if len(t)==1 else 'Multi')
for i,d in raw.items():
    d['is_anomaly']=d[A].any(axis=1).astype(int)
    anom=d[d.is_anomaly==1]; d.loc[anom.index,'atype']=anom.apply(typ,axis=1); d['atype']=d.atype.fillna('Normal')
    d['seen_A']=np.nan
c=pd.concat(raw.values(),ignore_index=True)
# 0. 기준 데이터와 일치 확인 (D3-D6 is_anomaly = 공식 manifest)
mm=man.set_index(['dataset_id','row_index'])
chk=[]
for i in range(1,7):
    d=raw[i]; ma=mm.loc[i].loc[range(len(d))]
    chk.append((i,len(d),len(ma),int((ma.is_anomaly.values!=d.is_anomaly.values).sum()),d.md5.iloc[0]))
pd.DataFrame(chk,columns=['dataset','raw_rows','manifest_rows','is_anomaly_불일치','raw_md5']).to_csv(OUT+'v1_원본_manifest_대조.csv',index=False,encoding='utf-8-sig'); print(chk)
# 1. 품질 점검
q=[]
nb=R.BASE
for i,d in raw.items():
    X=d[nb]
    q.append(dict(dataset=i,rows=len(d),중복case=int(d.case_id.duplicated().sum()),case_id형식불일치=int((~d.case_id.str.fullmatch(rf'D{i}-\d{{5}}')).sum()),입력46열_결측=int(X.isna().sum().sum()),전체_결측=int(d.drop(columns=['atype','seen_A','md5']).isna().sum().sum()),
      완전중복행=int(d[nb+A].duplicated().sum()),상수열=int((X.nunique()<=1).sum()),음수_force=int((d[[f'force_{k}' for k in range(1,6)]]<=0).sum().sum()),
      이상률=round(d.is_anomaly.mean()*100,2),이상수=int(d.is_anomaly.sum()),제품군수=int(d[R.KEY].drop_duplicates().shape[0])))
pd.DataFrame(q).to_csv(OUT+'v2_데이터_품질.csv',index=False,encoding='utf-8-sig')
# 2. 분포 비교 (D3 train 정상 기준)
ref=raw[3].merge(man[man.dataset_id==3][['row_index','split_A']],left_index=True,right_on='row_index')
ref=ref[(ref.split_A=='train')&(ref.is_anomaly==0)]
keys3=set(R._key(ref))
bt=pd.concat([raw[3],raw[4]]); bt=bt[bt.is_anomaly==0]; keysB=set(R._key(bt))
vars_=['thickness_entry','thickness_exit','width','ys_entry']+[f'{v}_{k}' for v in ['force','torque','motor_power','tension','gap','reduction','roll_speed'] for k in (3,)]
rows=[]
for i,d in raw.items():
    n=d[d.is_anomaly==0]; seen=np.array([k in keys3 for k in R._key(d)])
    r=dict(dataset=i,rows=len(d),이상률=round(d.is_anomaly.mean()*100,2),제품군수=int(d[R.KEY].drop_duplicates().shape[0]),D3_train에_있는_제품군_행비율=round(seen.mean()*100,1))
    ks=[]
    for v in vars_:
        r[f'{v}_중앙값차이%']=round((n[v].median()/ref[v].median()-1)*100,2); ks.append(ks_2samp(n[v],ref[v]).statistic)
    r['KS평균(정상,D3train대비)']=round(float(np.mean(ks)),3); r['KS최대']=round(float(np.max(ks)),3)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT+'v3_분포비교.csv',index=False,encoding='utf-8-sig')
# 이상 유형 구성
t=pd.crosstab(c.ds,c.atype); t.to_csv(OUT+'v4_이상유형구성.csv',encoding='utf-8-sig'); print(t)
# 3. 성능
MODEL=os.path.join(ARGS.rf_infer,'model'); bundle={'A':R.load(MODEL,'A'),'B':R.load(MODEL,'B')}
def metr(y,s,thr):
    p=(s>=thr).astype(int); tp=int((p&y).sum()); fp=int((p&(1-y)).sum()); fn=int(((1-p)&y).sum()); tn=int(((1-p)&(1-y)).sum())
    R_=tp/max(tp+fn,1); P_=tp/max(tp+fp,1); ap=average_precision_score(y,s) if y.sum() else np.nan
    return dict(n=len(y),이상=int(y.sum()),TP=tp,FP=fp,FN=fn,TN=tn,Recall=round(R_,4),Precision=round(P_,4),PR_AUC=round(ap,4),F1=round(2*P_*R_/max(P_+R_,1e-9),4))
perf=[];bytype=[]
sc={}
for sch in 'AB':
    thr=bundle[sch][1]['threshold']
    for i,d in raw.items():
        dd=d.copy(); s=bundle[sch][0].predict_proba(R.features(dd,sch,bundle[sch][1]).to_numpy(float))[:,1]; dd['s']=s; sc[(sch,i)]=dd[['case_id','s','is_anomaly','atype']]
        seen=np.array([k in set(map(tuple,bundle[sch][1]['group_median']['keys'])) for k in R._key(dd)]) if sch=='A' else np.array([k in keysB for k in R._key(dd)])
        # 구간 정의: D3는 분할 test만 (학습 구간은 참고)
        mask=np.ones(len(dd),bool); label='전체'
        if i==3:
            sp=man[man.dataset_id==3].sort_values('row_index')
            part={'A':[('test(6,017)','test'),('train+valid(학습·검증에 사용)',('train','valid'))],'B':[('D3 전체(B 학습에 사용)',None)]}[sch]
            for lab,v in part:
                m=np.ones(len(dd),bool) if v is None else sp.split_A.isin([v] if isinstance(v,str) else list(v)).values
                perf.append(dict(평가=sch,dataset=i,구간=lab,역할='참고(학습 포함)' if (v is None or v!='test') else 'A test',**metr(dd.is_anomaly.values[m],s[m],thr),본제품군행비율=round(seen[m].mean()*100,1)))
            continue
        role={('A',1):'A 모델 밖(전이)',('A',2):'A 모델 밖(전이)',('A',4):'A 모델 밖(전이)',('A',5):'A 모델 밖(전이)',('A',6):'A 모델 밖(전이)',
              ('B',1):'B 모델 밖(보조)',('B',2):'B 모델 밖(보조)',('B',4):'참고(B 학습에 사용)',('B',5):'B valid',('B',6):'B test'}[(sch,i)]
        perf.append(dict(평가=sch,dataset=i,구간=label,역할=role,**metr(dd.is_anomaly.values,s,thr),본제품군행비율=round(seen.mean()*100,1)))
        # 유형별 recall
        for tp_ in ['Reduction','Electric','Bearing','WorkRoll','Multi']:
            m=(dd.atype==tp_).values
            if m.sum(): bytype.append(dict(평가=sch,dataset=i,유형=tp_,건수=int(m.sum()),Recall=round(float((s[m]>=thr).mean()),3)))
P=pd.DataFrame(perf); P.to_csv(OUT+'v5_성능_데이터셋별.csv',index=False,encoding='utf-8-sig'); print(P.to_string())
pd.DataFrame(bytype).to_csv(OUT+'v6_유형별_Recall_한유형만_참고.csv',index=False,encoding='utf-8-sig')
# 12/10 기준 통일: 그 유형 라벨이 하나라도 켜진 코일 모두(복합 포함). 3.4·R.4와 같은 기준
G={'Reduction':['Anomaly_Reduction'],'Electric':[c for c in A if 'Electric' in c],'Bearing':[c for c in A if 'Bearing' in c],'WorkRoll':[c for c in A if 'WorkRoll' in c]}
t3=set(man[(man.dataset_id==3)&(man.split_A=='test')].case_id) if 'case_id' in man.columns else None
bt2=[]
for (sch,i),dd in sc.items():
    if i==3 and sch=='B': continue
    lab=raw[i].set_index('case_id')[A].astype(bool).reindex(dd.case_id)
    m0=dd.case_id.isin(t3).values if (i==3 and t3 is not None) else np.ones(len(dd),bool)
    p=(dd.s.values>=bundle[sch][1]['threshold'])
    for k,cols in G.items():
        m=lab[cols].any(axis=1).values&m0
        if m.sum(): bt2.append(dict(평가=sch,dataset=i,유형=k,건수=int(m.sum()),탐지=int((p&m).sum()),Recall=round(float((p&m).sum()/m.sum()),3)))
pd.DataFrame(bt2).to_csv(OUT+'v6_유형별_Recall_복합포함_1210.csv',index=False,encoding='utf-8-sig')
pd.concat([v.assign(평가=k[0],dataset=k[1]) for k,v in sc.items()]).to_csv(OUT+'v7_전체점수.csv.gz',index=False,compression='gzip')
