"""RFbaseline_v0.2 : r2 분할, valid로만 설정·임계값 선택, test 1회 평가
A = 원래 46열 + 제품군 train 정상 중앙값 대비 배율 30열 + 물리 비율 10열
B = 원래 46열 + 물리 비율 10열 (제품군 편차 피처 제외: 해령 pre.json B_base_model_drops, D5·D6은 학습에 없던 제품군)
RF 설정(n_estimators=300, balanced_subsample, min_samples_leaf=2, random_state=42)은 3.1 스크리닝과 같음. 공식 v0.1(트리 100개·입력 51열, 롤 주행거리 포함)과는 다름
임계값: SOA 5-3 규칙 = valid에서 Recall>=0.70·Precision>=0.30 만족 중 F1 최대, 없으면 F1 최대 + '목표 미달'
  (A·B 공통. 평가 A 임계값을 평가 B에 옮겨 쓰지 않음. A는 split_A valid(D3), B는 split_B valid(D5)에서 각각 고름)
[v0.2.2 주석 정정 1210 · 해령] v0.1과의 차이(발표 13장 원인 ① 정정 근거)
  v0.1도 평가 B 임계값을 D5 valid에서 따로 골랐음(01_export_rf_predictions.py threshold_on_validation,
  metadata threshold_from_valid A 0.225317 / B 0.227445). 'B 임계값을 A 값으로 사용'은 사실이 아님.
  v0.1 B 규칙: Recall>=0.70 중 F1 최대(Precision 하한 없음, A만 Precision>=0.30). v0.2: A·B 모두 Recall>=0.70·Precision>=0.30.
  다만 v0.1 B 모델은 D5 valid에서 Recall>=0.70일 때 Precision이 최대 0.249라 하한을 걸었어도 0.30을 못 맞춤.
  → v0.1 B 오탐 1,946건의 주된 원인은 임계값이 아니라 입력(원값 51열·롤 주행거리, 제품군 차이를 원값으로 학습).
  두 임계값이 0.225 / 0.227로 비슷해 'A 값을 썼다'로 오해된 것으로 보임. 코드 동작은 v0.2.1과 같고 주석만 바뀜.
"""
import json, hashlib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix
SRC='src/cases_r2.csv'
d = pd.read_csv(SRC); BASE = json.load(open('src/pre.json'))['features']; y = d.is_anomaly.astype(int).to_numpy()
V=['reduction','force','torque','motor_power','roll_speed','gap']
def pick(yv, sv):
    p,r,t=precision_recall_curve(yv,sv); p,r=p[:-1],r[:-1]; f1=2*p*r/np.clip(p+r,1e-12,None); ok=(r>=.7)&(p>=.3)
    i=np.argmax(np.where(ok,f1,-1)) if ok.any() else np.argmax(f1); return float(t[i]), bool(ok.any())
def build(col, with_group):
    X=d[BASE].copy()
    if with_group:
        med=d[(d[col]=='train')&(y==0)].groupby('product_id')[[f'{v}_{s}' for v in V for s in range(1,6)]].median()
        M=med.reindex(d.product_id); has=M.notna().all(axis=1).to_numpy()
        for v in V:
            for s in range(1,6): c=f'{v}_{s}'; X[f'ratio_{c}']=np.where(has,d[c].to_numpy()/M[c].to_numpy(),1.0)
    for s in range(1,6):
        X[f'pw_per_tq_speed_{s}']=d[f'motor_power_{s}']/(d[f'torque_{s}']*d[f'roll_speed_{s}']); X[f'tq_per_force_{s}']=d[f'torque_{s}']/d[f'force_{s}']
    return X
md5=hashlib.md5(open(SRC,'rb').read()).hexdigest(); summary={}
TARGET={'A':'Recall ≥ 0.70 그리고 Precision ≥ 0.30','B':'Recall ≥ 0.70 그리고 PR-AUC ≥ 0.20'}
for sch,col,grp,rule in [('A','split_A',True,'D3 시간순 train 10,959 / valid 3,027 / test 6,017, 제외 0'),('B','split_B',False,'D3·D4 train 40,004 → D5 valid 20,005 → D6 test 20,008')]:
    X=build(col,grp); cols=list(X.columns); Xn=X.to_numpy(float)
    tr,va,te=[(d[col]==k).to_numpy() for k in ('train','valid','test')]
    m=RandomForestClassifier(n_estimators=300,class_weight='balanced_subsample',min_samples_leaf=2,n_jobs=-1,random_state=42).fit(Xn[tr],y[tr])
    s=m.predict_proba(Xn)[:,1]; th,feas=pick(y[va],s[va]); pr=(s>=th).astype(int)
    tn,fp,fn,tp=confusion_matrix(y[te],pr[te]).ravel(); R=tp/(tp+fn); P=tp/max(tp+fp,1); ap=average_precision_score(y[te],s[te])
    met = (R>=.7 and P>=.3) if sch=='A' else (R>=.7 and ap>=.2)
    imp=pd.Series(m.feature_importances_,index=cols)
    # top_features: 이 코일에서 정상 기준과 가장 많이 벗어난 변수 5개 (A: 같은 제품군 train 정상 중앙값 대비, B: 물리 비율의 train 정상 중앙값 대비)
    if grp:
        rc=[c for c in cols if c.startswith('ratio_')]; R_=X[rc].to_numpy(float); names=[c[6:] for c in rc]
    else:
        rc=[c for c in cols if c.startswith(('pw_per','tq_per'))]; base=X.loc[(d[col]=='train')&(y==0),rc].median()
        R_=(X[rc]/base).to_numpy(float); names=rc
    L=np.abs(np.log(np.clip(R_,1e-9,None))); top=[]
    for i in np.where(te)[0]:
        o=np.argsort(-L[i])[:5]; top.append(json.dumps([{"var":names[j],"ratio":round(float(R_[i,j]),3)} for j in o],ensure_ascii=False))
    out=pd.DataFrame({'case_id':d.loc[te,'case_id'].to_numpy(),'score':np.round(s[te],6),'pred_label':pr[te],'pred_type':'','pred_stand':'','top_features':top})
    out.to_csv(f'out/predictions/RFbaseline_v0.2_{sch}.csv',index=False,encoding='utf-8')
    meta={'model_name':'RFbaseline','model_version':'v0.2','eval_scheme':sch,'feature_set':'main+ratio' if grp else 'main+physics',
      'features':cols,'n_features':len(cols),'excluded':'Anomaly_ 16열, is_anomaly, work_roll_mileage_1~5, case_id·seq·product_id',
      'split_rule':rule,'threshold':round(th,6),'decision_rule':f'점수 {th:.3f} 이상이면 이상으로 예측 (valid에서 SOA 5-3 규칙으로 선택)',
      'valid_target_feasible':feas,'target_rule':TARGET[sch],'target_met':bool(met),
      'metrics':{'pr_auc':round(ap,4),'recall':round(R,4),'precision':round(P,4),'f1':round(2*P*R/(P+R),4),'n_eval':int(te.sum()),'TP':int(tp),'FP':int(fp),'FN':int(fn),'TN':int(tn),'valid_pr_auc':round(average_precision_score(y[va],s[va]),4)},
      'rf_params':{'n_estimators':300,'class_weight':'balanced_subsample','min_samples_leaf':2,'random_state':42},
      'cases_file':'cases_D3-D6_r2.csv','cases_md5':md5,'sklearn':sklearn.__version__,'status':'재현 실행(현수) · 모델 담당(창민·해령) 승인 전'}
    json.dump(meta,open(f'out/predictions/RFbaseline_v0.2_{sch}.json','w'),ensure_ascii=False,indent=1)
    summary[sch]=meta['metrics']|{'threshold':meta['threshold'],'valid_feasible':feas,'target_met':meta['target_met']}
    print(sch,summary[sch],flush=True)
    te_df=d.loc[te,['anomaly_type']].assign(y=y[te],p=pr[te]); print(' missed by type', te_df[(te_df.y==1)&(te_df.p==0)].anomaly_type.value_counts().to_dict(), ' pos', te_df[te_df.y==1].anomaly_type.value_counts().to_dict())
json.dump(summary,open('out/v02_summary.json','w'),ensure_ascii=False,indent=1)
