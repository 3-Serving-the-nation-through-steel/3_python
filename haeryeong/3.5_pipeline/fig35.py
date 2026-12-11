import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus']=False
P=pd.read_csv('out/v5_성능_데이터셋별.csv'); D=pd.read_csv('out/v3_분포비교.csv')
fig,ax=plt.subplots(1,3,figsize=(15,4.4))
for a,sch,ttl in [(ax[0],'A','평가 A 모델(D3 train 학습) · 다른 데이터셋에 적용'),(ax[1],'B','평가 B 모델(D3·D4 학습) · 데이터셋별')]:
    q=P[(P.평가==sch)&~P.구간.str.contains('train')&~P.역할.str.contains('학습')]
    lab=[f"D{r.dataset}\n{'test' if r.dataset==3 else ''}" for r in q.itertuples()]
    x=np.arange(len(q)); w=.27
    a.bar(x-w,q.Recall,w,label='Recall',color='#2a6f97'); a.bar(x,q.Precision,w,label='Precision',color='#e07a5f'); a.bar(x+w,q.PR_AUC,w,label='PR-AUC',color='#81b29a')
    a.axhline(.7,ls='--',c='gray',lw=1); a.set_xticks(x); a.set_xticklabels([f"D{r.dataset}"+(" test" if r.dataset==3 and sch=='A' else (" valid" if r.dataset==5 and sch=='B' else (" test" if r.dataset==6 and sch=='B' else ''))) for r in q.itertuples()]); a.set_ylim(0,1.05); a.set_title(ttl,fontsize=10); a.legend(fontsize=8,loc='upper right')
ax[2].bar([f'D{d}' for d in D.dataset],D['KS평균(정상,D3train대비)'],color='#6d597a'); ax[2].set_title('정상 코일 분포 차이 (D3 train 정상 대비 KS 평균)',fontsize=10); ax[2].set_ylim(0,.6)
for i,v in enumerate(D['D3_train에_있는_제품군_행비율']): ax[2].text(i,D['KS평균(정상,D3train대비)'].iloc[i]+.01,f'본 제품군 {v:.0f}%',ha='center',fontsize=8)
fig.suptitle('합성 데이터 · 교육용 · 참고 · 승인 전',fontsize=9,y=.99); plt.tight_layout(); plt.savefig('out/fig35_데이터셋별.png',dpi=160)
