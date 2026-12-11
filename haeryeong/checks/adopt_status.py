"""공식 전달본 status를 '채택'으로 바꾸고 SHA256SUMS를 다시 만든다. 창민 승인 후에만 실행.
사용: python adopt_status.py --dir 전달폴더 --approver 창민 --at "2026-12-10 10:00"
(승인자·시각이 없으면 실행하지 않는다)"""
import argparse, json, hashlib, os
a=argparse.ArgumentParser(); a.add_argument('--dir',required=True); a.add_argument('--approver',required=True); a.add_argument('--at',required=True); a=a.parse_args()
for ev in 'AB':
    p=os.path.join(a.dir,f'RFbaseline_v0.2_{ev}.json'); j=json.load(open(p,encoding='utf-8'))
    j['status']='채택'; j['approved_by']=a.approver; j['approved_at']=a.at
    json.dump(j,open(p,'w',encoding='utf-8'),ensure_ascii=False,indent=2)
names=[f'RFbaseline_v0.2_{e}.{x}' for e in 'AB' for x in ('csv','json')]
with open(os.path.join(a.dir,'SHA256SUMS'),'w') as f:
    for n in names: f.write(hashlib.sha256(open(os.path.join(a.dir,n),'rb').read()).hexdigest()+'  '+n+'\n')
print('갱신 완료:',names)
