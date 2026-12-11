import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
Q=pd.read_csv('out/v2_데이터_품질.csv'); D=pd.read_csv('out/v3_분포비교.csv'); P=pd.read_csv('out/v5_성능_데이터셋별.csv'); Ty=pd.read_csv('out/v4_이상유형구성.csv'); K=pd.read_csv('out/v1_원본_manifest_대조.csv'); Wt=pd.read_csv('out/v6_유형별_Recall.csv')
d=Document(); s=d.sections[0]; s.left_margin=s.right_margin=Cm(1.8); s.top_margin=s.bottom_margin=Cm(1.6)
st=d.styles['Normal']; st.font.name='Malgun Gothic'; st.font.size=Pt(10); st.element.rPr.rFonts.set(qn('w:eastAsia'),'Malgun Gothic')
def H(t,l=1):
    p=d.add_heading(t,l)
    for r in p.runs: r.font.name='Malgun Gothic'; r._element.rPr.rFonts.set(qn('w:eastAsia'),'Malgun Gothic'); r.font.color.rgb=RGBColor(0x1F,0x2D,0x4D)
def Pp(t,b=False):
    p=d.add_paragraph(); r=p.add_run(t); r.bold=b; p.paragraph_format.space_after=Pt(3)
def T(rows,w):
    t=d.add_table(rows=len(rows),cols=len(rows[0])); t.style='Table Grid'
    for i,r in enumerate(rows):
        for j,v in enumerate(r):
            c=t.cell(i,j); c.width=Cm(w[j]); c.text=''; run=c.paragraphs[0].add_run(str(v)); run.font.size=Pt(8.5)
            if i==0:
                run.bold=True; sh=OxmlElement('w:shd'); sh.set(qn('w:val'),'clear'); sh.set(qn('w:fill'),'DCE3F0'); c._tc.get_or_add_tcPr().append(sh)
    d.add_paragraph().paragraph_format.space_after=Pt(1)
d.add_heading('나머지 5개 데이터셋 동일 파이프라인 검증 (WBS 3.5)',0)
Pp('작성 해령 · 2026-12-08 · 합성 데이터 · 교육용 · 사후 분류 · 원인 확정 아님 · 참고 · 승인 전')
H('1. 무엇을 어떻게 검증했나')
Pp('기준 데이터셋은 D3입니다. 나머지 D1, D2, D4, D5, D6에 RFbaseline v0.2와 같은 파이프라인(라벨 만들기 → 입력 46열 → 평가별 입력 열 만들기 → 모델 → 공식 임계값 → 지표)을 그대로 적용했습니다. 모델과 임계값은 rf_infer 모듈이 만든 v0.2(공식 전달본과 SHA256까지 같음)를 고정해서 썼고, 데이터셋별로 다시 학습하거나 임계값을 다시 고르지 않았습니다. A 모델은 D3 train으로 학습(임계값 0.296858), B 모델은 D3·D4 train으로 학습(임계값 0.310415)한 것입니다.')
H('2. 파이프라인 점검')
T([['점검','결과'],
['원본 6개 CSV 행 수 = 공식 split_manifest r2','6개 모두 일치 (D1 20,009 · D2 20,001 · D3 20,003 · D4 20,001 · D5 20,005 · D6 20,008)'],
['정답 16열에서 만든 is_anomaly = manifest is_anomaly','불일치 0건 (6개 데이터셋)'],
['입력 46열 결측 · 전체 결측 · 완전 중복행 · 상수 열 · 압연력 0 이하','모두 0건'],
['case_id 형식 D{데이터셋}-{행 5자리}','6개 모두 중복 없음'],
['work_roll_mileage 입력 제외','모델 입력에 없음. 값을 바꿔도 점수 불변(추론 모듈 검증)']],[8,9.5])
H('3. 데이터셋별 분포 비교')
r=[['데이터셋','행 수','이상률','제품군 수','이상 유형 (Reduction/Electric/Bearing/WorkRoll/Multi)','D3 train에 있는 제품군 행','정상 분포 차이 KS 평균']]
for i in range(6):
    t=Ty.iloc[i]; x=D.iloc[i]; q=Q.iloc[i]
    r.append([f'D{i+1}',f'{x.rows:,}',f'{q.이상률}% ({q.이상수:,})',int(x.제품군수),f'{t.Reduction}/{t.Electric}/{t.Bearing}/{t.WorkRoll}/{t.Multi}',f'{x["D3_train에_있는_제품군_행비율"]:.0f}%',f'{x["KS평균(정상,D3train대비)"]:.3f}'])
T(r,[1.7,1.7,2.4,1.6,5.2,2.4,2.5])
Pp('· D1·D2에는 압하율(Reduction) 이상만 있습니다. 전기·베어링·작업 롤 이상은 D3~D6에만 있습니다.')
Pp('· 제품군(두께·폭·항복강도 조합)이 데이터셋마다 다릅니다. D1·D2·D4·D5·D6의 제품군은 D3 train 정상 코일에 하나도 없습니다(0%). D3 안에서는 train과 test가 같은 제품군을 씁니다(KS 0.007).')
Pp('· 같은 변수도 정상 중앙값이 달라집니다. 예: 투입 두께는 D1·D2·D4·D6에서 D3보다 약 14% 얇고, D5는 약 22% 얇습니다. 제품군 구성이 다르기 때문입니다.')
H('4. 성능 (고정 모델·공식 임계값)')
Pp('평가 A 모델(D3 시간순 train 학습)을 D3 test와 나머지 데이터셋 전체에 적용한 결과입니다. D3 test만 공식 평가 A이고, 나머지는 전이 확인용입니다.',True)
a=[['데이터셋','구간','이상','TP / FP / FN / TN','Recall','Precision','PR-AUC','본 제품군 행']]
for x in P[(P.평가=='A')&~P.구간.str.contains('train')].itertuples(): a.append([f'D{x.dataset}',x.구간,x.이상,f'{x.TP} / {x.FP:,} / {x.FN} / {x.TN:,}',f'{x.Recall:.3f}',f'{x.Precision:.3f}',f'{x.PR_AUC:.3f}',f'{x.본제품군행비율:.0f}%'])
T(a,[1.6,2.2,1.4,4.4,1.6,1.8,1.6,2.2])
Pp('평가 B 모델(D3·D4 학습)을 데이터셋별로 적용한 결과입니다. D5는 valid, D6는 공식 test입니다. D3·D4는 학습에 쓰여 참고로만 두고 성능으로 보지 않습니다.',True)
b=[['데이터셋','역할','이상','TP / FP / FN / TN','Recall','Precision','PR-AUC','본 제품군 행']]
for x in P[(P.평가=='B')&~P.역할.str.contains('학습')].itertuples(): b.append([f'D{x.dataset}',x.역할,x.이상,f'{x.TP} / {x.FP:,} / {x.FN} / {x.TN:,}',f'{x.Recall:.3f}',f'{x.Precision:.3f}',f'{x.PR_AUC:.3f}',f'{x.본제품군행비율:.0f}%'])
T(b,[1.6,2.4,1.4,4.2,1.6,1.8,1.6,2.2])
Pp('· D6 행은 공식 전달본과 같습니다(641/403/313/18,651). D5 Recall 0.699는 임계값을 소수 여섯째 자리로 반올림해 생기는 1건 차이이고, 공식 valid 값은 0.7003(722/1,031)입니다.')
d.add_picture('out/fig35_데이터셋별.png',width=Cm(17.4))
H('5. 결과를 읽는 법')
Pp('① 평가 A 모델은 다른 데이터셋으로 옮겨지지 않습니다. 새 제품군에서는 "같은 제품군 정상 대비 배율" 30열이 1.0으로 채워지고 원래 열의 스케일도 달라, Recall은 0.51~0.89로 흩어지고 Precision은 0.06~0.09, PR-AUC는 0.07~0.21로 떨어집니다. 평가 A의 높은 점수(D3 test Recall 0.927·Precision 0.987)는 "같은 제품군을 이미 본" 조건에서만 나온 값입니다.')
w=Wt[(Wt.평가=='B')&(Wt.유형=='WorkRoll')]; 
Pp(f'② 평가 B 모델의 약점은 데이터셋이 바뀌어도 같습니다. 작업 롤 이상 Recall은 학습에 쓰인 D4에서 1.000이지만 처음 보는 D5 {w[w.dataset==5].Recall.iloc[0]:.3f}, D6 {w[w.dataset==6].Recall.iloc[0]:.3f}입니다. 전기 이상은 0.993으로 안정적이고 압하율은 D1·D2 0.93~0.95, D5 0.92, D6 0.81입니다.')
Pp('③ D1·D2(압하율만, B 학습에 쓰이지 않음)에서 B 모델은 Recall 0.93~0.95를 내지만 정상 코일 오탐이 각각 3,010건, 1,613건으로 Precision이 0.25~0.37입니다. 압하율 이상은 잡지만 새 제품군의 정상까지 이상으로 표시하는 경향입니다.')
Pp('④ 평가 B의 Recall이 0.70 안팎(D5 0.699, D6 0.672)에 머문다는 점은 두 데이터셋에서 같게 나왔습니다. D6 단독 결과가 우연이라기보다 구조적인 수준이라는 근거로 쓸 수 있습니다.')
H('6. 한계와 후속')
Pp('· 같은 합성 생성기에서 나온 데이터셋이라 실제 설비 간 일반화를 뜻하지 않습니다.')
Pp('· 공식 분할에서 D1·D2는 aux_train이지만 v0.2 학습(40,004행)에는 쓰이지 않았습니다. 보조 학습에 쓸지는 R.7(평가 B 개선) 단계에서 창민 님과 정할 일이며, 이번에는 시도하지 않았습니다.')
Pp('· 이 표는 SOA·성능 보고서(3.7)와 평가 B 개선(R.7)의 근거로 쓸 수 있습니다. 공식 수치(12/15 v0.2)는 바꾸지 않았습니다.')
d.save('out/데이터셋별_동일파이프라인_검증_v0.1_1208.docx')
