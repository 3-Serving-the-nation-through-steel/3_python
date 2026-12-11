from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
d=Document()
sec=d.sections[0]; sec.left_margin=sec.right_margin=Cm(2); sec.top_margin=sec.bottom_margin=Cm(1.8)
st=d.styles['Normal']; st.font.name='Malgun Gothic'; st.font.size=Pt(10); st.element.rPr.rFonts.set(qn('w:eastAsia'),'Malgun Gothic')
def H(t,l=1):
    p=d.add_heading(t,l)
    for r in p.runs: r.font.name='Malgun Gothic'; r._element.rPr.rFonts.set(qn('w:eastAsia'),'Malgun Gothic'); r.font.color.rgb=RGBColor(0x1F,0x2D,0x4D)
def P(t,b=False):
    p=d.add_paragraph(); r=p.add_run(t); r.bold=b; p.paragraph_format.space_after=Pt(3); return p
def shade(c,col):
    tcPr=c._tc.get_or_add_tcPr(); s=OxmlElement('w:shd'); s.set(qn('w:val'),'clear'); s.set(qn('w:fill'),col); tcPr.append(s)
def T(rows,w,head=True):
    t=d.add_table(rows=len(rows),cols=len(rows[0])); t.style='Table Grid'
    for i,r in enumerate(rows):
        for j,v in enumerate(r):
            c=t.cell(i,j); c.width=Cm(w[j]); c.text=''; run=c.paragraphs[0].add_run(str(v)); run.font.size=Pt(9)
            if i==0 and head: run.bold=True; shade(c,'DCE3F0')
    d.add_paragraph().paragraph_format.space_after=Pt(2)
t=d.add_heading('모델 및 비교 기준 확인 회신',0)
P('회신자 해령 · 기준 2026-12-08 · 요청서 v1.1(12/7 19:50) 회신 · 합성 데이터 · 교육용 · 사후 분류 · 원인 확정 아님')
P('확인 범위: 공식 전달본 4개 파일과 제가 가진 원본 CSV·공식 split_manifest r2. 팀의 cases_D3-D6_r2.csv 원본 파일은 받지 못해 MD5를 직접 대조하지 못했습니다(아래 결정 대기).')
H('0. 한눈에 보기')
T([['구분','항목','상태'],
['완료','공식 파일 확인(CSV·JSON·SHA256SUMS·분할·혼동행렬)','불일치 0건. 표기 정정 제안 1건'],
['완료','정상 비교 규칙 검토 (기준 풀 오염·비교 불가 처리)','규칙대로 동작, 오염 0건'],
['완료','D6 분포 이동 확인','모터 전력만 이동, 나머지 변수는 이동 없음'],
['완료','성능 문구 통일안 (SOA·성능 보고서)','문안 작성(5장), 창민 확인 필요'],
['진행 중','B 후보 14건 사례별 근거표','14건 ID 미수령. 전체 716건 근거표와 조회 코드는 준비'],
['결정 대기','JSON status "채택" 전환','창민 승인자·시각 필요. 갱신 코드 준비됨'],
['결정 대기','cases_D3-D6_r2.csv MD5 대조','해당 원본 파일 필요']],[2.2,8.3,6.5])
H('1. 공식 파일 확인 (12/10 기한)')
P('공식 파일명 / 모델 버전 / 평가 구분 / 지문 / 승인 상태 / 대조 결과를 한 표로 적었습니다.')
T([['파일','모델·평가','SHA256 (SHA256SUMS 대조)','승인 상태','대조 결과'],
['RFbaseline_v0.2_A.csv','RFbaseline v0.2 · A','일치','승인 전','test 6,017행 = 공식 분할, 중복 0'],
['RFbaseline_v0.2_A.json','〃','일치','status "재현 실행(현수) · 모델 담당 승인 전"','임계값 0.296858, 86열, mileage 없음'],
['RFbaseline_v0.2_B.csv','RFbaseline v0.2 · B','일치','승인 전','test 20,008행 = 공식 분할, 중복 0'],
['RFbaseline_v0.2_B.json','〃','일치','status 동일','임계값 0.310415, 56열, mileage 없음']],[3.6,3.0,2.6,4.0,3.8])
T([['평가','TP / FP / FN / TN (현물)','문서 값','Recall','Precision','PR-AUC','목표 판정'],
['A','307 / 4 / 24 / 5,682','일치','0.927 (307/331)','0.987','0.987','달성 (Recall≥0.70 그리고 Precision≥0.30)'],
['B','641 / 403 / 313 / 18,651','일치','0.672 (641/954)','0.614','0.747','미달 (Recall 0.70 미달, PR-AUC 0.20 이상은 충족)']],[1.2,3.6,1.6,2.6,1.8,1.6,4.6])
P('· pred_label은 score ≥ JSON 임계값으로 다시 계산해 두 평가 모두 전부 일치했습니다. 정답은 제 cases 파일(원본 CSV에서 재구성)로 계산했습니다.')
P('· JSON의 cases_md5는 496ad3e8…으로 명세서 값과 같습니다. 다만 이는 JSON에 적힌 값이며, 해당 파일 자체는 제게 없어 확인하지 못했습니다.')
P('· 정정 제안: 평가 A Recall은 307/331 = 0.92749라 소수 셋째 자리는 0.927입니다. 명세서 v0.4와 범위 기술서 v1.3은 0.928로 적혀 있습니다(JSON의 0.9275를 한 번 더 반올림한 값). 목표 판정에는 영향이 없으며 0.927로 통일을 제안합니다.',True)
P('· 임계값은 valid에서만 고르고(Recall≥0.70·Precision≥0.30 중 F1 최대, 두 평가 모두 valid_target_feasible=true) 목표 판정은 test에서 한 번만 합니다. 이 두 규칙은 5장 문구에 따로 적었습니다.')
H('2. 실행 정보 검토와 status 갱신')
P('JSON 키는 명세서 ⑥ 표와 일치합니다(feature_set, features, n_features, split_rule, threshold, valid_target_feasible, target_rule, target_met, metrics, rf_params, cases_md5, status). 채택 시 status를 "채택"으로 바꾸고 승인자·시각을 넣은 뒤 SHA256SUMS를 다시 만들어야 합니다. adopt_status.py가 승인자·시각 없이는 실행되지 않게 만들었고, 창민 승인 전에는 실행하지 않았습니다.')
H('3. 정상 비교 규칙 검토 (12/8 인계 전)')
T([['점검','평가 A','평가 B'],
['기준 풀 = 같은 평가의 train 정상','10,426행','38,098행'],
['기준 풀에 valid/test/이상 행 섞임','0 / 0','0 / 0'],
['test 중 비교 불가(해당 제품군 train 정상 30건 미만)','0건','2,344건 (처음 본 제품군, 11.7%)'],
['test 이상 코일 중 비교 불가','0 / 331','126 / 954 (13.2%)'],
['롤 주행거리 최근접 차이 (이상 스탠드 기준)','최대 0.2','최대 0.8 (99분위 0.3)']],[8,4,5])
P('결론: 규칙은 명세서 ④⑤와 같게 동작합니다. 이상 스탠드가 없는 Reduction(압하율) 이상은 스탠드 1로 가정했습니다(K7 합의 확인이 필요한 가정). B에서 비교 불가 코일은 교육 사례 후보에서 빼거나 "비교 불가" 사례로 따로 다뤄야 합니다.')
H('4. 오탐·미탐 근거와 D6 분포 이동 (12/9 18:00)')
P('다빈 님의 B 후보 14건 case_id 목록이 묶음에 없어 사례별 근거표는 만들지 못했습니다. 대신 D6의 오탐 403건·미탐 313건 전체(716건)에 근거 변수·z값·비교 정상 코일·주행거리 차를 붙인 표를 만들었습니다. 14건 ID를 받으면 이 표에서 바로 뽑아 회신할 수 있습니다.')
T([['D6 구분','오탐(정상인데 이상 표시)','미탐(이상인데 놓침)'],
['본 제품군(비교 가능)','297건','276건'],
['처음 본 제품군(비교 불가)','106건','37건']],[6,5.5,5.5])
P('분포 이동 확인 (D6 정상 코일, 본 제품군을 train 정상 제품군 중앙값과 비교):')
T([['변수군','D6 중앙값 편차','D6 |편차| 95분위','train 95분위'],
['압연력','-0.01%','6.0%','6.2%'],['토크','-0.01%','8.0%','7.8%'],['장력','+0.01%','4.4%','5.2%'],['롤 갭','0.00%','5.7%','6.3%'],['압하율','0.00%','7.4%','7.4%'],['모터 전력','+2.92%','40.3%','27.9%']],[4,4,4.5,4.5])
P('모터 전력만 D6에서 흩어짐이 커졌습니다(95분위 27.9% → 40.3%). 정상 코일의 모터 전력·압연력·토크 이탈이 클수록 오탐률이 커졌습니다(하위 20% 0.9% → 상위 20% 2.9%). 처음 본 제품군의 정상 오탐률은 4.8%(106/2,218), 본 제품군은 1.8%(297/16,836)입니다. 따라서 "D6 변화율"로 보이는 값에는 실제 이상과 모터 전력 분포 이동이 섞여 있어, 모터 전력 근거는 사례 설명에 쓸 때 주의가 필요합니다. 원인 확정이 아니라 관측입니다.')
H('5. 성능 문구 통일안 (SOA·성능 보고서, 12/9)')
T([['평가','권장 문구'],
['A','평가 A(D3 시간순, test 6,017건): Recall 0.927 · Precision 0.987 · PR-AUC 0.987. 목표(Recall ≥ 0.70 그리고 Precision ≥ 0.30) 달성.'],
['B','평가 B(D3·D4 학습 → D5 검증 → D6 평가, test 20,008건): Recall 0.672 · PR-AUC 0.747 (Precision 0.614). 목표(Recall ≥ 0.70 그리고 PR-AUC ≥ 0.20) 미달 — Recall이 0.70에 못 미치고 PR-AUC는 0.20 이상.'],
['공통','임계값은 valid에서만 선택(Recall ≥ 0.70·Precision ≥ 0.30 중 F1 최대), 목표 판정은 test에서 1회. 평가 A와 B는 분할이 달라 직접 비교하지 않고 각각 보고. "완료"로 표시하지 않음.'],
['참고(승인 전)','B Recall 95% 구간(롤 구간 단위 부트스트랩) 0.606~0.739에 0.70이 포함됨.']],[2.5,14.5])
H('6. 결정 대기')
T([['필요한 것','누구에게','쓰임'],
['B 후보 14건 case_id 목록','다빈','사례별 근거표 회신(12/9 18:00)'],
['status "채택" 승인자·시각','창민','JSON 갱신, SHA256SUMS 재생성(12/10)'],
['cases_D3-D6_r2.csv 원본 (MD5 496ad3e8…)','현수','MD5 직접 대조'],
['A Recall 표기 0.927 통일 여부','창민','명세서·범위 기술서 수정'],
['Reduction 스탠드 1 가정, 비교 불가 코일 사례 처리','창민·다빈','사례 선정 기준']],[6.5,3.5,7])
P('실제 코드, DB, 배포 결과는 확인하지 않았습니다. 새로 만든 표는 모두 "참고 · 승인 전"입니다.')
d.save('out/모델_비교기준_확인_회신_v0.1_1208.docx')
