"""TCM r2의 네 이상 그룹과 16개 원라벨의 중복 구조 분석.

실행: python 다중라벨_4그룹_분석_v0.1_20261207.py cases_D3-D6_r2.csv RFbaseline_v0.2_해령전달_1207.zip 출력폴더
원본 CSV 및 공식 예측 파일은 읽기만 한다.
"""
from __future__ import annotations

import json
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus'] = False

GROUPS = {'압하율': ['Anomaly_Reduction'],
          '전동기': [f'Anomaly_Electric_{i}' for i in range(1, 6)],
          '베어링': [f'Anomaly_Bearing_{i}' for i in range(1, 6)],
          '작업롤': [f'Anomaly_WorkRoll_{i}' for i in range(1, 6)]}


def export(df, out, name):
    df.to_csv(out / name, index=False, encoding='utf-8-sig')


def main(cases_path, predictions_zip, output_path):
    out = Path(output_path); out.mkdir(parents=True, exist_ok=True)
    cols = ['case_id', 'dataset_id', 'is_anomaly', 'anomaly_type', 'split_A', 'split_B'] + [c for v in GROUPS.values() for c in v]
    d = pd.read_csv(cases_path, usecols=cols)
    assert d.case_id.is_unique and not d[cols].isna().any().any()
    labels = d[[c for v in GROUPS.values() for c in v]].astype(int)
    assert labels.isin([0, 1]).all().all()
    g = pd.DataFrame({k: labels[v].eq(1).any(axis=1) for k, v in GROUPS.items()})
    raw_n = labels.sum(axis=1)
    group_n = g.sum(axis=1)
    assert d.is_anomaly.eq(raw_n.gt(0).astype(int)).all()
    assert d.anomaly_type.eq('Multi').equals(raw_n.ge(2))

    by_dataset = []
    for ds, idx in d.groupby('dataset_id').groups.items():
        n = len(idx)
        row = {'데이터셋': f'D{ds}', '전체': n, '정상': int(raw_n.loc[idx].eq(0).sum()),
               '이상_1원라벨': int(raw_n.loc[idx].eq(1).sum()),
               '이상_2원라벨': int(raw_n.loc[idx].eq(2).sum()),
               '서로다른_2그룹': int(group_n.loc[idx].eq(2).sum()),
               '같은그룹_복수스탠드': int((raw_n.loc[idx].eq(2) & group_n.loc[idx].eq(1)).sum())}
        row.update({name: int(g.loc[idx, name].sum()) for name in g})
        by_dataset.append(row)
    export(pd.DataFrame(by_dataset), out, '01_데이터셋별_다중라벨현황.csv')

    overlaps = []
    for a, b in combinations(GROUPS, 2):
        hit = g[a] & g[b]
        overlaps.append({'그룹A': a, '그룹B': b, '동시발생': int(hit.sum()),
                         **{f'D{i}': int(hit[d.dataset_id.eq(i)].sum()) for i in (3,4,5,6)},
                         'A에서_B_동반율': float(hit.sum() / g[a].sum()),
                         'B에서_A_동반율': float(hit.sum() / g[b].sum())})
    export(pd.DataFrame(overlaps).sort_values('동시발생', ascending=False), out, '02_서로다른그룹_조합.csv')

    raw_both = raw_n.eq(2)
    within = []
    for name, parts in GROUPS.items():
        m = raw_both & group_n.eq(1) & g[name]
        within.append({'그룹': name, '같은그룹_복수스탠드': int(m.sum()),
                       '사례_앞5개': ', '.join(d.loc[m, 'case_id'].head(5))})
    export(pd.DataFrame(within), out, '03_같은그룹_복수스탠드.csv')

    # 각 코일의 4차원 이진 벡터: 모델 입력이 아니라 후속 다중 라벨 학습용 참값이다.
    case_groups = d[['case_id', 'dataset_id', 'split_A', 'split_B', 'is_anomaly']].copy()
    for name in GROUPS: case_groups[name] = g[name].astype(int)
    case_groups['원라벨_개수'] = raw_n
    case_groups['그룹_개수'] = group_n
    case_groups['그룹_조합'] = g.apply(lambda r: '+'.join(r.index[r]) if r.any() else '정상', axis=1)
    export(case_groups, out, '04_코일별_4그룹_라벨.csv')

    with zipfile.ZipFile(predictions_zip) as z:
        results = []
        for scheme in ('A', 'B'):
            p = pd.read_csv(z.open(f'RFbaseline_v0.2_{scheme}.csv'), usecols=['case_id','pred_label'])
            t = case_groups.loc[case_groups[f'split_{scheme}'].eq('test')].merge(p,on='case_id',validate='one_to_one')
            assert len(t)==len(p) and set(t.case_id)==set(p.case_id)
            for name in GROUPS:
                pos=t[t[name].eq(1)]
                results.append({'평가':scheme,'대상':name,'이상건수':len(pos),'이상탐지건수':int(pos.pred_label.sum()),
                                '이상탐지율':float(pos.pred_label.mean()) if len(pos) else np.nan})
            for name, mask in [('원라벨_2개',t.원라벨_개수.eq(2)),('서로다른_2그룹',t.그룹_개수.eq(2)),
                               ('같은그룹_복수스탠드',t.원라벨_개수.eq(2)&t.그룹_개수.eq(1))]:
                pos=t[mask]
                results.append({'평가':scheme,'대상':name,'이상건수':len(pos),'이상탐지건수':int(pos.pred_label.sum()),
                                '이상탐지율':float(pos.pred_label.mean()) if len(pos) else np.nan})
        export(pd.DataFrame(results),out,'05_RFv02_이상그룹별_탐지율.csv')

    # 그림: 서로 다른 두 그룹의 동시 발생 횟수. 대각선은 개별 양성 코일 수.
    names=list(GROUPS)
    mat=np.array([[(g[a]&g[b]).sum() for b in names] for a in names],dtype=int)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    by=pd.DataFrame(by_dataset)
    x=np.arange(len(by));axes[0].bar(x,by['같은그룹_복수스탠드'],label='동일 그룹의 복수 스탠드')
    axes[0].bar(x,by['서로다른_2그룹'],bottom=by['같은그룹_복수스탠드'],label='서로 다른 두 그룹')
    axes[0].set(xticks=x,xticklabels=by.데이터셋,title='두 원라벨이 켜진 코일의 구성',ylabel='코일 수')
    axes[0].legend(fontsize=8)
    im=axes[1].imshow(mat,cmap='Blues')
    axes[1].set(xticks=range(4),yticks=range(4),xticklabels=names,yticklabels=names,
                title='그룹 동시 발생 횟수 (대각선은 각 그룹 전체)')
    for (i,j),num in np.ndenumerate(mat):
        axes[1].text(j,i,str(num),ha='center',va='center',color='white' if num>mat.max()*.5 else 'black')
    fig.colorbar(im,ax=axes[1],shrink=.8)
    fig.savefig(out/'06_4그룹_동시발생.png',dpi=180);plt.close(fig)
    print('전체',len(d),'원라벨2개',int(raw_both.sum()),'서로다른그룹',int(group_n.eq(2).sum()),
          '동일그룹복수스탠드',int((raw_both & group_n.eq(1)).sum()))


if __name__=='__main__':
    if len(sys.argv)!=4: raise SystemExit(__doc__)
    main(*sys.argv[1:])
