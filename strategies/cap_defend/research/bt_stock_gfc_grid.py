"""2008-09 시작 긴 구간에서 2008 이전 상장 종목만으로 방어·공격 칸을 전수로 다시 순위 낸다.
gfc_check.log 에서 채권 판(IEF·TLT)이 2017 시작과 반대로 기준선보다 크게 앞서 나와, 그 결과가 고른지 본다.
STIP·BNDX·GUNR 는 2008 이후 상장이라 뺀다."""
import os, sys, pickle, itertools
import numpy as np, pandas as pd
sys.path.insert(0, '/home/gmoh/mon/251229/strategies/cap_defend/research')
import bt_stock_pdbc_alt as m
import bt_stock_universe as u
OUT = '/home/gmoh/mon/251229/state/20261204-universe'
d = pickle.load(open(os.path.join(OUT, 'prices.pkl'), 'rb'))
adj = d['adj']; adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
SLOTS = (('IEF', 'TLT'), ('TIP',), ('GLD',), ('SLV',), ('XLE',))
V = {}
for s7 in (None, 'XLE', 'SLV'):
    off = u.CORE + ((s7,) if s7 else ())
    for k in range(1, 4):
        for sl in itertools.combinations(SLOTS, k):
            for pick in itertools.product(*sl):
                V['공격 %s | 방어 %s' % (s7 or '없음', '·'.join(('BIL',) + pick))] = (off, ('BIL',) + pick)
print('변형 수', len(V), flush=True)
allrows = {}
for wname, st in (('08판', '2008-09-01'), ('17판', '2017-01-01')):
    start = pd.Timestamp(st); end = adj.index.max()
    eqs = {a: {} for a in u.ANCHORS}
    for name, (off, dfn) in V.items():
        res = []
        for a in u.ANCHORS:
            e, _, _ = m.run(adj, divy, off, dfn, start, end, a)
            eqs[a][name] = e; res.append(m.stats(e))
        r = np.array(res)
        allrows.setdefault(name, {}).update({f'{wname}_cal': r[:, 2].mean(), f'{wname}_min': r[:, 2].min(),
                                            f'{wname}_cagr': r[:, 0].mean(), f'{wname}_mdd': r[:, 1].mean()})
    rk = np.zeros(len(V))
    for a in u.ANCHORS:
        rk += u.rank_sums(pd.DataFrame({k: eqs[a][k] for k in V}))
    rk /= len(u.ANCHORS)
    for k, n in enumerate(V): allrows[n][f'{wname}_rank'] = rk[k]
    print(wname, '끝', flush=True)
df = pd.DataFrame(allrows).T
df['both'] = (df['08판_rank'] + df['17판_rank']) / 2
df.to_csv(os.path.join(OUT, 'gfc_grid.csv'))
pd.set_option('display.width', 300)
print(df.sort_values('both').head(20).to_string(float_format=lambda x: '%.3f' % x))
for n in ('공격 없음 | 방어 BIL·GLD', '공격 없음 | 방어 BIL·IEF·GLD', '공격 없음 | 방어 BIL·TLT·GLD'):
    print('\n', n, '두 판 평균 순위 자리', int((df['both'] < df.loc[n, 'both']).sum()) + 1, '/', len(df))
