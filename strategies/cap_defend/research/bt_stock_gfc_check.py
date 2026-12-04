"""2008 금융위기를 담은 긴 구간에서 방어 채권 유무를 같은 창 순위합으로 다시 본다 (토론 run-20261204T022718Z 남은 위험).
시작 2008-09-01(VEA·BIL 상장 뒤 230일 지표가 서는 첫 자리 근처). STIP 은 2010 상장이라 TIP 으로 대신한다."""
import os, sys, pickle
import numpy as np, pandas as pd
sys.path.insert(0, '/home/gmoh/mon/251229/strategies/cap_defend/research')
import bt_stock_pdbc_alt as m
import bt_stock_universe as u
OUT = '/home/gmoh/mon/251229/state/20261204-universe'
d = pickle.load(open(os.path.join(OUT, 'prices.pkl'), 'rb'))
adj = d['adj']; adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
CORE = u.CORE
V = {'A 기준선 BIL·GLD': ('BIL', 'GLD'), 'BIL·IEF·GLD': ('BIL', 'IEF', 'GLD'),
     'BIL·TIP·GLD (C 대용)': ('BIL', 'TIP', 'GLD'), 'BIL·IEF·TIP·GLD': ('BIL', 'IEF', 'TIP', 'GLD'),
     'B BIL·GLD·XLE': ('BIL', 'GLD', 'XLE'), 'BIL·TLT·GLD': ('BIL', 'TLT', 'GLD')}
for st in ('2008-09-01', '2010-01-01'):
    start = pd.Timestamp(st); end = adj.index.max()
    eqs = {a: {} for a in u.ANCHORS}; rows = {}
    for name, dfn in V.items():
        res, dd08, y08 = [], [], []
        for a in u.ANCHORS:
            e, _, _ = m.run(adj, divy, CORE, dfn, start, end, a)
            eqs[a][name] = e; res.append(m.stats(e))
            dd08.append(u.window_mdd(e, '2008-09-01', '2009-03-31'))
        r = np.array(res)
        rows[name] = dict(cal=r[:, 2].mean(), cal_min=r[:, 2].min(), cagr=r[:, 0].mean(), mdd=r[:, 1].mean(),
                          sharpe=r[:, 3].mean(), dd_gfc=np.nanmean(dd08))
    rk = np.zeros(len(V))
    for a in u.ANCHORS:
        rk += u.rank_sums(pd.DataFrame({k: eqs[a][k] for k in V}))
    rk /= len(u.ANCHORS)
    df = pd.DataFrame(rows).T; df['rank'] = rk
    print('\n== 시작', st, '(앵커 10곳 평균, 창 순위합)')
    print(df.sort_values('rank').to_string(float_format=lambda x: '%.3f' % x))
