"""토론 run-20261204T025742Z 사전 점검 1~4 와 참고 점검(STIP 판). A=BIL·GLD, I=BIL·IEF·GLD, C=BIL·STIP·GLD."""
import sys, pickle
sys.path.insert(0, '/home/gmoh/mon/251229/strategies/cap_defend/research')
import numpy as np, pandas as pd
import bt_stock_aftertax as t, bt_stock_pdbc_alt as m
from bt_stock_universe import CORE, ANCHORS, window_mdd
d = pickle.load(open('/home/gmoh/mon/251229/state/20261204-universe/prices.pkl', 'rb'))
adj = d['adj']; adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
A, I, C = ('BIL', 'GLD'), ('BIL', 'IEF', 'GLD'), ('BIL', 'STIP', 'GLD')
END = adj.index.max()

def pre(dfn, st, en=END):
    r, dd = [], []
    for a in ANCHORS:
        e, _, _ = m.run(adj, divy, CORE, dfn, pd.Timestamp(st), pd.Timestamp(en), a)
        r.append(m.stats(e)); dd.append(window_mdd(e, '2021-01-01', '2023-12-31'))
    r = np.array(r); return r[:, 2].mean(), r[:, 2].min(), np.nanmean(dd)

def post(dfn, st, marginal):
    p = adj[sorted(set(CORE) | set(dfn) | {'EEM'})]; r = []
    for a in t.ANCHORS:
        e, _ = t.run(p, divy, CORE, dfn, pd.Timestamp(st), END, a, marginal); r.append(m.stats(e))
    r = np.array(r); return r[:, 2].mean(), r[:, 2].min()

ok = {}
a, i = pre(A, '2008-09-01'), pre(I, '2008-09-01')
print('점검1 08판 칼마 A %.3f I %.3f 격차 %.3f' % (a[0], i[0], i[0] - a[0])); ok[1] = i[0] - a[0] >= 0.05
r2 = []
for mg in (0.264, 0.418):
    pa, pi = post(A, '2008-09-01', mg), post(I, '2008-09-01', mg)
    print('점검2 세후 %.1f%% 08판 칼마 A %.3f(최소 %.3f) I %.3f(최소 %.3f)' % (mg * 100, pa[0], pa[1], pi[0], pi[1]), flush=True)
    r2.append(pi[0] >= pa[0])
ok[2] = all(r2)
a1, i1 = pre(A, '2008-09-01', '2016-12-30'), pre(I, '2008-09-01', '2016-12-30')
a2, i2 = pre(A, '2017-01-01'), pre(I, '2017-01-01')
print('점검3 2008-09~2016 칼마 A %.3f I %.3f | 2017~ 칼마 A %.3f(최소 %.3f) I %.3f(최소 %.3f) | 2021~23 낙폭 A %.1f%% I %.1f%%' % (
    a1[0], i1[0], a2[0], a2[1], i2[0], i2[1], a2[2] * 100, i2[2] * 100))
ok[3] = (a2[0] - i2[0] <= 0.05) and (a2[1] - i2[1] <= 0.03) and (i2[2] >= a2[2] - 0.02)
wins = 0
for st in ('2009-03-01', '2010-01-01', '2011-01-01', '2013-01-01'):
    x, y = pre(A, st), pre(I, st); wins += y[0] > x[0]
    print('점검4 시작 %s 칼마 A %.3f I %.3f' % (st, x[0], y[0]))
ok[4] = wins >= 3
for st in ('2011-07-01',):
    x, y, z = pre(A, st), pre(I, st), pre(C, st)
    print('참고 STIP 시작 %s 칼마(최소) A %.3f(%.3f) I %.3f(%.3f) C %.3f(%.3f)' % (st, x[0], x[1], y[0], y[1], z[0], z[1]))
print('판정', ok, '전부 통과' if all(ok.values()) else '실패 있음 → A 유지')
