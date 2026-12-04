"""운영자 10458 「VNQ 는 가지고 갈 만한가? 부동산 다른 ETF 없어?」 (2026-12-04).
공격 부동산 칸을 {없음, VNQ, IYR, RWR, USRT, SCHH, XLRE, REET, RWX, VNQI} 로 바꿔 같은 창 순위합으로 본다.
방어는 새 후보 BIL·IEF·GLD 와 BIL·GLD 둘. 공격 나머지 5종(SPY QQQ VEA EEM GLD)은 고정.
판: 2006(VEA←EFA, BIL←SHY 이어붙임)·2008-09·2011-07·2017. 상장이 늦은 종목은 들어갈 수 있는 판에만 넣는다.
분배 감사: 2017 이후 한 번 분배 최대(가격 대비)."""
import os, sys, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_stock_pdbc_alt as m
import bt_stock_universe as u
import bt_stock_rate_regime as rr
OUT = '/home/gmoh/mon/251229/state/20261204-risk'
REITS = ('VNQ', 'IYR', 'RWR', 'USRT', 'SCHH', 'XLRE', 'REET', 'RWX', 'VNQI')
BASE5 = ('SPY', 'QQQ', 'VEA', 'EEM', 'GLD')


def main():
    f = os.path.join(OUT, 'prices_reit.pkl')
    if os.path.exists(f):
        d2 = pickle.load(open(f, 'rb'))
    else:
        import yfinance as yf
        a, c, dv = {}, {}, {}
        for k in REITS:
            df = yf.Ticker(k).history(start='2002-01-01', auto_adjust=False, actions=True)
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            a[k] = df['Adj Close']; c[k] = df['Close']; dv[k] = df['Dividends']
        d2 = {'adj': pd.DataFrame(a), 'close': pd.DataFrame(c), 'div': pd.DataFrame(dv).fillna(0)}
        pickle.dump(d2, open(f, 'wb'))
    print('== 상장(첫 자료)·2017 이후 한 번 분배 최대')
    for k in REITS:
        dy = (d2['div'][k] / d2['close'][k].shift(1)).loc['2017':]
        print('  %-5s %s  최대 %.2f%%' % (k, d2['adj'][k].first_valid_index().date(), dy.max() * 100))
    d = rr.load_ext()
    adj = d['adj'].drop(columns=['VNQ']).join(d2['adj'], how='left')
    close = d['close'].drop(columns=['VNQ']).join(d2['close'], how='left')
    div = d['div'].drop(columns=['VNQ']).join(d2['div'], how='left').fillna(0)
    adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
    divy = (div / close.shift(1)).reindex(adj.index).fillna(0)
    adj = adj.drop(columns='^TNX'); divy = divy.drop(columns='^TNX')
    rr.splice(adj, divy, 'VEA', 'EFA'); rr.splice(adj, divy, 'BIL', 'SHY')
    u._P = adj; m.precompute = u._pre
    for wname, st in (('06판', '2006-01-02'), ('08판', '2008-09-01'), ('11판', '2011-07-01'), ('17판', '2017-01-03')):
        lim = pd.Timestamp(st) - pd.Timedelta(days=400)   # 지표 230~252일 + 여유
        ok = [None] + [k for k in REITS if adj[k].first_valid_index() <= lim]
        V = {}
        for r_ in ok:
            off = BASE5 + ((r_,) if r_ else ())
            for dfn in (('BIL', 'IEF', 'GLD'), ('BIL', 'GLD')):
                V['부동산 %s | 방어 %s' % (r_ or '없음', '·'.join(dfn))] = (off, dfn)
        names = list(V); eqmap = {a: {} for a in u.ANCHORS}; cal = {}
        for n in names:
            off, dfn = V[n]; res = []
            for a in u.ANCHORS:
                e, _, _ = m.run(adj, divy, off, dfn, pd.Timestamp(st), adj.index.max(), a)
                eqmap[a][n] = e; res.append(m.stats(e))
            r = np.array(res); cal[n] = (r[:, 2].mean(), r[:, 2].min(), r[:, 0].mean(), r[:, 1].mean())
        rk = sum(u.rank_sums(pd.DataFrame({k: eqmap[a][k] for k in names})) for a in u.ANCHORS) / len(u.ANCHORS)
        print('\n== %s 시작 %s (판 %d개 중 평균 순위, 작을수록 좋음)' % (wname, st, len(names)), flush=True)
        for n, q in sorted(zip(names, rk), key=lambda z: z[1]):
            print('  %-32s %.2f  칼마 %.3f(최소 %.3f) 연복리 %.1f%% 낙폭 %.1f%%' % (
                n, q, cal[n][0], cal[n][1], cal[n][2] * 100, cal[n][3] * 100))


if __name__ == '__main__':
    main()
