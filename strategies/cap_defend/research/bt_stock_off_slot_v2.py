"""운영자 10462·10465(같은 계열 다른 범위) 「공격 쪽에 채권이나 다른 자산 넣을 건 없고?」 (2026-12-04).
공격 핵심 6(SPY QQQ VEA EEM GLD VNQ) + 7번째 칸 {없음 IEF TLT TIP SLV XLE IWM IWD USMV} 을 같은 창 순위합으로 본다.
방어는 새 후보 BIL·IEF·GLD 고정. 판 2006(VEA←EFA, BIL←SHY)·2008-09·2017. 상장이 늦은 종목은 들어갈 수 있는 판에만."""
import os, sys, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_stock_pdbc_alt as m
import bt_stock_universe as u
import bt_stock_rate_regime as rr
OUT = '/home/gmoh/mon/251229/state/20261204-risk'
import sys as _s
GROUP = _s.argv[1] if len(_s.argv) > 1 else 'basic'
EXTRA = ('IWM', 'IWD', 'USMV') if GROUP == 'basic' else ('MDY', 'IWM', 'VGK', 'EWJ', 'SCZ', 'VWO', 'EWY', 'EWT', 'FXI', 'INDA', 'EWZ')
SLOT = (None, 'IEF', 'TLT', 'TIP', 'SLV', 'XLE', 'IWM', 'IWD', 'USMV') if GROUP == 'basic' else (None,) + EXTRA
DEF = ('BIL', 'IEF', 'GLD')


def main():
    f = os.path.join(OUT, 'prices_offx_%s.pkl' % GROUP)
    if os.path.exists(f):
        d2 = pickle.load(open(f, 'rb'))
    else:
        import yfinance as yf
        a, c, dv = {}, {}, {}
        for k in EXTRA:
            df = yf.Ticker(k).history(start='2002-01-01', auto_adjust=False, actions=True)
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            a[k] = df['Adj Close']; c[k] = df['Close']; dv[k] = df['Dividends']
        d2 = {'adj': pd.DataFrame(a), 'close': pd.DataFrame(c), 'div': pd.DataFrame(dv).fillna(0)}
        pickle.dump(d2, open(f, 'wb'))
    for k in EXTRA:
        dy = (d2['div'][k] / d2['close'][k].shift(1)).loc['2017':]
        print('  %-5s 상장 %s  2017 이후 한 번 분배 최대 %.2f%%' % (k, d2['adj'][k].first_valid_index().date(), dy.max() * 100))
    d = rr.load_ext()
    keep = [c for c in d['adj'].columns if c not in d2['adj'].columns]
    adj = d['adj'][keep].join(d2['adj'], how='left'); close = d['close'][keep].join(d2['close'], how='left')
    div = d['div'][keep].join(d2['div'], how='left').fillna(0)
    adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
    divy = (div / close.shift(1)).reindex(adj.index).fillna(0)
    adj = adj.drop(columns='^TNX'); divy = divy.drop(columns='^TNX')
    rr.splice(adj, divy, 'VEA', 'EFA'); rr.splice(adj, divy, 'BIL', 'SHY')
    u._P = adj; m.precompute = u._pre
    for wname, st in (('06판', '2006-01-02'), ('08판', '2008-09-01'), ('17판', '2017-01-03')):
        lim = pd.Timestamp(st) - pd.Timedelta(days=400)
        V = {}
        for s in SLOT:
            if s and adj[s].first_valid_index() > lim:
                continue
            V['7번째 %s' % (s or '없음')] = u.CORE + ((s,) if s else ())
        names = list(V); eqmap = {a: {} for a in u.ANCHORS}; cal = {}
        for n in names:
            res = []; held = []
            for a in u.ANCHORS:
                e, h, _ = m.run(adj, divy, V[n], DEF, pd.Timestamp(st), adj.index.max(), a)
                eqmap[a][n] = e; res.append(m.stats(e))
                if len(V[n]) > 6: held.append(h.get(V[n][6], 0) / max(sum(h.values()), 1))
            r = np.array(res); cal[n] = (r[:, 2].mean(), r[:, 2].min(), r[:, 0].mean(), r[:, 1].mean(), r[:, 3].mean(),
                                         np.mean(held) if held else np.nan)
        rk = sum(u.rank_sums(pd.DataFrame({k: eqmap[a][k] for k in names})) for a in u.ANCHORS) / len(u.ANCHORS)
        print('\n== %s 시작 %s (판 %d개 중 평균 순위, 작을수록 좋음, 방어 BIL·IEF·GLD)' % (wname, st, len(names)), flush=True)
        for n, q in sorted(zip(names, rk), key=lambda z: z[1]):
            c = cal[n]
            print('  %-12s %.2f  칼마 %.3f(최소 %.3f) 연복리 %.1f%% 낙폭 %.1f%% 샤프 %.2f 7번째 보유일 비중 %s' % (
                n, q, c[0], c[1], c[2] * 100, c[3] * 100, c[4], '-' if np.isnan(c[5]) else '%.0f%%' % (c[5] * 100)))


if __name__ == '__main__':
    main()
