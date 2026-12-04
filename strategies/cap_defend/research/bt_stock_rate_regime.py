"""운영자 10454 「남는 위험들 다 해결해」: 방어 BIL·IEF·GLD 우위가 금리 하락기 덕인지 가른다 (2026-12-04).
1) 기간 연장: VEA 상장 전은 EFA, BIL 상장 전은 SHY 수익률로 이어 붙여 2006-01 부터 108판 격자를 돈다(2004~2006 금리 인상기 포함).
2) 금리 국면 분리: 순위합 창마다 10년물(^TNX) 변화로 오름·내림을 가르고, 각 묶음 안에서만 창 순위 평균을 낸다.
3) 세후 순위합: 2008-09 시작 판을 세후 엔진으로 같은 창 순위합.
출력 state/20261204-risk/."""
import os, sys, pickle, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_stock_pdbc_alt as m
import bt_stock_aftertax as t
import bt_stock_universe as u
OUT = '/home/gmoh/mon/251229/state/20261204-risk'
SRC = '/home/gmoh/mon/251229/state/20261204-universe/prices.pkl'
TICK = ('SPY', 'QQQ', 'VEA', 'EEM', 'GLD', 'VNQ', 'BIL', 'IEF', 'TLT', 'TIP', 'XLE', 'SLV', 'EFA', 'SHY', '^TNX')


def load_ext():
    f = os.path.join(OUT, 'prices_ext.pkl')
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    import yfinance as yf
    adj, close, div = {}, {}, {}
    for k in TICK:
        df = yf.Ticker(k).history(start='2002-01-01', auto_adjust=False, actions=True)
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        adj[k] = df['Adj Close']; close[k] = df['Close']
        div[k] = df['Dividends'] if 'Dividends' in df else 0.0
    d = {'adj': pd.DataFrame(adj), 'close': pd.DataFrame(close), 'div': pd.DataFrame(div).fillna(0)}
    pickle.dump(d, open(f, 'wb'))
    return d


def splice(adj, divy, tgt, proxy):
    """tgt 상장 전 구간을 proxy 수익률로 거꾸로 이어 붙인다(분배율도 proxy 것을 쓴다)."""
    first = adj[tgt].first_valid_index()
    r = adj[proxy].pct_change()
    s = adj[tgt].copy()
    pre = adj.index[adj.index < first]
    lvl = s.loc[first]
    for dte in reversed(pre):
        nxt = adj.index[adj.index.get_loc(dte) + 1]
        lvl = lvl / (1 + r.loc[nxt]) if pd.notna(r.loc[nxt]) else np.nan
        s.loc[dte] = lvl
    adj[tgt] = s
    divy.loc[pre, tgt] = divy.loc[pre, proxy]


def windows(idx):
    for size in u.WIN_SIZES:
        for stride in u.STRIDES:
            for s in range(0, len(idx) - size, stride):
                yield s, size


def regime_ranks(eqmap, names, tnx):
    """앵커마다 창을 금리 오름/내림으로 나눠 각 묶음 평균 순위. 반환 {묶음: 순위 배열}, 창 수."""
    out = {'오름': np.zeros(len(names)), '내림': np.zeros(len(names)), '전체': np.zeros(len(names))}
    cnt = {k: 0 for k in out}
    for a, eqs in eqmap.items():
        eq = pd.DataFrame({k: eqs[k] for k in names})
        a_ = eq.values; idx = eq.index
        tn = tnx.reindex(idx).ffill().values
        for s, size in windows(idx):
            seg = a_[s:s + size]
            yrs = (idx[s + size - 1] - idx[s]).days / 365.25
            cagr = (seg[-1] / seg[0]) ** (1 / yrs) - 1
            mdd = (seg / np.maximum.accumulate(seg, axis=0) - 1).min(axis=0)
            rk = pd.Series(-u.score(cagr, mdd)).rank(method='average').values
            g = '오름' if tn[s + size - 1] - tn[s] > 0 else '내림'
            out[g] += rk; out['전체'] += rk; cnt[g] += 1; cnt['전체'] += 1
    return {k: out[k] / max(cnt[k], 1) for k in out}, cnt


def variants():
    SLOTS = (('IEF', 'TLT'), ('TIP',), ('GLD',), ('SLV',), ('XLE',))
    V = {}
    for s7 in (None, 'XLE', 'SLV'):
        off = u.CORE + ((s7,) if s7 else ())
        for k in range(1, 4):
            for sl in itertools.combinations(SLOTS, k):
                for pick in itertools.product(*sl):
                    V['공격 %s | 방어 %s' % (s7 or '없음', '·'.join(('BIL',) + pick))] = (off, ('BIL',) + pick)
    return V


FOCUS = ['공격 없음 | 방어 BIL·IEF·GLD', '공격 없음 | 방어 BIL·GLD', '공격 없음 | 방어 BIL·TLT·GLD',
         '공격 없음 | 방어 BIL·GLD·XLE']


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load_ext()
    adj = d['adj'].copy(); adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
    divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
    tnx = adj.pop('^TNX'); divy = divy.drop(columns='^TNX')
    old = pickle.load(open(SRC, 'rb'))['adj']
    common = [c for c in old.columns if c in adj.columns]
    tail = adj.loc['2017-01-03':'2026-12-02', common].pct_change().sub(
        old.loc['2017-01-03':'2026-12-02', common].pct_change()).abs().max()
    print('본선 가격과 새로 받은 가격 일간수익률 최대 차(2017~):', tail.round(6).to_dict(), flush=True)
    splice(adj, divy, 'VEA', 'EFA'); splice(adj, divy, 'BIL', 'SHY')
    V = variants(); names = list(V)
    # 원래 엔진 캐시 패턴
    u._P = adj; m.precompute = u._pre
    res = {}
    for wname, st in (('06판', '2006-01-02'), ('08판', '2008-09-01'), ('17판', '2017-01-03')):
        eqmap = {a: {} for a in u.ANCHORS}; cal = {}
        for n in names:
            off, dfn = V[n]; r = []
            for a in u.ANCHORS:
                e, _, _ = m.run(adj, divy, off, dfn, pd.Timestamp(st), adj.index.max(), a)
                eqmap[a][n] = e; r.append(m.stats(e))
            r = np.array(r); cal[n] = (r[:, 2].mean(), r[:, 2].min())
        rr, cnt = regime_ranks(eqmap, names, tnx)
        res[wname] = (rr, cal)
        print('\n== %s 시작 %s (창 수 %s, 숫자는 평균 순위, 108개 중, 작을수록 좋음)' % (wname, st, cnt), flush=True)
        for n in FOCUS:
            i = names.index(n)
            pl = {g: int((rr[g] < rr[g][i]).sum()) + 1 for g in rr}
            print('  %-26s 전체 %.1f(%d위) | 금리 오름 %.1f(%d위) | 금리 내림 %.1f(%d위) | 칼마 %.3f(최소 %.3f)' % (
                n, rr['전체'][i], pl['전체'], rr['오름'][i], pl['오름'], rr['내림'][i], pl['내림'], *cal[n]))
        best = names[int(np.argmin(rr['전체']))]
        print('  전체 1위', best, '%.1f' % rr['전체'].min())
    # 06·08·17 세 판 평균 순위
    tot = sum(res[w][0]['전체'] for w in res) / len(res)
    order = np.argsort(tot)
    print('\n== 세 판(06·08·17) 평균 순위 상위 10')
    for k in order[:10]:
        print('  %-30s %.1f' % (names[k], tot[k]))
    for n in FOCUS:
        i = names.index(n); print('  자리 %-26s %d위 (%.1f)' % (n, int((tot < tot[i]).sum()) + 1, tot[i]))
    # 세후 순위합(관심 넷끼리, 2008-09 시작)
    for mg in (0.264, 0.418):
        eqmap = {a: {} for a in t.ANCHORS}; cal = {}
        for n in FOCUS:
            off, dfn = V[n]; p = adj[sorted(set(off) | set(dfn) | {'EEM'})]; r = []
            for a in t.ANCHORS:
                e, _ = t.run(p, divy, off, dfn, pd.Timestamp('2008-09-01'), adj.index.max(), a, mg)
                eqmap[a][n] = e; r.append(m.stats(e))
            r = np.array(r); cal[n] = (r[:, 2].mean(), r[:, 2].min())
        rk = sum(u.rank_sums(pd.DataFrame(eqmap[a])) for a in t.ANCHORS) / len(t.ANCHORS)
        print('\n== 세후 한계세율 %.1f%% 2008-09 시작 순위합(넷 중, 1~4)' % (mg * 100))
        for n, q in sorted(zip(FOCUS, rk), key=lambda z: z[1]):
            print('  %-26s %.2f 칼마 %.3f(최소 %.3f)' % (n, q, *cal[n]))


if __name__ == '__main__':
    main()
