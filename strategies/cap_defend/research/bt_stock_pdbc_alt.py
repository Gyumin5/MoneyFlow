"""주식 V25 에서 PDBC 를 빼거나 다른 종목으로 바꾸면 어떻게 되나 (2026-12-04).

가설: PDBC 는 연말에 한 해 분배금을 한꺼번에 내 가격을 깎는다(2026-12-03 주당 4.4871달러, 25%).
분배금에는 15% 원천세가 붙고, 라이브는 받을 분배금을 자산에 안 넣어 드리프트가 헛발화한다.
PDBC 를 빼거나 분배가 적은 종목으로 바꿔도 성과가 크게 안 깎이면 바꿀 이유가 된다.

엔진: research/bt_stock_mom3.run_multi_3mom 과 같은 체결 규칙(3-mom 30/72/230, 스냅 69·3개,
drift 0.05 발화일 전 스냅 새로 고름, 현금버퍼 7%, 편도 0.1%). 종목 집합만 인자로 받는다.
방어 비중은 라이브 stock_strategy_v25.compute_defense 와 같게 고른 종목끼리 같은 비중(ew)이
기본이다 — 채택 BT 의 select_off 는 1/3 상한(cap)을 썼다. 둘 다 돌려 차이를 같이 낸다.
세금 판: 보유 종목이 분배락일을 맞으면 그 분배금의 15% 를 보유액에서 뺀다(원천세만, 종합과세 제외).

가격은 yfinance 에서 새로 받아 state/20261204-pdbc-alt/ 에 둔다(엔진 캐시를 안 건드린다).
"""
import os, sys, time, pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bt_stock_mom_grid import window_rank_sum_multi  # noqa: E402

OUT = '/home/gmoh/mon/251229/state/20261204-pdbc-alt'
CASH = 'Cash'
TX = 0.001
TAX = 0.15
BASE_OFF = ("SPY", "QQQ", "VEA", "EEM", "GLD", "PDBC", "VNQ")
BASE_DEF = ("IEF", "BIL", "BNDX", "GLD", "PDBC")
CANDS = ("SLV", "COMT", "BCI", "CMDY", "TIP", "TLT", "DBMF", "DJP", "GUNR", "XLE")
ALL = sorted(set(BASE_OFF + BASE_DEF + CANDS))


def load():
    f = os.path.join(OUT, 'prices.pkl')
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    import yfinance as yf
    adj, div, close = {}, {}, {}
    for t in ALL:
        df = yf.Ticker(t).history(start='2005-01-01', auto_adjust=False, actions=True)
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        adj[t] = df['Adj Close']; close[t] = df['Close']; div[t] = df['Dividends']
    d = {'adj': pd.DataFrame(adj), 'close': pd.DataFrame(close), 'div': pd.DataFrame(div).fillna(0)}
    pickle.dump(d, open(f, 'wb'))
    return d


def precompute(p, off):
    po = p[list(off)]
    mom = {n: po / po.shift(n) - 1 for n in (30, 72, 230)}
    m63, m126, m252 = (po / po.shift(n) - 1 for n in (63, 126, 252))
    wmom = 0.5 * m63 + 0.3 * m126 + 0.2 * m252
    rets = po.pct_change()
    sh = rets.rolling(126).mean() / rets.rolling(126).std() * np.sqrt(252)
    z = lambda x: x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, np.nan), axis=0)
    zz = (z(wmom) + z(sh)).fillna(-1e9)
    ranked = zz.apply(lambda r: r.sort_values(ascending=False).index.tolist(), axis=1)
    eem = p['EEM']; dist = eem / eem.rolling(200).mean() - 1
    can, prev = [], False
    for v in dist.values:
        if pd.notna(v) and v > 0.005: prev = True
        elif pd.notna(v) and v < -0.005: prev = False
        can.append(prev)
    return ranked, mom, pd.Series(can, index=p.index)


def run(p, divy, off, dfn, start, end, anchor, def_mode='ew', tax=False,
        drift=0.05, buf=0.07, snap_int=69, n_snaps=3):
    ranked, mom, canary = precompute(p, off)
    m126d = p[list(dfn)] / p[list(dfn)].shift(126) - 1
    dates = p.index[(p.index >= start) & (p.index <= end)]
    stag = snap_int // n_snaps
    snaps = [{'phase': (anchor + k * stag) % snap_int, 't': {CASH: 1.0}} for k in range(n_snaps)]
    hold = {CASH: 1.0}; prev_can = bool(canary.loc[dates[0]])
    held_days = {}
    dist = {}  # 연도별 받은 분배금 / 그날 평가액 합 (세전)

    def on_pick(d):
        picks = []
        for t in ranked.at[d]:
            if all(pd.notna(mom[n].at[d, t]) and mom[n].at[d, t] > 0 for n in (30, 72, 230)):
                picks.append(t)
            if len(picks) >= 3: break
        if not picks: return {CASH: 1.0}
        per = (1 - buf) / 3
        tg = {t: per for t in picks}; tg[CASH] = 1 - per * len(picks)
        return tg

    def off_pick(d):
        r = m126d.loc[d].dropna().sort_values(ascending=False)
        picks = [t for t in r.index[:3] if r[t] > 0]
        if not picks: return {CASH: 1.0}
        per = (1 - buf) / (len(picks) if def_mode == 'ew' else 3)
        tg = {t: per for t in picks}; tg[CASH] = 1 - per * len(picks)
        return tg

    def refresh(d, can):
        for s in snaps: s['t'] = on_pick(d) if can else off_pick(d)

    def merged():
        a = {}
        for s in snaps:
            for k, v in s['t'].items(): a[k] = a.get(k, 0) + v / n_snaps
        return a

    eq = []
    for i, d in enumerate(dates):
        if i > 0:
            pd_ = dates[i - 1]
            for k in list(hold):
                if k == CASH: continue
                a, b = p.at[pd_, k], p.at[d, k]
                if pd.notna(a) and pd.notna(b) and a > 0: hold[k] *= b / a
                if divy.at[d, k] > 0:
                    dist[d.year] = dist.get(d.year, 0) + hold[k] * divy.at[d, k] / sum(hold.values())
                if tax and divy.at[d, k] > 0: hold[k] *= 1 - TAX * divy.at[d, k]
                held_days[k] = held_days.get(k, 0) + 1
        can = bool(canary.at[d])
        for s in snaps:
            if i - s['phase'] >= 0 and (i - s['phase']) % snap_int == 0:
                s['t'] = on_pick(d) if can else off_pick(d)
        if can != prev_can:
            refresh(d, can); prev_can = can
        tg = merged(); tot = sum(hold.values())
        cur = {k: v / tot for k, v in hold.items()}
        ht = sum(abs(tg.get(k, 0) - cur.get(k, 0)) for k in set(tg) | set(cur)) / 2
        if ht >= drift:
            refresh(d, can); tg = merged()
            ht = sum(abs(tg.get(k, 0) - cur.get(k, 0)) for k in set(tg) | set(cur)) / 2
            pv = tot * (1 - TX * ht)
            hold = {k: pv * w for k, w in tg.items() if w > 0}
        eq.append(sum(hold.values()))
    return pd.Series(eq, index=dates), held_days, dist


def stats(e):
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1
    mdd = float((e / e.cummax() - 1).min())
    r = e.pct_change().dropna()
    return cagr, mdd, cagr / abs(mdd), r.mean() / r.std() * np.sqrt(252)


def variants():
    v = {'현행': (BASE_OFF, BASE_DEF),
         '가_방어만제외': (BASE_OFF, tuple(t for t in BASE_DEF if t != 'PDBC')),
         '가_둘다제외': (tuple(t for t in BASE_OFF if t != 'PDBC'), tuple(t for t in BASE_DEF if t != 'PDBC'))}
    for c in CANDS:
        v['대체_' + c] = (tuple(c if t == 'PDBC' else t for t in BASE_OFF),
                          tuple(c if t == 'PDBC' else t for t in BASE_DEF))
    return v


def main():
    t0 = time.time()
    d = load()
    adj = d['adj']; adj = adj[adj.index.dayofweek < 5]
    # yfinance 가 2026-12-03 PDBC 분배(주당 4.4871)를 아직 반영 안 해 그날 -25% 가 폭락으로 찍힌다 — 12-02 에서 자른다
    adj = adj[adj.index <= '2026-12-02']
    divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
    print('마지막 가격일', adj.index.max().date())
    print('\n연도별 분배수익률(분배금/전일 종가 합, %)')
    yr = divy[list(ALL)].groupby(divy.index.year).sum() * 100
    print(yr.loc[2017:].round(2).to_string())
    print('\n한 번 분배의 최대 크기(분배금/전일 종가, %%, 2017~)')
    print((divy.loc['2017':][list(ALL)].max() * 100).round(2).sort_values(ascending=False).to_string())
    first = adj.apply(lambda s: s.first_valid_index())
    print('\n가격 시작일'); print(first.dt.date.to_string())

    windows = {'긴판 2017-01~': '2017-01-01', '짧은판 2020-07~': '2020-07-01'}
    anchors = list(range(0, 69, 7))
    end = adj.index.max()
    for wname, st in windows.items():
        start = pd.Timestamp(st)
        for tax in (False, True):
            for dm in (('ew', 'cap') if not tax else ('ew',)):
                print('\n==', wname, '세금' if tax else '세전', '방어비중', dm)
                eqs_by_anchor = {a: {} for a in anchors}
                rows = []
                for name, (off, dfn) in variants().items():
                    need = set(off) | set(dfn) | {'EEM'}
                    if any(first[t] > start - pd.Timedelta(days=380) for t in need):
                        continue
                    if name != '현행' and dm == 'cap':
                        continue
                    p = adj[sorted(need)]
                    res, held = [], {}
                    for a in anchors:
                        e, h, _ = run(p, divy, off, dfn, start, end, a, def_mode=dm, tax=tax)
                        eqs_by_anchor[a][name] = e
                        res.append(stats(e))
                        for k, n in h.items(): held[k] = held.get(k, 0) + n
                    r = np.array(res)
                    tot = sum(held.values())
                    sub = [t for t in ('PDBC',) + CANDS if t in held]
                    rows.append((name, r[:, 2].mean(), r[:, 2].min(), r[:, 2].max(), r[:, 0].mean(),
                                 r[:, 1].mean(), r[:, 3].mean(),
                                 ' '.join('%s %.0f%%' % (t, held[t] / tot * 100) for t in sub)))
                if dm == 'cap':
                    for row in rows: print('  %-14s 칼마 %.2f (%.2f~%.2f) 연복리 %.1f%% 낙폭 %.1f%% 샤프 %.2f' % (
                        row[0], row[1], row[2], row[3], row[4] * 100, row[5] * 100, row[6]))
                    continue
                sums = {}; n_all = 0
                for a in anchors:
                    rs = window_rank_sum_multi(eqs_by_anchor[a])
                    if rs is None: continue
                    s, _, n = rs
                    for k, v in s.items(): sums[k] = sums.get(k, 0) + v
                    n_all += n
                for row in sorted(rows, key=lambda x: sums.get(x[0], 0)):
                    print('  %-14s 순위평균 %.2f 칼마 %.2f (%.2f~%.2f) 연복리 %.1f%% 낙폭 %.1f%% 샤프 %.2f | 보유비중 %s' % (
                        row[0], sums.get(row[0], 0) / max(n_all, 1), row[1], row[2], row[3],
                        row[4] * 100, row[5] * 100, row[6], row[7]))
    print('\n소요 %.0f초' % (time.time() - t0))


if __name__ == '__main__':
    main()
