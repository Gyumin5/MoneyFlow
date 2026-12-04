"""주식 V25 를 분배금이 적은 종목으로 꾸리면 성과와 해마다 받는 분배금이 어떻게 되나 (2026-12-04).

운영자 10420: 근로소득이 있어 금융소득(분배금)이 해마다 2천만원을 넘으면 그 초과분이
근로소득 위에 얹혀 높은 세율로 과세된다 — 분배가 나오는 자산은 아예 안 드는 편이 안전할 수 있다.

방어 쪽이 분배가 가장 크다(BIL·IEF·BNDX 수익이 거의 전부 분배, PDBC 는 몰아서). 단기국채
수익을 분배 없이 가격으로 쌓는 BOXX(옵션 박스, 2022-12 상장)는 기록이 짧아 BIL 총수익을
분배 0 인 대리 종목으로 쓴다. 상장 뒤 실제 BOXX 와 대리 종목을 같이 찍어 맞는지 본다.

엔진·지표는 bt_stock_pdbc_alt.run 그대로(분배락일 데이터는 12-02 에서 자른다).
분배금 = 보유 종목이 분배락일에 받은 금액 / 그날 평가액, 연도별 합. 원화는 주식 계좌
4억원 가정으로 환산한다(2026-12 계좌 규모 근처).
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_stock_pdbc_alt as m  # noqa: E402
from bt_stock_mom_grid import window_rank_sum_multi  # noqa: E402

ACCOUNT_KRW = 4.0e8
R7 = m.BASE_OFF
NO_PDBC = tuple(t for t in R7 if t != 'PDBC')
NO_PDBC_VNQ = tuple(t for t in NO_PDBC if t != 'VNQ')
VARIANTS = {
    '현행': (R7, m.BASE_DEF),
    '방어 BIL→BOXX, PDBC 뺌': (R7, ('IEF', 'BOXX', 'BNDX', 'GLD')),
    '방어 BOXX·GLD': (R7, ('BOXX', 'GLD')),
    '방어 BOXX·GLD + 공격 PDBC 뺌': (NO_PDBC, ('BOXX', 'GLD')),
    '방어 BOXX·GLD + 공격 PDBC·VNQ 뺌': (NO_PDBC_VNQ, ('BOXX', 'GLD')),
    '방어 GLD 만 + 공격 PDBC·VNQ 뺌': (NO_PDBC_VNQ, ('GLD',)),
}


def main():
    d = m.load()
    adj = d['adj']; adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
    divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
    adj = adj.copy(); adj['BOXX'] = adj['BIL']; divy['BOXX'] = 0.0
    try:
        import yfinance as yf
        bx = yf.Ticker('BOXX').history(start='2023-01-01', auto_adjust=True)['Close']
        bx.index = bx.index.tz_localize(None).normalize()
        j = pd.concat([bx, adj['BIL']], axis=1, join='inner').dropna()
        yrs = (j.index[-1] - j.index[0]).days / 365.25
        cg = (j.iloc[-1] / j.iloc[0]) ** (1 / yrs) - 1
        print('실제 BOXX 대 대리(BIL 총수익) %s~%s 연복리 %.2f%% 대 %.2f%%' % (
            j.index[0].date(), j.index[-1].date(), cg.iloc[0] * 100, cg.iloc[1] * 100))
        bxd = yf.Ticker('BOXX').dividends
        print('실제 BOXX 분배 기록 %d건 합 %.4f' % (len(bxd), float(bxd.sum())))
    except Exception as e:
        print('BOXX 대조 실패', e)

    anchors = list(range(0, 69, 7))
    end = adj.index.max()
    for wname, st in (('긴판 2017-01~', '2017-01-01'),):
        start = pd.Timestamp(st)
        for tax in (False, True):
            print('\n==', wname, '원천세 15% 뺌' if tax else '세전')
            eqs = {a: {} for a in anchors}; rows = []
            for name, (off, dfn) in VARIANTS.items():
                p = adj[sorted(set(off) | set(dfn) | {'EEM'})]
                res, dists = [], []
                for a in anchors:
                    e, _, dist = m.run(p, divy, off, dfn, start, end, a, tax=tax)
                    eqs[a][name] = e; res.append(m.stats(e)); dists.append(pd.Series(dist))
                r = np.array(res)
                dy = pd.concat(dists, axis=1).mean(axis=1)
                rows.append((name, r, dy))
            sums, n_all = {}, 0
            for a in anchors:
                rs = window_rank_sum_multi(eqs[a])
                if rs is None: continue
                for k, v in rs[0].items(): sums[k] = sums.get(k, 0) + v
                n_all += rs[2]
            for name, r, dy in sorted(rows, key=lambda x: sums.get(x[0], 0)):
                print('  %-26s 순위 %.2f 칼마 %.2f (%.2f~%.2f) 연복리 %.1f%% 낙폭 %.1f%% 샤프 %.2f | 연 분배 평균 %.2f%% 최대 %.2f%%(%d) = 4억 기준 평균 %.0f만 최대 %.0f만원' % (
                    name, sums.get(name, 0) / max(n_all, 1), r[:, 2].mean(), r[:, 2].min(), r[:, 2].max(),
                    r[:, 0].mean() * 100, r[:, 1].mean() * 100, r[:, 3].mean(),
                    dy.loc[2017:2025].mean() * 100, dy.loc[2017:2025].max() * 100, dy.loc[2017:2025].idxmax(),
                    dy.loc[2017:2025].mean() * ACCOUNT_KRW / 1e4, dy.loc[2017:2025].max() * ACCOUNT_KRW / 1e4))
            if not tax:
                print('  연도별 분배(%):')
                print(pd.DataFrame({n: dy for n, _, dy in rows}).loc[2017:].mul(100).round(2).T.to_string())


if __name__ == '__main__':
    main()
