"""주식 V25 방어 자산 조합과 공격 원자재 자리를 전수로 바꿔 본다 (2026-12-04).

운영자 10429·10430: 분배가 적은 방어(BOXX·GLD)가 장기 칼마 0.85 로 현행 0.74 보다 높았다 —
장기 수치가 더 좋으면 고른다, 그걸 출발점으로 조합을 넓혀 더 좋은 것을 찾아라.

축:
- 방어: 현금성 하나(BIL — BOXX 는 가격 수익이 같아 세전 성과가 같다)를 늘 넣고,
  나머지 IEF TLT TIP BNDX GLD SLV DJP PDBC 에서 1~4개(DJP·PDBC 동시는 뺀다).
- 공격 R7 의 원자재 자리: PDBC / DJP / 없음.
엔진·규칙은 bt_stock_pdbc_alt.run 그대로(라이브 방어 같은 비중, 자료 12-02 까지).
순위는 bt_stock_mom_grid.window_rank_sum_multi 와 같은 정의(창 504·756·1008, 보폭 63·126·252,
창 칼마 순위 합)를 행렬로 계산한다 — 열이 수백 개라 원래 함수는 느리다.
결과 표: state/20261204-def-combo/combo.csv, 로그 combo.log.
"""
import os, sys, time, itertools, functools
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_stock_pdbc_alt as m  # noqa: E402

OUT = '/home/gmoh/mon/251229/state/20261204-def-combo'
POOL = ('IEF', 'TLT', 'TIP', 'BNDX', 'GLD', 'SLV', 'DJP', 'PDBC')
CASHLIKE = 'BIL'
OFF_SLOT = {'PDBC': 'PDBC', 'DJP': 'DJP', '없음': None}
WIN_SIZES = (504, 756, 1008)
STRIDES = (63, 126, 252)
ANCHORS = list(range(0, 69, 7))
# nolump 판(운영자 10440): PDBC·DJP 를 빼고, 몰아주기 분배·발행사 위험 없는 원자재 대체만 본다.
if len(sys.argv) > 1 and sys.argv[1] == 'nolump':
    OUT = '/home/gmoh/mon/251229/state/20261204-def-combo-nolump'
    POOL = ('IEF', 'TLT', 'TIP', 'BNDX', 'GLD', 'SLV')
    OFF_SLOT = {'없음': None, 'SLV': 'SLV', 'XLE': 'XLE', 'GUNR': 'GUNR'}

_orig_pre = m.precompute


@functools.lru_cache(maxsize=None)
def _pre_cached(off):
    return _orig_pre(_P, off)


def _pre(p, off):
    return _pre_cached(tuple(off))


def variants():
    v = {}
    for k in range(1, 5):
        for c in itertools.combinations(POOL, k):
            if 'DJP' in c and 'PDBC' in c:
                continue
            dfn = (CASHLIKE,) + c
            for oname, slot in OFF_SLOT.items():
                off = tuple(t for t in m.BASE_OFF if t != 'PDBC') + ((slot,) if slot else ())
                v['공격 %s | 방어 %s' % (oname, '·'.join(dfn))] = (off, dfn)
    return v


def rank_sums(eq):
    """eq: DataFrame(날짜 × 변형). 창마다 칼마 순위(1=최고)를 더한다."""
    a = eq.values; n = len(a)
    sums = np.zeros(a.shape[1]); total = 0
    for size in WIN_SIZES:
        for stride in STRIDES:
            for s in range(0, n - size, stride):
                seg = a[s:s + size]
                yrs = (eq.index[s + size - 1] - eq.index[s]).days / 365.25
                cagr = (seg[-1] / seg[0]) ** (1 / yrs) - 1
                mdd = (seg / np.maximum.accumulate(seg, axis=0) - 1).min(axis=0)
                cal = np.where(mdd < 0, cagr / np.abs(np.where(mdd < 0, mdd, 1)), 0)
                order = np.argsort(-cal, kind='stable')
                r = np.empty_like(order); r[order] = np.arange(1, len(order) + 1)
                sums += r; total += 1
    return sums / max(total, 1)


def main():
    global _P
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    d = m.load()
    adj = d['adj']; adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
    divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
    _P = adj
    m.precompute = _pre
    V = variants()
    print('변형 수', len(V), flush=True)
    rows = []
    for wname, st in (('긴판', '2017-01-01'), ('짧은판', '2020-07-01')):
        start = pd.Timestamp(st); end = adj.index.max()
        eqs = {a: {} for a in ANCHORS}
        stats = {}
        for i, (name, (off, dfn)) in enumerate(V.items()):
            res, yearly = [], []
            for a in ANCHORS:
                e, _, _ = m.run(adj, divy, off, dfn, start, end, a)
                eqs[a][name] = e; res.append(m.stats(e))
                ye = pd.concat([e.iloc[:1], e.resample('A').last()])
                yearly.append(ye.pct_change().iloc[1:])
            r = np.array(res); y = pd.concat(yearly, axis=1).mean(axis=1)
            stats[name] = dict(cal=r[:, 2].mean(), cal_min=r[:, 2].min(), cal_max=r[:, 2].max(),
                               cagr=r[:, 0].mean(), mdd=r[:, 1].mean(), sharpe=r[:, 3].mean(),
                               y2022=float(y[y.index.year == 2022].iloc[0]) if (y.index.year == 2022).any() else np.nan,
                               worst_year=float(y.min()))
            if i % 50 == 0:
                print(wname, i, '%.0f초' % (time.time() - t0), flush=True)
        rk = np.zeros(len(V)); names = list(V)
        for a in ANCHORS:
            rk += rank_sums(pd.DataFrame({k: eqs[a][k] for k in names}))
        rk /= len(ANCHORS)
        for k, nm in enumerate(names):
            rows.append(dict(window=wname, name=nm, rank=rk[k], **stats[nm]))
        print(wname, '끝 %.0f초' % (time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'combo.csv'), index=False)
    for w in ('긴판', '짧은판'):
        s = df[df.window == w].sort_values('rank')
        print('\n==', w, '순위 상위 25')
        print(s.head(25).to_string(index=False, float_format=lambda x: '%.3f' % x))
    print('\n소요 %.0f초' % (time.time() - t0))


if __name__ == '__main__':
    main()
