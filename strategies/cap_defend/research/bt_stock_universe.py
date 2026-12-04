"""PDBC 없는 주식 V25 종목군 본선 격자와 관문 판정 (2026-12-04).

운영자 10440·10443·10444: PDBC·DJP 처럼 매매 구조를 망가뜨리거나 위험한 종목은 넣지 않는다.
공격·방어 모두 넓혀 확인하고 토론으로 후보를 만든다.
후보와 관문은 토론 run-20261204T014723Z 에서 사전에 정했다(이 파일은 그 등록 그대로 돈다).

적격성 감사(state/20261204-universe/audit_dist.log, 같은 날 한투 시세 조회):
  본선 종목 모두 2017 이후 한 번 분배 최대 3% 이하, 2015 이전 상장, 한투 매매 가능.
  대조군 IXC(4.74%)·EWJ(3.61%)는 분배 기준 초과라 본선 밖.

격자:
  공격 = 핵심 6(SPY QQQ VEA EEM GLD VNQ) + 7번째 자리 {없음, XLE, GUNR, SLV}
  방어 = BIL 고정 + 칸 {IEF|TLT} {TIP|STIP} {GLD} {SLV} {BNDX} {XLE|GUNR} 중 1~3칸
엔진: bt_stock_pdbc_alt.run (라이브 방어 같은 비중, 자료 12-02 까지).
순위: 창 504·756·1008 × 보폭 63·126·252, 창마다 점수 순위(동점 평균)를 앵커 10곳 평균.
  점수 = 연복리 ≥ 0 이면 칼마, 음수면 연복리 - |낙폭|(늘 양수 칼마보다 아래, 둘 다 나쁠수록 낮게).
관문(전부 통과해야 남는다, 기준선 = 공격 핵심6 + 방어 BIL·GLD):
  a 긴판·짧은판 모두 순위가 기준선보다 좋다
  b 앵커 짝 비교에서 칼마가 10곳 중 8곳 이상 좋다(두 판 각각)
  c 2022 수익의 앵커 최솟값 ≥ 0
  d 2018 4분기·2020 1분기 구간 최대낙폭(앵커 평균)이 기준선보다 3%p 넘게 나쁘지 않다
  e 한 칸만 다른 이웃 조합들의 두 판 평균 순위 중앙값이 전체 상위 25% 안
  f 세후 엔진에서도 기준선보다 칼마가 높다(통과 후보만 따로 잰다)
운영자 지시로 홀드아웃·워크포워드는 안 한다(토론 5단계는 뺐다).
"""
import os, sys, time, itertools, functools, pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_stock_pdbc_alt as m  # noqa: E402

OUT = '/home/gmoh/mon/251229/state/20261204-universe'
CORE = ('SPY', 'QQQ', 'VEA', 'EEM', 'GLD', 'VNQ')
SLOT7 = (None, 'XLE', 'GUNR', 'SLV')
DEF_SLOTS = (('IEF', 'TLT'), ('TIP', 'STIP'), ('GLD',), ('SLV',), ('BNDX',), ('XLE', 'GUNR'))
WIN_SIZES = (504, 756, 1008)
STRIDES = (63, 126, 252)
ANCHORS = list(range(0, 69, 7))
BASE = '공격 없음 | 방어 BIL·GLD'

_P = None
_orig_pre = m.precompute


@functools.lru_cache(maxsize=None)
def _pre_cached(off):
    return _orig_pre(_P, off)


def _pre(p, off):
    return _pre_cached(tuple(off))


def variants():
    v = {}
    for s7 in SLOT7:
        off = CORE + ((s7,) if s7 else ())
        for k in range(1, 4):
            for slots in itertools.combinations(DEF_SLOTS, k):
                for pick in itertools.product(*slots):
                    dfn = ('BIL',) + pick
                    v['공격 %s | 방어 %s' % (s7 or '없음', '·'.join(dfn))] = (off, dfn)
    return v


def score(cagr, mdd):
    return np.where(cagr >= 0, cagr / np.maximum(np.abs(mdd), 1e-9), cagr - np.abs(mdd))


def rank_sums(eq):
    a = eq.values; n = len(a); sums = np.zeros(a.shape[1]); total = 0
    for size in WIN_SIZES:
        for stride in STRIDES:
            for s in range(0, n - size, stride):
                seg = a[s:s + size]
                yrs = (eq.index[s + size - 1] - eq.index[s]).days / 365.25
                cagr = (seg[-1] / seg[0]) ** (1 / yrs) - 1
                mdd = (seg / np.maximum.accumulate(seg, axis=0) - 1).min(axis=0)
                sums += pd.Series(-score(cagr, mdd)).rank(method='average').values
                total += 1
    return sums / max(total, 1)


def window_mdd(e, a, b):
    x = e.loc[a:b]
    if len(x) < 2: return np.nan
    x = x / x.iloc[0]
    return float((x / x.cummax() - 1).min())


def main():
    global _P
    t0 = time.time()
    d = pickle.load(open(os.path.join(OUT, 'prices.pkl'), 'rb'))
    adj = d['adj']; adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
    divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
    _P = adj; m.precompute = _pre
    V = variants(); names = list(V)
    print('변형 수', len(V), flush=True)
    _, _, can = _orig_pre(adj, CORE)
    c22 = can[(can.index.year == 2022)]
    print('2022 카나리 꺼짐 비중 %.0f%%' % ((~c22).mean() * 100), flush=True)
    rows = {n: {} for n in names}; per_anchor = {}
    for wname, st in (('긴판', '2017-01-01'), ('짧은판', '2020-07-01')):
        start = pd.Timestamp(st); end = adj.index.max()
        eqs = {a: {} for a in ANCHORS}
        for i, name in enumerate(names):
            off, dfn = V[name]
            res, y22, dd18, dd20, held7 = [], [], [], [], []
            for a in ANCHORS:
                e, h, _ = m.run(adj, divy, off, dfn, start, end, a)
                eqs[a][name] = e; res.append(m.stats(e))
                ye = pd.concat([e.iloc[:1], e.resample('A').last()]).pct_change().iloc[1:]
                y22.append(float(ye[ye.index.year == 2022].iloc[0]))
                dd18.append(window_mdd(e, '2018-10-01', '2018-12-31'))
                dd20.append(window_mdd(e, '2020-01-01', '2020-03-31'))
                if len(off) > 6:
                    held7.append(h.get(off[6], 0) / max(sum(h.values()), 1))
            r = np.array(res)
            per_anchor[(wname, name)] = r[:, 2]
            rows[name].update({
                f'{wname}_cal': r[:, 2].mean(), f'{wname}_cal_min': r[:, 2].min(),
                f'{wname}_cagr': r[:, 0].mean(), f'{wname}_mdd': r[:, 1].mean(),
                f'{wname}_sharpe': r[:, 3].mean(),
                f'{wname}_y22': np.mean(y22), f'{wname}_y22_min': np.min(y22),
                f'{wname}_dd18q4': np.nanmean(dd18), f'{wname}_dd20q1': np.nanmean(dd20),
                f'{wname}_held7': np.mean(held7) if held7 else np.nan})
            if i % 60 == 0:
                print(wname, i, '%.0f초' % (time.time() - t0), flush=True)
        rk = np.zeros(len(names))
        for a in ANCHORS:
            rk += rank_sums(pd.DataFrame({k: eqs[a][k] for k in names}))
        rk /= len(ANCHORS)
        for k, nm in enumerate(names): rows[nm][f'{wname}_rank'] = rk[k]
    df = pd.DataFrame(rows).T
    df['both'] = (df['긴판_rank'] + df['짧은판_rank']) / 2
    # 관문
    b = df.loc[BASE]
    df['a'] = (df['긴판_rank'] < b['긴판_rank']) & (df['짧은판_rank'] < b['짧은판_rank'])
    for w in ('긴판', '짧은판'):
        df[f'b_{w}'] = [int((per_anchor[(w, n)] > per_anchor[(w, BASE)]).sum()) for n in df.index]
    df['b'] = (df['b_긴판'] >= 8) & (df['b_짧은판'] >= 8)
    df['c'] = df['긴판_y22_min'] >= 0
    df['d'] = (df['긴판_dd18q4'] >= b['긴판_dd18q4'] - 0.03) & (df['긴판_dd20q1'] >= b['긴판_dd20q1'] - 0.03)
    q25 = df['both'].quantile(0.25)

    def parts(n):
        o, dd = n.split(' | ')
        return o, set(dd.replace('방어 ', '').split('·'))
    P = {n: parts(n) for n in df.index}
    med = {}
    for n in df.index:
        o, s = P[n]
        nb = [k for k in df.index if k != n and (
            (P[k][0] == o and len(P[k][1] ^ s) in (1, 2) and abs(len(P[k][1]) - len(s)) <= 1
             and len(P[k][1] ^ s) == (1 if len(P[k][1]) != len(s) else 2))
            or (P[k][0] != o and P[k][1] == s))]
        med[n] = df.loc[nb, 'both'].median() if nb else np.nan
    df['e_nb_median'] = pd.Series(med)
    df['e'] = df['e_nb_median'] <= q25
    df['통과'] = df[['a', 'b', 'c', 'd', 'e']].all(axis=1)
    df.to_csv(os.path.join(OUT, 'universe.csv'))
    pickle.dump(per_anchor, open(os.path.join(OUT, 'per_anchor.pkl'), 'wb'))
    cols = ['both', '긴판_rank', '짧은판_rank', '긴판_cal', '긴판_cal_min', '짧은판_cal', '짧은판_cal_min',
            '긴판_cagr', '긴판_mdd', '긴판_y22', '긴판_y22_min', '긴판_dd18q4', '긴판_dd20q1',
            'b_긴판', 'b_짧은판', 'a', 'b', 'c', 'd', 'e', '통과']
    pd.set_option('display.width', 400)
    print('\n기준선'); print(df.loc[[BASE], cols].to_string(float_format=lambda x: '%.3f' % x))
    cur = '공격 없음 | 방어 BIL·IEF·GLD·BNDX'
    if cur in df.index:
        print('\n현행에서 PDBC 만 뺀 것'); print(df.loc[[cur], cols].to_string(float_format=lambda x: '%.3f' % x))
    print('\n관문 통과', int(df['통과'].sum()), '개')
    print(df[df['통과']].sort_values('both')[cols].head(30).to_string(float_format=lambda x: '%.3f' % x))
    print('\n두 판 평균 순위 상위 25 (관문 무관)')
    print(df.sort_values('both')[cols].head(25).to_string(float_format=lambda x: '%.3f' % x))
    print('\n관문별 통과 수', {g: int(df[g].sum()) for g in 'abcde'})
    print('\n소요 %.0f초' % (time.time() - t0))


if __name__ == '__main__':
    main()
