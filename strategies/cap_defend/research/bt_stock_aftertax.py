"""주식 V25 후보 구성을 세후로 비교한다 (2026-12-04).

운영자 10429 「장기 수치로 더 좋으면 선택」, 토론 run-20261204T011209Z 의 세후 관문.
bt_stock_def_combo 1위(방어 BIL·GLD·PDBC)는 PDBC 몰아주기 분배가 남고, 분배 없는 판
(BOXX·GLD)은 2022 에 약했다. 세금까지 넣어도 순서가 같은지 본다.

엔진은 bt_stock_pdbc_alt.run 과 같은 체결 규칙에 세 가지를 더했다.
1) 취득가 추적: 종목별 취득가(평가액과 같은 단위)를 들고, 줄여 팔면 판 비율만큼 실현손익.
   수정종가 수익률이 분배 재투자를 담고 있으므로 분배금(원천세 뺀 몫)은 취득가에 더한다.
2) 세금(연말에 평가액에서 뺀다, 원화는 해마다 계좌 ACCOUNT_KRW 로 환산):
   - 분배금: 미국 원천 15% 는 분배락일에 뺀다(기존 tax 판과 같다).
   - 금융소득 2천만원 초과분: (한계세율 - 15%) 추가 + 건강보험 소득월액 8%.
     한계세율은 근로소득 구간을 몰라서 26.4%·41.8% 두 벌로 잰다.
   - 양도: 그해 실현손익 합(손실 통산, 이월 없음)에서 250만원 공제 뒤 22%.
   환율 손익은 안 넣는다(달러 기준 손익만).
3) 연말 회피 규칙(yearend=True): 한 번 분배가 전일가의 5% 를 넘는 날(분배락일) 전날 종가에
   그 종목 보유분을 현금성(cashlike)으로 옮기고, 분배락일 종가에 되산다. 분배락일은 발표된
   일정이라 미리 안다고 본다. 옮기는 두 번의 매매에 편도 비용을 각각 물린다.
현금성 BOXX 는 BIL 가격 수익을 쓰고 분배를 0 으로 둔다(bt_stock_lowdist 와 같다).
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_stock_pdbc_alt as m  # noqa: E402
from bt_stock_def_combo import rank_sums  # noqa: E402

CASH = m.CASH; TX = m.TX
ACCOUNT_KRW = 4.0e8
FIN_LIMIT = 2.0e7
CG_DEDUCT = 2.5e6
CG_RATE = 0.22
HEALTH = 0.08
LUMP = 0.03  # 운영자 기준: 한 번 분배가 가격의 3% 를 넘으면 몰아주기
ANCHORS = list(range(0, 69, 7))


def run(p, divy, off, dfn, start, end, anchor, marginal, yearend=False, cashlike='BIL',
        drift=0.05, buf=0.07, snap_int=69, n_snaps=3):
    ranked, mom, canary = m.precompute(p, off)
    m126d = p[list(dfn)] / p[list(dfn)].shift(126) - 1
    dates = p.index[(p.index >= start) & (p.index <= end)]
    stag = snap_int // n_snaps
    snaps = [{'phase': (anchor + k * stag) % snap_int, 't': {CASH: 1.0}} for k in range(n_snaps)]
    hold = {CASH: 1.0}; basis = {}; prev_can = bool(canary.loc[dates[0]])
    lump = divy > LUMP
    parked = {}  # 회피 규칙으로 현금성에 옮겨 둔 몫: 종목 -> 옮긴 금액
    yr = {}  # 연도 -> dict(dist, gain)
    tax_paid = {}

    def book(y):
        return yr.setdefault(y, {'dist': 0.0, 'gain': 0.0})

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
        per = (1 - buf) / len(picks)
        tg = {t: per for t in picks}; tg[CASH] = 1 - per * len(picks)
        return tg

    def merged():
        a = {}
        for s in snaps:
            for k, v in s['t'].items(): a[k] = a.get(k, 0) + v / n_snaps
        return a

    def trade_to(new, d):
        """보유를 new(금액)로 바꾸며 실현손익을 적는다."""
        for k in set(hold) | set(new):
            if k == CASH: continue
            old, nw = hold.get(k, 0.0), new.get(k, 0.0)
            if nw < old - 1e-15 and old > 0:
                f = (old - nw) / old
                book(d.year)['gain'] += f * (old - basis.get(k, old))
                basis[k] = basis.get(k, old) * (1 - f)
            elif nw > old:
                basis[k] = basis.get(k, 0.0) + (nw - old)
            if nw <= 1e-15: basis.pop(k, None)
        hold.clear(); hold.update({k: v for k, v in new.items() if v > 1e-15})

    def view():
        """신호·드리프트가 보는 보유: 회피로 옮긴 몫은 원래 종목으로 본다."""
        v = dict(hold)
        for k, amt in parked.items():
            v[cashlike] = v.get(cashlike, 0) - amt; v[k] = v.get(k, 0) + amt
        return v

    eq = []
    for i, d in enumerate(dates):
        if i > 0:
            pd_ = dates[i - 1]
            tot_prev = sum(hold.values())
            for k in list(hold):
                if k == CASH: continue
                a, b = p.at[pd_, k], p.at[d, k]
                g = b / a if (pd.notna(a) and pd.notna(b) and a > 0) else 1.0
                before = hold[k]; hold[k] *= g
                if k == cashlike:
                    for pk in parked: parked[pk] *= g  # 옮겨 둔 몫은 현금성 수익을 받는다
                dv = divy.at[d, k]
                if dv > 0:
                    amt = before * dv  # 전일 종가 기준 분배금
                    book(d.year)['dist'] += amt / tot_prev  # 전일 평가액 대비
                    net = amt * (1 - m.TAX)
                    hold[k] -= amt * m.TAX
                    basis[k] = basis.get(k, 0.0) + net
            # 회피 규칙: 분배락일 종가에 되산다
            if parked:
                for k, amt in list(parked.items()):
                    if lump.at[d, k]:
                        cur = hold.get(cashlike, 0); mv = min(amt, cur)
                        new = dict(hold); new[cashlike] = cur - mv
                        new[k] = new.get(k, 0) + mv * (1 - 2 * TX)
                        trade_to(new, d); del parked[k]
        # 연말 세금(그해 마지막 거래일)
        if i + 1 == len(dates) or dates[i + 1].year != d.year:
            b = book(d.year); tot = sum(hold.values())
            dist_krw = b['dist'] * ACCOUNT_KRW
            gain_krw = b['gain'] / tot * ACCOUNT_KRW
            extra = max(0.0, dist_krw - FIN_LIMIT) * (marginal - m.TAX + HEALTH)
            cg = max(0.0, gain_krw - CG_DEDUCT) * CG_RATE
            t = (extra + cg) / ACCOUNT_KRW
            tax_paid[d.year] = (extra + cg)
            if t > 0:
                take = min(t * tot, tot)
                scale = (tot - take) / tot
                for k in hold: hold[k] *= scale
                for k in basis: basis[k] *= scale
                for k in parked: parked[k] *= scale
        can = bool(canary.at[d])
        for s in snaps:
            if i - s['phase'] >= 0 and (i - s['phase']) % snap_int == 0:
                s['t'] = on_pick(d) if can else off_pick(d)
        if can != prev_can:
            for s in snaps: s['t'] = on_pick(d) if can else off_pick(d)
            prev_can = can
        tg = merged(); v = view(); tot = sum(v.values())
        cur = {k: x / tot for k, x in v.items()}
        ht = sum(abs(tg.get(k, 0) - cur.get(k, 0)) for k in set(tg) | set(cur)) / 2
        if ht >= drift:
            for s in snaps: s['t'] = on_pick(d) if can else off_pick(d)
            tg = merged()
            ht = sum(abs(tg.get(k, 0) - cur.get(k, 0)) for k in set(tg) | set(cur)) / 2
            pv = tot * (1 - TX * ht)
            parked.clear()
            trade_to({k: pv * w for k, w in tg.items() if w > 0}, d)
        # 회피 규칙: 내일이 큰 분배락일이면 오늘 종가에 옮긴다
        if yearend and i + 1 < len(dates):
            nd = dates[i + 1]
            for k in list(hold):
                if k in (CASH, cashlike) or k in parked: continue
                if lump.at[nd, k]:
                    amt = hold[k] * (1 - TX)
                    new = dict(hold); new.pop(k); new[cashlike] = new.get(cashlike, 0) + amt
                    trade_to(new, d); parked[k] = amt
        eq.append(sum(hold.values()))
    return pd.Series(eq, index=dates), tax_paid


VARIANTS = {
    '현행': (m.BASE_OFF, m.BASE_DEF, False, 'BIL'),
    '현행+연말회피': (m.BASE_OFF, m.BASE_DEF, True, 'BIL'),
    '1위 BIL·GLD·PDBC': (m.BASE_OFF, ('BIL', 'GLD', 'PDBC'), False, 'BIL'),
    '1위+연말회피': (m.BASE_OFF, ('BIL', 'GLD', 'PDBC'), True, 'BIL'),
    '1위 BOXX판+연말회피': (m.BASE_OFF, ('BOXX', 'GLD', 'PDBC'), True, 'BOXX'),
    '원자재없음 BOXX·GLD': (tuple(t for t in m.BASE_OFF if t != 'PDBC'), ('BOXX', 'GLD'), False, 'BOXX'),
}


def main():
    d = m.load()
    adj = d['adj']; adj = adj[(adj.index.dayofweek < 5) & (adj.index <= '2026-12-02')]
    divy = (d['div'] / d['close'].shift(1)).reindex(adj.index).fillna(0)
    adj = adj.copy(); adj['BOXX'] = adj['BIL']; divy['BOXX'] = 0.0
    for marginal in (0.264, 0.418):
        for wname, st in (('긴판 2017-01~', '2017-01-01'), ('짧은판 2020-07~', '2020-07-01')):
            start = pd.Timestamp(st); end = adj.index.max()
            print('\n== 한계세율 %.1f%%' % (marginal * 100), wname, flush=True)
            eqs = {a: {} for a in ANCHORS}; rows = []
            for name, (off, dfn, ye, cl) in VARIANTS.items():
                p = adj[sorted(set(off) | set(dfn) | {'EEM', cl})]
                res, taxes, y22 = [], [], []
                for a in ANCHORS:
                    e, tp = run(p, divy, off, dfn, start, end, a, marginal, yearend=ye, cashlike=cl)
                    eqs[a][name] = e; res.append(m.stats(e)); taxes.append(pd.Series(tp))
                    ye_ = pd.concat([e.iloc[:1], e.resample('A').last()]).pct_change().iloc[1:]
                    y22.append(float(ye_[ye_.index.year == 2022].iloc[0]) if (ye_.index.year == 2022).any() else np.nan)
                r = np.array(res); tx = pd.concat(taxes, axis=1).mean(axis=1)
                rows.append((name, r, tx, np.nanmean(y22)))
            names = list(VARIANTS); rk = np.zeros(len(names))
            for a in ANCHORS:
                rk += rank_sums(pd.DataFrame({k: eqs[a][k] for k in names}))
            rk /= len(ANCHORS)
            for (name, r, tx, y22), q in sorted(zip(rows, rk), key=lambda z: z[1]):
                print('  %-22s 순위 %.2f 칼마 %.2f (%.2f~%.2f) 연복리 %.1f%% 낙폭 %.1f%% 샤프 %.2f 2022 %+.1f%% | 4억 기준 추가세금 연평균 %.0f만 최대 %.0f만원' % (
                    name, q, r[:, 2].mean(), r[:, 2].min(), r[:, 2].max(), r[:, 0].mean() * 100,
                    r[:, 1].mean() * 100, r[:, 3].mean(), y22 * 100, tx.mean() / 1e4, tx.max() / 1e4))


if __name__ == '__main__':
    main()
