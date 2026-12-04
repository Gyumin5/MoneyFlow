"""유니버스에서 빠진 종목을 든 스냅샷을 그날 신호로 다시 채우는지 (2026-12-04 PDBC·BNDX 제외).

서버 상태가 BIL·BNDX 50/50 인 채로 새 유니버스(방어 IEF·BIL·GLD)가 깔리는 상황을 그대로 만든다.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    import executor_stock as ex
    fails = []
    sched = ['2027-01-31', '2026-12-16', '2027-01-08']

    def state_with(picks, weights):
        return {'snapshots': {str(i): {'picks': list(picks), 'weights': dict(weights),
                                       'last_rebal_date': '2026-11-23',
                                       'next_rebal_date': sched[i]} for i in range(ex.N_SNAPS)}}

    sig = {'stock': {'risk_on': False, 'defense_picks': ['BIL'], 'defense_weights': {'BIL': 1.0}}}

    # 1) BNDX 를 든 스냅샷은 셋 다 그날 방어 신호(BIL 100%)로 바뀌고, 앵커 시간표는 그대로다.
    st = state_with(['BIL', 'BNDX'], {'BIL': 0.5, 'BNDX': 0.5})
    got = ex.refill_retired_snaps(sig, st)
    if got != ['0', '1', '2']:
        fails.append(f'1: 다시 채운 스냅샷 {got}')
    if ex.merge_tranches(st) != {'BIL': 1.0}:
        fails.append(f'1: 합산 목표 {ex.merge_tranches(st)}')
    if [st['snapshots'][str(i)]['next_rebal_date'] for i in range(ex.N_SNAPS)] != sched:
        fails.append('1: 앵커 시간표가 바뀌었다')
    if not st.get('rebalancing_needed'):
        fails.append('1: rebalancing_needed 가 안 섰다')

    # 2) 유니버스 안 종목만 든 스냅샷은 건드리지 않는다.
    st2 = state_with(['BIL', 'GLD'], {'BIL': 0.5, 'GLD': 0.5})
    if ex.refill_retired_snaps(sig, st2) != [] or 'rebalancing_needed' in st2:
        fails.append('2: 유니버스 안 스냅샷을 건드렸다')

    # 3) 신호가 온전하지 않으면 빠진 종목이 있어도 그대로 둔다(보유 유지).
    st3 = state_with(['BIL', 'BNDX'], {'BIL': 0.5, 'BNDX': 0.5})
    bad = {'stock': {'risk_on': False, 'defense_picks': ['BIL'], 'defense_weights': {'GLD': 1.0}}}
    if ex.refill_retired_snaps(bad, st3) != [] or st3['snapshots']['0']['weights'] != {'BIL': 0.5, 'BNDX': 0.5}:
        fails.append('3: 온전하지 않은 신호로 덮었다')

    # 4) 하나만 빠진 종목을 들었으면 그 하나만 바뀐다.
    st4 = state_with(['BIL', 'GLD'], {'BIL': 0.5, 'GLD': 0.5})
    st4['snapshots']['1'] = {'picks': ['PDBC'], 'weights': {'PDBC': 0.93, 'Cash': 0.07},
                             'last_rebal_date': '2026-10-08', 'next_rebal_date': sched[1]}
    if ex.refill_retired_snaps(sig, st4) != ['1'] or st4['snapshots']['0']['weights'] != {'BIL': 0.5, 'GLD': 0.5}:
        fails.append(f"4: {st4['snapshots']}")

    # 6) 카나리 켜진 날은 공격 신호로 채우고, 앵커 시간표는 그대로다.
    st6 = state_with(['BIL', 'BNDX'], {'BIL': 0.5, 'BNDX': 0.5})
    on = {'stock': {'risk_on': True, 'offense_picks': ['SPY', 'GLD'],
                    'offense_weights': {'SPY': 1 / 3, 'GLD': 1 / 3, 'Cash': 1 / 3}}}
    if ex.refill_retired_snaps(on, st6) != ['0', '1', '2'] or st6['snapshots']['2']['picks'] != ['SPY', 'GLD'] \
            or [st6['snapshots'][str(i)]['next_rebal_date'] for i in range(ex.N_SNAPS)] != sched:
        fails.append(f"6: {st6['snapshots']}")

    # 7) 새 신호에도 빠진 종목이 섞였으면 덮지 않는다 — 덮으면 매 회차 정리가 되풀이된다.
    st7 = state_with(['BIL', 'BNDX'], {'BIL': 0.5, 'BNDX': 0.5})
    mixed = {'stock': {'risk_on': False, 'defense_picks': ['BIL', 'PDBC'],
                       'defense_weights': {'BIL': 0.5, 'PDBC': 0.5}}}
    if ex.refill_retired_snaps(mixed, st7) != [] or 'rebalancing_needed' in st7:
        fails.append(f"7: {st7}")

    # 8) 현금 키 대소문자는 빠진 종목으로 잡지 않는다.
    st8 = state_with(['BIL'], {'BIL': 0.5, 'CASH': 0.5})
    if ex.refill_retired_snaps(sig, st8) != []:
        fails.append('8: CASH 를 빠진 종목으로 잡았다')

    # 5) 유니버스 정의 자체 — PDBC·BNDX 가 빠지고 방어는 IEF·BIL·GLD 다.
    s = ex.stock_strat
    if 'PDBC' in s.OFFENSIVE_STOCK_UNIVERSE or set(s.DEFENSIVE_STOCK_UNIVERSE) != {'IEF', 'BIL', 'GLD'}:
        fails.append(f'5: {s.OFFENSIVE_STOCK_UNIVERSE} / {s.DEFENSIVE_STOCK_UNIVERSE}')

    for f in fails:
        print('FAIL', f)
    print('OK' if not fails else f'{len(fails)} FAIL')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
