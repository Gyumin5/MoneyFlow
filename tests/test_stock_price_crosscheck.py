#!/usr/bin/env python3
"""전략용 가격이 분배락을 늦게 반영한 야후 값을 가짜 폭락으로 들이지 않는지 본다 (2026-12-04).

2026-12-03 PDBC 가 주당 4.4871달러(가격의 25%)를 분배했다. KIS 수정주가는 그날 과거를
깎아 두어 하루 수익률이 -0.62% 였지만, 야후 수정종가는 다음 날까지 조정을 안 해
17.95 → 13.38(-25%) 로 보였다. 집행기 신호는 야후 값을 쓴다.

여기서 고정하는 계약(_fetch_strategy_prices 를 호출자 쪽에서 본다):
  · 최근 다섯 날 중 야후 수익률이 KIS 수정주가 수익률과 2% 넘게 어긋나면 그날 수익률을
    KIS 값으로 맞추고, 그 앞쪽 날끼리의 수익률은 그대로 둔다.
  · 두 값이 맞으면 손대지 않는다(양성 대조).
  · KIS 로 확인 못 한 날에 15% 넘는 하루 변동이 있으면 '__price_unverified__' 를 돌려
    호출자가 그 회차를 건너뛰게 한다.

망·자격증명 미사용. yfinance 와 KIS 조회를 둘 다 가짜로 바꿔 돌린다.
실행: python3 tests/test_stock_price_crosscheck.py  (bash run_tests.sh 에 자동 포함)
"""
import datetime as _dt
import os
import sys
import types

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'trade'))
import executor_stock as ex  # noqa: E402

FAILED = []


def check(name, cond, detail=''):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILED.append(name)


DATES = pd.to_datetime(['2026-11-25', '2026-11-27', '2026-11-30', '2026-12-01',
                        '2026-12-02', '2026-12-03'])
RAW = [17.45, 17.59, 17.49, 17.83, 17.95, 13.38]           # 야후가 늦게 준 값(분배 미반영)
ADJ = [13.0879, 13.1929, 13.1179, 13.3729, 13.4629, 13.38]  # KIS MODP=1 실제 응답


def run(yahoo, kis_rows):
    """kis_rows = {날짜문자열: 종가} 또는 None(조회 실패)."""
    frame = pd.DataFrame({'Close': yahoo}, index=DATES)
    fake = types.ModuleType('yfinance')
    fake.download = lambda t, **kw: frame
    old = (sys.modules.get('yfinance'), ex.log, ex._get, ex.KIS_FILL_ENABLED)

    def fake_get(path, tr, params, retries=2):
        assert params['MODP'] == '1'
        if kis_rows is None:
            raise RuntimeError('KIS down')
        return {'output2': [{'xymd': d.replace('-', ''), 'clos': str(c)}
                            for d, c in kis_rows.items()]}
    sys.modules['yfinance'] = fake
    ex.log, ex._get, ex.KIS_FILL_ENABLED = (lambda *a, **k: None), fake_get, False
    try:
        return ex._fetch_strategy_prices(['PDBC'], max_close_date=_dt.date(2026, 12, 3))
    finally:
        if old[0] is None:
            sys.modules.pop('yfinance', None)
        else:
            sys.modules['yfinance'] = old[0]
        ex.log, ex._get, ex.KIS_FILL_ENABLED = old[1], old[2], old[3]


KIS = {str(d.date()): c for d, c in zip(DATES, ADJ)}

print("[1] 분배락을 늦게 반영한 야후 값")
got = run(RAW, KIS)
s = got.get('PDBC')
r = s.pct_change() if s is not None else None
check("분배락일 하루 수익률이 KIS 수정주가 값(-0.62%)으로 맞춰진다",
      s is not None and abs(r.iloc[-1] - (13.38 / 13.4629 - 1)) < 1e-9, str(r))
check("분배락일 종가(마지막 값)는 그대로다", s is not None and float(s.iloc[-1]) == 13.38, str(s))
check("앞쪽 날끼리의 수익률은 안 바뀐다",
      s is not None and abs(r.iloc[-2] - (17.95 / 17.83 - 1)) < 1e-9, str(r))
check("확인 불가로 회차를 막지 않는다", '__price_unverified__' not in got, str(got.keys()))

print("\n[2] 야후가 이미 조정한 값(양성 대조)")
got = run(ADJ, KIS)
check("두 값이 맞으면 손대지 않는다",
      list(got['PDBC'].values) == ADJ and '__price_unverified__' not in got, str(got))

print("\n[3] KIS 조회 실패")
got = run(RAW, None)
check("15% 넘는 하루 변동을 확인 못 하면 회차를 막는다", '__price_unverified__' in got, str(got.keys()))
got = run(ADJ, None)
check("[양성] 큰 변동이 없으면 KIS 가 죽어도 그대로 진행한다",
      '__price_unverified__' not in got and list(got['PDBC'].values) == ADJ, str(got.keys()))

print()
if FAILED:
    print(f"❌ {len(FAILED)}건 실패: {FAILED}")
    sys.exit(1)
print("✅ 전부 통과")
