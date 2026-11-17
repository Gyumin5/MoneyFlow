"""입출금 장부의 계산 규칙을 실제로 있었던 날의 값으로 확인한다."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "trade", "ops"))
import cash_flow_ledger as L  # noqa: E402


def _kinds(ev):
    return [(e["kind"], round(e["amount_krw"])) for e in ev]


def test_upbit_withdraw_with_interest_same_day():
    # 2026-11-17 모양: 체결 0건, 원화가 1천만 원 출금과 이용료 188,394 만큼 바뀌었다(잔고는 가짜 값).
    ev = L.upbit_day("2026-11-17", {"KRW": 50_000_000, "coins": {}}, {"KRW": 40_188_394, "coins": {}}, [], {})
    assert _kinds(ev) == [("출금", -10_000_000), ("기타", 188_394)]


def test_upbit_trade_day_leaves_nothing():
    # 매도 체결로 원화가 늘어난 날은 나머지가 0 이어야 한다.
    fills = [{"currency": "SOL", "side": "ask", "volume": 10.0, "funds": 1_200_000.0, "fee": 600.0}]
    ev = L.upbit_day("d", {"KRW": 1_000_000, "coins": {"SOL": 10.0}},
                     {"KRW": 2_199_400, "coins": {}}, fills, {"SOL": 120_000})
    assert ev == []


def test_upbit_usdt_bought_and_sent_shows_as_coin_out():
    # 원화로 테더를 사서 바로 보냈다 — 잔량은 0 그대로인데 산 개수만큼 나간 것으로 잡힌다.
    fills = [{"currency": "USDT", "side": "bid", "volume": 7300.0, "funds": 9_995_000.0, "fee": 5_000.0}]
    ev = L.upbit_day("d", {"KRW": 20_000_000, "coins": {}}, {"KRW": 10_000_000, "coins": {}},
                     fills, {"USDT": 1_369})
    assert len(ev) == 1 and ev[0]["kind"] == "코인 나감" and ev[0]["asset"] == "USDT"
    assert abs(ev[0]["qty"] + 7300.0) < 1e-9


def _kis(total, h):
    return {"total_krw": total, "h": h}


def test_kis_round_deposit_on_quiet_day():
    # 2026-07-13: 매매 없고 가격 그대로, 가격분을 빼고 남은 돈이 300만 원 남짓 (07-12 300만 원 입금).
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 3_020_194, {"A": (10.0, 100.0)})
    ev = L.kis_day("2026-07-13", prev, cur, 1507.1, [], {}, set())
    assert _kinds(ev) == [("입금", 3_000_000), ("기타", 20_194)]


def test_kis_pension_once_per_month():
    prev = _kis(5_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(5_000_000.0 - 529_246, {"A": (10.0, 100.0)})
    seen = set()
    ev = L.kis_day("2026-08-19", prev, cur, 1400.0, [], {}, seen)
    assert _kinds(ev) == [("출금", -500_000), ("기타", -29_246)]
    # 같은 달에 비슷한 돈이 또 빠지면 연금으로 다시 잡지 않는다.
    ev2 = L.kis_day("2026-08-25", prev, cur, 1400.0, [], {}, seen)
    assert _kinds(ev2) == [("기타", -529_246)]


def test_kis_month_end_deposit_on_trade_day():
    # 2026-09-01: 08-31 1천만 원 입금과 큰 매매가 겹쳐 나머지가 930만 원 남짓.
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 9_297_709, {"A": (5.0, 100.0)})
    ev = L.kis_day("2026-09-01", prev, cur, 1373.6, [], {}, set())
    assert _kinds(ev) == [("입금", 10_000_000), ("기타", -702_291)]


def test_kis_dividend_matched_by_expected_amount():
    # 2026-06-20: EEM 예상 세후 $381.89, 현금 +$381.67.
    pending = L.expected_dividends([("2026-06-15", "EEM", 0.351)], {"2026-06-15": {"EEM": 1280}})
    prev = _kis(1_000_000.0, {"EEM": (1280.0, 90_000.0)})
    cur = _kis(1_000_000.0 + 381.67 * 1523.4, {"EEM": (1280.0, 90_000.0)})
    ev = L.kis_day("2026-06-20", prev, cur, 1523.4, pending, {}, set())
    assert [e["kind"] for e in ev] == ["배당"] and pending[0]["paid"]


def test_kis_far_from_round_is_flagged_not_guessed():
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 1_450_000, {"A": (10.0, 100.0)})
    ev = L.kis_day("2026-08-10", prev, cur, 1400.0, [], {}, set())
    assert [e["kind"] for e in ev] == ["확인 필요"]


def test_kis_trade_day_large_residual_is_flagged():
    # 매매가 낀 날은 백만 단위에 붙어 있어도 결제일 차이일 수 있어 정하지 않는다.
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 5_000_000, {"A": (5.0, 100.0)})
    ev = L.kis_day("2026-08-10", prev, cur, 1400.0, [], {}, set())
    assert [e["kind"] for e in ev] == ["확인 필요"]


def test_confirmed_entry_wins():
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 1_450_000, {"A": (10.0, 100.0)})
    ev = L.kis_day("2026-08-10", prev, cur, 1400.0, [], {"2026-08-10": {"amount_krw": 1_450_000, "note": "x"}}, set())
    assert _kinds(ev) == [("입금", 1_450_000)]
