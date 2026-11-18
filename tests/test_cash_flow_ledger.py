"""입출금 장부의 계산 규칙을 실제로 있었던 날의 모양으로 확인한다(금액은 가짜 값)."""
import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "trade", "ops"))
import cash_flow_ledger as L  # noqa: E402


def _kinds(ev):
    return [(e["kind"], round(e["amount_krw"])) for e in ev]


def _kis(total, h, fx=1400.0):
    return {"total_krw": total, "h": h, "fx": fx}


# ── 업비트 ──

def test_upbit_withdraw_with_interest_same_day():
    # 2026-11-17 모양: 체결 0건, 원화가 1천만 원 출금과 이용료 188,394 만큼 바뀌었다.
    ev = L.upbit_day("2026-11-17", {"KRW": 50_000_000, "coins": {}}, {"KRW": 40_188_394, "coins": {}}, [], {})
    assert _kinds(ev) == [("출금", -10_000_000), ("기타", 188_394)]


def test_upbit_trade_day_leaves_nothing():
    fills = [{"currency": "SOL", "side": "ask", "volume": 10.0, "funds": 1_200_000.0, "fee": 600.0}]
    ev = L.upbit_day("2026-08-10", {"KRW": 1_000_000, "coins": {"SOL": 10.0}},
                     {"KRW": 2_199_400, "coins": {}}, fills, {"SOL": 120_000})
    assert ev == []


def test_upbit_far_from_round_is_flagged_not_rounded():
    ev = L.upbit_day("2026-08-10", {"KRW": 10_000_000, "coins": {}}, {"KRW": 12_500_000, "coins": {}}, [], {})
    assert [e["kind"] for e in ev] == ["확인 필요"]


def test_upbit_usdt_sent_without_price_is_amount_unknown_not_zero():
    fills = [{"currency": "USDT", "side": "bid", "volume": 7300.0, "funds": 9_995_000.0, "fee": 5_000.0}]
    ev = L.upbit_day("2026-08-10", {"KRW": 20_000_000, "coins": {}}, {"KRW": 10_000_000, "coins": {}}, fills, {})
    assert len(ev) == 1 and ev[0]["kind"] == "코인 나감" and ev[0]["asset"] == "USDT"
    assert ev[0]["amount_krw"] is None and abs(ev[0]["qty"] + 7300.0) < 1e-9


def test_upbit_confirm_zero_resolves_flag():
    conf = {"2026-08-10": [{"account": "upbit", "amount_krw": 0, "note": "입출금 아님"}]}
    ev = L.upbit_day("2026-08-10", {"KRW": 10_000_000, "coins": {}}, {"KRW": 12_500_000, "coins": {}}, [], {}, conf)
    assert _kinds(ev) == [("기타", 2_500_000)]


# ── 주식 ──

def test_kis_round_deposit_on_quiet_day():
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 3_020_194, {"A": (10.0, 100.0)})
    ev = L.kis_day("2026-07-13", prev, cur, [], {}, set())
    assert _kinds(ev) == [("입금", 3_000_000), ("기타", 20_194)]


def test_kis_pension_once_per_month():
    prev = _kis(5_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(5_000_000.0 - 529_246, {"A": (10.0, 100.0)})
    seen = set()
    assert _kinds(L.kis_day("2026-08-19", prev, cur, [], {}, seen)) == [("출금", -500_000), ("기타", -29_246)]
    assert _kinds(L.kis_day("2026-08-25", prev, cur, [], {}, seen)) == [("기타", -529_246)]


def test_kis_month_end_deposit_on_trade_day_is_previous_month():
    # 09-01 스냅샷: 08-31 1천만 원 입금과 큰 매매가 겹쳐 나머지 930만 원 남짓.
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 9_297_709, {"A": (5.0, 100.0)})
    ev = L.kis_day("2026-09-01", prev, cur, [], {}, set())
    assert _kinds(ev) == [("입금", 10_000_000), ("기타", -702_291)]
    assert ev[0]["note"] == "월말 입금 8월분"


def test_kis_mid_month_trade_day_residual_is_not_month_end_deposit():
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 9_500_000, {"A": (5.0, 100.0)})
    assert [e["kind"] for e in L.kis_day("2026-09-15", prev, cur, [], {}, set())] == ["확인 필요"]


def test_kis_dividend_matched_by_expected_amount():
    pending = L.expected_dividends([("2026-06-15", "EEM", 0.351)], {"2026-06-15": {"EEM": 1280}})
    prev = _kis(1_000_000.0, {"EEM": (1280.0, 90_000.0)}, fx=1523.4)
    cur = _kis(1_000_000.0 + 381.67 * 1523.4, {"EEM": (1280.0, 90_000.0)}, fx=1523.4)
    ev = L.kis_day("2026-06-20", prev, cur, pending, {}, set())
    assert [e["kind"] for e in ev] == ["배당"] and pending[0]["paid"]


def test_kis_far_from_round_is_flagged():
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 1_450_000, {"A": (10.0, 100.0)})
    assert [e["kind"] for e in L.kis_day("2026-08-10", prev, cur, [], {}, set())] == ["확인 필요"]


def test_kis_trade_day_large_residual_is_flagged():
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 5_000_000, {"A": (5.0, 100.0)})
    assert [e["kind"] for e in L.kis_day("2026-08-10", prev, cur, [], {}, set())] == ["확인 필요"]


def test_kis_confirmed_entry_wins():
    prev = _kis(1_000_000.0, {"A": (10.0, 100.0)})
    cur = _kis(1_000_000.0 + 1_450_000, {"A": (10.0, 100.0)})
    conf = {"2026-08-10": [{"account": "stock", "amount_krw": 1_450_000, "note": "x"}]}
    ev = L.kis_day("2026-08-10", prev, cur, [], conf, set())
    assert _kinds(ev) == [("입금", 1_450_000)] and ev[0]["source"] == "confirmed"


# ── 구간·창·저장 ──

def _snap(date, kis_total, hour=9, upbit_krw=1_000_000.0):
    return {"date": date, "t": datetime.strptime(date, "%Y-%m-%d").replace(hour=hour, minute=15, tzinfo=L.KST),
            "upbit": {"KRW": upbit_krw, "coins": {}, "prices": {}},
            "kis": {"total_krw": kis_total, "fx": 1400.0, "h": {"EEM": (1000.0, 80_000.0)}}}


def _series(start, end, bumps):
    d, total, out = datetime.strptime(start, "%Y-%m-%d"), 100_000_000.0, []
    while d.strftime("%Y-%m-%d") <= end:
        ds = d.strftime("%Y-%m-%d")
        total += bumps.get(ds, 0.0)
        out.append(_snap(ds, total))
        d += timedelta(days=1)
    return out


def test_dividend_classification_does_not_depend_on_write_window():
    # 배당락 09-25, 10-05 지급. 쓰는 창을 09-30 에서 시작하든 10-04 에서 시작하든 10-05 는 배당이다.
    divs = [("2026-09-25", "EEM", 0.50)]
    paid = 0.50 * 1000 * L.DIV_TAX * 1400.0
    snaps = _series("2026-08-01", "2026-10-06", {"2026-10-05": paid})
    for ws in ("2026-09-30", "2026-10-04"):
        rs = L.read_since_for(ws)
        ev = L.compute([s for s in snaps if s["date"] >= rs], [], divs, [], {}, ws)
        assert [(e["date"], e["kind"]) for e in ev if e["account"] == "stock"] == [("2026-10-05", "배당")]


def test_binance_event_goes_to_next_snapshot_date():
    snaps = _series("2026-10-30", "2026-11-02", {})
    b = [{"t": datetime(2026, 10, 31, 15, 0, tzinfo=L.KST), "kind": "입금", "asset": "USDT", "qty": 100.0,
          "src_id": "tx1", "note": ""}]
    ev = L.compute(snaps, [], [], b, {}, "2026-10-30")
    assert [(e["date"], e["account"], e["src_id"]) for e in ev] == [("2026-11-01", "binance", "tx1")]


def test_fills_split_by_snapshot_interval():
    snaps = _series("2026-08-09", "2026-08-11", {})
    snaps[1]["upbit"]["KRW"] = 2_199_400.0
    snaps[1]["upbit"]["coins"] = {}
    snaps[0]["upbit"]["coins"] = {"SOL": 10.0}
    fills = [{"currency": "SOL", "side": "ask", "volume": 10.0, "funds": 1_200_000.0, "fee": 600.0,
              "t": datetime(2026, 8, 10, 9, 5, tzinfo=L.KST)}]
    snaps[2]["upbit"]["KRW"] = 2_199_400.0
    ev = L.compute(snaps, fills, [], [], {}, "2026-08-09")
    assert [e for e in ev if e["account"] == "upbit"] == []


def test_two_same_day_flows_are_stored_as_two_rows():
    # 매매 없는 말일 다음날 1100만 원 증가 → 월말 입금 + 카카오뱅크 두 줄, 바이낸스 같은 날 입금 두 건.
    snaps = _series("2026-10-31", "2026-11-01", {"2026-11-01": 11_000_000.0})
    b = [{"t": datetime(2026, 10, 31, 12, m, tzinfo=L.KST), "kind": "입금", "asset": "USDT", "qty": 50.0,
          "src_id": "", "note": ""} for m in (0, 30)]
    ev = L.compute(snaps, [], [], b, {}, "2026-10-31")
    assert [e["kind"] for e in ev if e["account"] == "stock"] == ["입금", "입금"]
    assert [e["seq"] for e in ev if e["account"] == "binance"] == [0, 1]
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "a.db")
        L.write_events(db, ev, "2026-10-31", "2026-11-01 09:16:00")
        assert sqlite3.connect(db).execute("select count(*) from cash_flows").fetchone()[0] == len(ev) == 4


def test_failed_write_keeps_previous_rows():
    snaps = _series("2026-10-31", "2026-11-01", {"2026-11-01": 10_000_000.0})
    ev = L.compute(snaps, [], [], [], {}, "2026-10-31")
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "a.db")
        L.write_events(db, ev, "2026-10-31", "t1")
        bad = [dict(ev[0])]
        del bad[0]["seq"]
        with pytest.raises(KeyError):
            L.write_events(db, bad, "2026-10-31", "t2")
        rows = sqlite3.connect(db).execute("select kind, computed_at from cash_flows").fetchall()
        assert rows == [("입금", "t1")]


def test_report_lines_show_today_flows_and_ask_for_flags():
    ev = [L.ev("2026-11-17", "upbit", "출금", -10_000_000.0, "케이뱅크"),
          L.ev("2026-11-17", "upbit", "기타", 188_394.0, "이용료"),
          L.ev("2026-11-17", "stock", "확인 필요", 1_450_000.0, "백만 단위에서 멀다"),
          L.ev("2026-11-16", "stock", "출금", -500_000.0, "연금 이체")]
    lines = L.report_lines(ev, "2026-11-17")
    assert lines[0] == "📒 입출금"
    assert lines[1] == f"  업비트 출금 {-10_000_000:,}원 케이뱅크"
    assert lines[2] == f"  주식 확인 필요 +{1_450_000:,}원 백만 단위에서 멀다"
    assert lines[3].startswith("  확인 필요는") and len(lines) == 4
    assert L.report_lines(ev[1:2], "2026-11-17") == []


def test_created_at_without_seconds_parses():
    assert L._parse_t("2026-05-22 19:55") == datetime(2026, 5, 22, 19, 55, tzinfo=L.KST)
