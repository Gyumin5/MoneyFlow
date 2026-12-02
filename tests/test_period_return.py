"""기간 수익률이 입출금을 손익에서 빼고, 장부가 없는 구간은 거절하는지 본다."""
import os
import sqlite3
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'trade', 'ops'))
import period_return as pr  # noqa: E402


def _db():
    c = sqlite3.connect(":memory:")
    c.execute("create table snapshots (id integer primary key, snapshot_date text, total_krw real)")
    c.execute("create table cash_flows (date text, amount_krw real, is_external int)")
    c.executemany("insert into snapshots (snapshot_date, total_krw) values (?, ?)",
                  [("2026-06-30", 1000.0), ("2026-07-10", 1150.0), ("2026-07-20", 1300.0)])
    c.executemany("insert into cash_flows values (?, ?, ?)",
                  [("2026-07-10", 100.0, 1), ("2026-07-15", 55.0, 0)])
    return c


def test_deposit_is_not_counted_as_gain():
    r = pr.period_return(_db(), "2026-06-30", "2026-07-20")
    assert r["net_flow"] == 100.0          # 내부 이동(is_external=0)은 안 센다
    assert r["gain"] == 200.0              # 1300 - 1000 - 100
    assert abs(r["ret"] - 200.0 / (1000.0 + 100.0 * 10 / 20)) < 1e-12


def test_flow_on_start_day_belongs_to_start_snapshot():
    r = pr.period_return(_db(), "2026-07-10", "2026-07-20")
    assert r["net_flow"] == 0 and r["gain"] == 150.0


def test_period_before_ledger_is_refused():
    c = _db()
    c.execute("insert into snapshots (snapshot_date, total_krw) values ('2026-01-01', 900.0)")
    try:
        pr.period_return(c, "2026-01-01", "2026-07-20")
    except ValueError as e:
        assert "장부" in str(e)
    else:
        raise AssertionError("장부 없는 기간을 계산했다")
