"""기간 수익률 — 입출금을 뺀 운용 손익과 수익률(수정 디에츠)을 낸다.

assets.db 의 snapshots(하루 자산 합계)와 cash_flows(입출금 장부, is_external=1 만)를 읽기만 한다.
입출금 장부는 그날 스냅샷에 들어간 흐름에 그 날짜를 붙이므로, 기간 [시작, 끝] 에서는
시작일 뒤부터 끝일까지(시작 < 날짜 <= 끝)의 흐름을 센다. 흐름 비중 = (끝 - 흐름일) / (끝 - 시작).

시작·끝 날짜에 스냅샷이 없으면 시작은 그 날 이전 가장 가까운 날, 끝은 그 날 이전 가장 가까운 날을 쓴다.
기간 안에 장부가 계산되지 않은 날이 있으면(장부 첫 날보다 시작이 이르면) 거절한다 — 흐름이
빠진 수익률은 틀린 수다.

서버에 올리지 않고 집에서 돌린다:
  ssh "$SERVER" python3 - --start 2026-06-30 --end 2026-12-02 < trade/ops/period_return.py
"""
import argparse
import sqlite3
import sys
from datetime import date


def snapshot_on_or_before(c, d):
    return c.execute("select snapshot_date, total_krw from snapshots where substr(snapshot_date,1,10) <= ? "
                     "order by snapshot_date desc, id desc limit 1", (d,)).fetchone()


def period_return(c, start, end):
    s = snapshot_on_or_before(c, start)
    e = snapshot_on_or_before(c, end)
    if not s or not e:
        raise ValueError("그 날짜 이전 자산 기록이 없다")
    s_d, v0 = s[0][:10], float(s[1])
    e_d, v1 = e[0][:10], float(e[1])
    if s_d >= e_d:
        raise ValueError("시작 기록(%s)이 끝 기록(%s)보다 앞서야 한다" % (s_d, e_d))
    ledger_first = c.execute("select min(substr(date,1,10)) from cash_flows").fetchone()[0]
    if ledger_first is None or s_d < _day_before(ledger_first):
        raise ValueError("입출금 장부는 %s 부터만 있다 — 시작을 그 전날 이후로" % ledger_first)
    flows = c.execute("select substr(date,1,10), sum(amount_krw) from cash_flows where is_external=1 "
                      "and substr(date,1,10) > ? and substr(date,1,10) <= ? group by 1 order by 1",
                      (s_d, e_d)).fetchall()
    days = (date.fromisoformat(e_d) - date.fromisoformat(s_d)).days
    net = sum(a for _, a in flows)
    weighted = sum(a * (date.fromisoformat(e_d) - date.fromisoformat(d)).days / days for d, a in flows)
    gain = v1 - v0 - net
    return {"start": s_d, "end": e_d, "v0": v0, "v1": v1, "net_flow": net, "gain": gain,
            "ret": gain / (v0 + weighted), "flows": flows}


def _day_before(d):
    return date.fromordinal(date.fromisoformat(d).toordinal() - 1).isoformat()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/home/ubuntu/assets.db")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", default=date.today().isoformat())
    a = ap.parse_args(argv)
    c = sqlite3.connect("file:%s?mode=ro" % a.db, uri=True)
    try:
        r = period_return(c, a.start, a.end)
    except ValueError as e:
        print("계산 못 함: %s" % e)
        return 1
    print("기간 %s ~ %s" % (r["start"], r["end"]))
    print("시작 자산 %s원, 끝 자산 %s원" % (format(round(r["v0"]), ","), format(round(r["v1"]), ",")))
    print("순입출금 %s원 (%d일)" % (format(round(r["net_flow"]), "+,"), len(r["flows"])))
    print("운용 손익 %s원, 수익률 %+.2f%%" % (format(round(r["gain"]), "+,"), r["ret"] * 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
