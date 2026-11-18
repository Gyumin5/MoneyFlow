"""세 계좌의 하루 입출금을 잔고 변화와 매매 기록으로 가려내 assets.db 의 cash_flows 표에 적는다.

돈이 오가는 길(운영자 2026-11-17): 주식 ↔ 카카오뱅크, 업비트 ↔ 케이뱅크,
바이낸스 ↔ 업비트(테더로만). 그래서
- 업비트: 구간 원화 변화에서 체결분을 빼면 바깥 입출금(케이뱅크)이 남는다. 나머지가 백만 단위에
  2% 안으로 붙으면 입출금, 1백만 원 이상인데 안 붙으면 "확인 필요", 작은 돈은 기타(예치금 이용료).
  코인은 수량으로 같은 계산을 해서, 산 테더가 잔량에 안 남았으면 그만큼 바이낸스로 나간 것이다.
- 바이낸스: 추정하지 않는다. 입금·출금·지갑 이체 내역을 그대로 읽고, 사건 시각 뒤 첫 스냅샷 날짜에 붙인다.
- 주식: 총자산 변화에서 "전날 수량 × 가격 변화" 를 뺀 나머지를 본다(현금은 원화라 환율 평가분 없음).
  배당은 예상액(수량 × 주당 배당 × 0.85)과 맞으면 배당. 매달 반복(연금 -50만, 월말 입금 +1천만)을
  먼저 빼고, 매매 없는 날 백만 단위에 2% 안으로 붙으면 카카오뱅크 입출금, 아니면 "확인 필요".
- 운영자 확인은 --confirm 파일 하나가 정본이다:
  {"YYYY-MM-DD": [{"account": "stock"|"upbit", "amount_krw": 금액, "note": "..."}]}
  금액 0 은 "입출금 아님" 이다 — 그날 그 계좌의 나머지를 기타로 돌린다.

계산은 읽는 창(read_since)과 다시 쓰는 창(write_since)을 나눈다. 배당 결제·반복 이동을 맞추려면
앞쪽 맥락이 필요해서, 읽는 창은 쓰는 창보다 25일 이상, 그리고 그달 1일보다 앞에서 시작한다.
쓰는 창 안의 줄만 한 트랜잭션으로 지우고 다시 넣는다. 매매 경로와 무관하다.
토론 run-20261118T003100Z.
"""
import json
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
FLOW_MIN_KRW = 1_000_000
UNIT_KRW = 1_000_000
DIV_TAX = 0.85
DIV_PAY_WINDOW_DAYS = 25
ROUND_TOL = 0.02  # 백만 단위에서 2% 안이면 입출금으로 본다(매매 없는 구간만)
READ_LEAD_DAYS = 25
WRITE_DAYS = 7
# 매달 한 번 있는 이동(운영자 2026-11-17). 연금은 매매 없는 날만 본다. 월말 입금(말일 1천만 원)은
# 금액이 커서 매매가 낀 날(결제 시차)에도 ±10% 로 잡되, 말일 전후(28일~3일)에만 붙인다.
RECURRING_KIS = [
    {"label": "연금 이체", "amount_krw": -500_000, "tol": 0.3, "trade_ok": False, "days": None},
    {"label": "월말 입금", "amount_krw": 10_000_000, "tol": 0.1, "trade_ok": True, "days": (28, 3)},
]
EXTERNAL = {("stock", "입금"), ("stock", "출금"), ("upbit", "입금"), ("upbit", "출금")}


# ── 순수 계산 ──────────────────────────────────────────────────────────

def ev(date, account, kind, amount_krw, note, asset="KRW", **kw):
    e = {"date": date, "account": account, "kind": kind, "asset": asset,
         "amount_krw": amount_krw, "note": note, "src_id": "", "source": "auto"}
    e.update(kw)
    return e


def round_unit(x, unit=UNIT_KRW):
    """가장 가까운 단위(반은 0 에서 먼 쪽). round() 의 짝수 반올림을 쓰지 않는다."""
    return math.copysign(math.floor(abs(x) / unit + 0.5) * unit, x)


def near_unit(x):
    u = round_unit(x)
    return u if u and abs(x - u) <= ROUND_TOL * abs(u) else 0.0


def upbit_trade_delta(fills):
    """체결 목록 → (원화 순유입, {코인: 순매수 수량}). 매도 +, 매수 -, 수수료 포함."""
    krw, qty = 0.0, {}
    for f in fills:
        cur = f["currency"]
        if f["side"] == "ask":
            krw += f["funds"] - f["fee"]
            qty[cur] = qty.get(cur, 0.0) - f["volume"]
        else:
            krw -= f["funds"] + f["fee"]
            qty[cur] = qty.get(cur, 0.0) + f["volume"]
    return krw, qty


def _apply_confirmed(date, account, resid, confirmed, out):
    """확인 파일의 그날 그 계좌 항목을 적용하고 남은 나머지를 돌려준다. 항목이 있으면 True."""
    items = [c for c in confirmed.get(date, []) if c.get("account") == account]
    for c in items:
        amt = float(c["amount_krw"])
        if amt:
            out.append(ev(date, account, "입금" if amt > 0 else "출금", amt,
                          "운영자 확인: " + c.get("note", ""), source="confirmed"))
            resid -= amt
    return resid, bool(items)


def upbit_day(date, prev, cur, fills, prices, confirmed=None):
    """업비트 한 구간. prev/cur = {'KRW': 원화, 'coins': {코인: 수량}}, prices = {코인: 원화가격}."""
    out = []
    t_krw, t_qty = upbit_trade_delta(fills)
    res = cur["KRW"] - prev["KRW"] - t_krw
    res, resolved = _apply_confirmed(date, "upbit", res, confirmed or {}, out)
    if not resolved and abs(res) >= FLOW_MIN_KRW:
        flow = near_unit(res)
        if flow:
            out.append(ev(date, "upbit", "입금" if flow > 0 else "출금", flow, "케이뱅크"))
            res -= flow
        else:
            out.append(ev(date, "upbit", "확인 필요", res, "체결로 설명 안 되고 백만 단위에서도 멀다"))
            res = 0.0
    if abs(res) >= 1:
        out.append(ev(date, "upbit", "기타", res, "매매 없이 바뀐 원화(예치금 이용료 등)"))
    for coin in sorted(set(prev["coins"]) | set(cur["coins"]) | set(t_qty)):
        dq = cur["coins"].get(coin, 0.0) - prev["coins"].get(coin, 0.0) - t_qty.get(coin, 0.0)
        if abs(dq) < 1e-6:
            continue
        p = prices.get(coin)
        out.append(ev(date, "upbit", "코인 들어옴" if dq > 0 else "코인 나감",
                      dq * p if p else None,
                      ("바이낸스와 오간 것으로 본다" if coin == "USDT" else "") + ("" if p else " 금액 미상"),
                      asset=coin, qty=dq))
    return out


def kis_residual(prev, cur):
    """주식 하루 나머지(원). prev/cur = {'total_krw', 'fx', 'h': {종목: (수량, 원화가격)}}.
    전날 보유의 가격 변화만 뺀다. 현금은 원화로 들고 있다 — 스냅샷의 cash_usd 는 cash_krw 를
    환율로 나눈 표시값이라 환율이 움직여도 cash_krw 는 그대로다(2026-05-17→18 확인). 그래서
    현금에 환율 평가분을 매기면 오히려 틀린다(09-23 연금이 +73만으로 바뀌었다, 2026-11-18)."""
    mkt = sum(q * (cur["h"][t][1] - p) for t, (q, p) in prev["h"].items() if t in cur["h"])
    traded = set(cur["h"]) != set(prev["h"]) or any(
        abs(cur["h"][t][0] - prev["h"][t][0]) > 0 for t in cur["h"] if t in prev["h"])
    return cur["total_krw"] - prev["total_krw"] - mkt, traded


def match_dividend(date, resid_krw, fx, pending):
    """pending = [{'ex','ticker','usd','paid'}]. 결제창 안의 미지급 배당 합이 나머지와 맞으면 표시한다."""
    d = datetime.strptime(date, "%Y-%m-%d")
    cands = [p for p in pending if not p["paid"]
             and 0 <= (d - datetime.strptime(p["ex"], "%Y-%m-%d")).days <= DIV_PAY_WINDOW_DAYS]
    usd = resid_krw / fx if fx else 0.0
    for group in [[c] for c in cands] + ([cands] if len(cands) > 1 else []):
        exp = sum(c["usd"] for c in group)
        if exp > 0 and abs(usd - exp) <= max(5.0, 0.05 * exp):
            for c in group:
                c["paid"] = True
            return group, exp
    return None, 0.0


def _in_days(date, days):
    if days is None:
        return True
    d = int(date[8:10])
    return d >= days[0] or d <= days[1]


def _belongs_month(date):
    """월말 입금이 다음 달 1일 스냅샷에 들어오면 전달 몫이다."""
    d = datetime.strptime(date, "%Y-%m-%d")
    if d.day <= 3:
        d = d.replace(day=1) - timedelta(days=1)
    return "%d월분" % d.month


def kis_day(date, prev, cur, pending, confirmed, recurring_seen):
    """recurring_seen = {(라벨, 'YYYY-MM')} — 매달 반복 이동은 그 달 첫 건만 잡는다(호출자가 계속 넘긴다)."""
    out = []
    resid, traded = kis_residual(prev, cur)
    resid, resolved = _apply_confirmed(date, "stock", resid, confirmed, out)
    if resolved:
        if abs(resid) >= 1:
            out.append(ev(date, "stock", "기타", resid, "운영자 확인 뒤 남은 차이"))
        return out
    if resid > 0:
        group, exp = match_dividend(date, resid, cur["fx"], pending)
        if group:
            out.append(ev(date, "stock", "배당", resid,
                          "예상 $%.2f (%s)" % (exp, ", ".join(c["ticker"] for c in group)), asset="USD"))
            return out
    for r in RECURRING_KIS:
        if traded and not r["trade_ok"]:
            continue
        key = (r["label"], date[:7])
        if (key not in recurring_seen and _in_days(date, r["days"])
                and abs(resid - r["amount_krw"]) <= r["tol"] * abs(r["amount_krw"])):
            recurring_seen.add(key)
            note = r["label"] + (" " + _belongs_month(date) if r["days"] else "")
            out.append(ev(date, "stock", "출금" if r["amount_krw"] < 0 else "입금",
                          float(r["amount_krw"]), note))
            resid -= r["amount_krw"]
            break
    if abs(resid) >= FLOW_MIN_KRW:
        unit = 0.0 if traded else near_unit(resid)
        if unit:
            out.append(ev(date, "stock", "입금" if unit > 0 else "출금", unit, "카카오뱅크(백만 단위 추정)"))
            resid -= unit
        else:
            out.append(ev(date, "stock", "확인 필요", resid,
                          "매매가 낀 날이라 결제일 차이일 수 있다" if traded
                          else "매매·배당으로 설명 안 되고 백만 단위에서도 멀다"))
            return out
    if abs(resid) >= 1:
        out.append(ev(date, "stock", "기타", resid, "환율·이자 등 작은 차이"))
    return out


def expected_dividends(divs, holdings_by_date):
    """divs = [(ex, ticker, 주당달러)], holdings_by_date = {날짜: {종목: 수량}} → 세후 예상 목록."""
    dates = sorted(holdings_by_date)
    out = []
    for ex, t, per in sorted(divs):
        prior = [d for d in dates if d <= ex]
        if not prior:
            continue
        q = holdings_by_date[prior[-1]].get(t, 0)
        if q:
            out.append({"ex": ex, "ticker": t, "usd": per * q * DIV_TAX, "paid": False})
    return out


def snap_date_after(t, snaps):
    """사건 시각 t 뒤 첫 스냅샷의 날짜. 없으면 None(아직 안 찍힌 구간)."""
    for s in snaps:
        if s["t"] > t:
            return s["date"]
    return None


def split_fills(fills, snaps):
    """체결을 스냅샷 구간(앞 스냅 < 체결시각 <= 뒤 스냅)으로 나눈다 → {뒤 스냅 날짜: [체결]}."""
    out = {}
    for f in fills:
        d = snap_date_after(f["t"] - timedelta(microseconds=1), snaps)
        if d:
            out.setdefault(d, []).append(f)
    return out


def number_events(events):
    """같은 날·계좌·원천 id 안에서 순번을 매긴다(유일키 date+account+src_id+seq)."""
    seen = {}
    for e in events:
        k = (e["date"], e["account"], e["src_id"])
        e["seq"] = seen.get(k, 0)
        seen[k] = e["seq"] + 1
        e["is_external"] = int((e["account"], e["kind"]) in EXTERNAL)
    return events


ACCOUNT_KO = {"stock": "주식", "upbit": "업비트", "binance": "바이낸스"}


def report_lines(events, date):
    """일간 리포트에 넣을 그날 사건(기타 제외). 없으면 빈 목록."""
    today = [e for e in events if e["date"] == date and e["kind"] != "기타"]
    if not today:
        return []
    lines = ["📒 입출금"]
    for e in today:
        amt = "금액 미상" if e["amount_krw"] is None else format(int(round(e["amount_krw"])), "+,") + "원"
        lines.append("  %s %s %s %s" % (ACCOUNT_KO[e["account"]], e["kind"], amt, e["note"].strip()))
    if any(e["kind"] == "확인 필요" for e in today):
        lines.append("  확인 필요는 무엇이었는지 알려 주면 확인 목록에 적는다")
    return lines


def read_since_for(write_since):
    w = datetime.strptime(write_since, "%Y-%m-%d")
    return (min(w - timedelta(days=READ_LEAD_DAYS), w.replace(day=1)) - timedelta(days=1)).strftime("%Y-%m-%d")


def compute(snaps, fills, divs, binance, confirmed, write_since, usdt_price=None):
    """읽어 둔 자료로 사건을 만든다(외부 호출 없음). write_since 이후 날짜만 돌려준다."""
    by_date = split_fills(fills, snaps)
    pending = expected_dividends(divs, {s["date"]: {t: q for t, (q, _) in s["kis"]["h"].items()}
                                        for s in snaps if s["kis"]})
    events, seen = [], set()
    for prev, cur in zip(snaps, snaps[1:]):
        prices = dict(prev["upbit"]["prices"])
        prices.update(cur["upbit"]["prices"])
        if "USDT" not in prices and usdt_price:
            p = usdt_price(cur["date"])
            if p:
                prices["USDT"] = p
        events += upbit_day(cur["date"], prev["upbit"], cur["upbit"], by_date.get(cur["date"], []),
                            prices, confirmed)
        if prev["kis"] and cur["kis"]:
            events += kis_day(cur["date"], prev["kis"], cur["kis"], pending, confirmed, seen)
    fx = {s["date"]: s["kis"]["fx"] for s in snaps if s["kis"]}
    for b in binance:
        d = snap_date_after(b["t"], snaps)
        if not d:
            continue
        amt = b["qty"] * fx[d] if b["asset"] == "USDT" and d in fx else None
        events.append(ev(d, "binance", b["kind"], amt, b["note"], asset=b["asset"], qty=b["qty"],
                         src_id=b["src_id"]))
    out = [e for e in events if e["date"] >= write_since]
    return number_events(sorted(out, key=lambda e: (e["date"], e["account"])))


# ── 읽기·쓰기(서버에서만) ───────────────────────────────────────────────

def _parse_t(s):
    for f in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, f).replace(tzinfo=KST)
        except ValueError:
            pass
    raise ValueError("created_at 형식을 모른다: %r" % s)


def load_snapshots(db_path, since):
    c = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    rows = c.execute("select snapshot_date, created_at, accounts_json from snapshots "
                     "where snapshot_date >= ? order by snapshot_date", (since,)).fetchall()
    c.close()
    out = []
    for d, ca, aj in rows:
        a = json.loads(aj or "{}")
        u, k = a.get("coin_upbit") or {}, a.get("stock_kis") or {}
        out.append({
            "date": d, "t": _parse_t(ca),
            "upbit": {"KRW": float(u.get("krw_balance", 0.0)),
                      "coins": {h["ticker"]: float(h["qty"]) for h in u.get("holdings", [])},
                      "prices": {h["ticker"]: float(h.get("price", 0.0)) for h in u.get("holdings", [])}},
            "kis": None if not k.get("total_krw") else {
                "total_krw": float(k["total_krw"]),
                "fx": float(k.get("exchange_rate", 0.0)),
                "h": {h["ticker"]: (float(h["qty"]), float(h["value_krw"]) / float(h["qty"]))
                      for h in k.get("holdings", []) if float(h.get("qty", 0)) > 0}},
        })
    return out


def _upbit_get(path, q):
    import hashlib
    import uuid
    from urllib.parse import unquote, urlencode
    import jwt
    import requests
    import config
    qs = urlencode(q)
    tok = jwt.encode({"access_key": config.UPBIT_ACCESS_KEY, "nonce": str(uuid.uuid4()),
                      "query_hash": hashlib.sha512(unquote(qs).encode()).hexdigest(),
                      "query_hash_alg": "SHA512"}, config.UPBIT_SECRET_KEY)
    r = requests.get("https://api.upbit.com" + path + "?" + qs,
                     headers={"Authorization": "Bearer " + tok}, timeout=15)
    r.raise_for_status()
    return r.json()


def upbit_fills(t0, t1):
    """t0~t1 체결을 한 번에 받는다. 업비트 조회 창은 7일까지라 7일씩 나눈다. 체결 시각은 주문 생성 시각."""
    out, a = [], t0
    while a < t1:
        b = min(a + timedelta(days=7), t1)
        for state in ("done", "cancel"):
            for o in _upbit_get("/v1/orders/closed", {"state": state, "start_time": a.isoformat(),
                                                      "end_time": b.isoformat(), "limit": 1000}):
                vol = float(o.get("executed_volume") or 0)
                if vol <= 0:
                    continue
                funds = o.get("executed_funds")
                if funds is None:
                    funds = sum(float(t["funds"]) for t in _upbit_get("/v1/order", {"uuid": o["uuid"]}).get("trades", []))
                out.append({"currency": o["market"].split("-", 1)[1], "side": o["side"], "volume": vol,
                            "funds": float(funds), "fee": float(o.get("paid_fee") or 0),
                            "t": datetime.fromisoformat(o["created_at"]).astimezone(KST)})
        a = b
    return out


def upbit_usdt_close(date):
    """업비트 KRW-USDT 그날 일봉 종가(공개 시세). 실패하면 None."""
    import requests
    try:
        r = requests.get("https://api.upbit.com/v1/candles/days",
                         params={"market": "KRW-USDT", "to": date + "T23:59:59+09:00", "count": 1}, timeout=10)
        r.raise_for_status()
        rows = r.json()
        return float(rows[0]["trade_price"]) if rows else None
    except Exception:
        return None


def binance_events(t0, t1):
    from binance.client import Client
    import config
    c = Client(config.BINANCE_API_KEY, config.BINANCE_API_SECRET)
    s, e, day = int(t0.timestamp() * 1000), int(t1.timestamp() * 1000), 86_400_000
    out, a = [], s
    while a < e:
        b = min(a + 29 * day, e)
        rows = ([("입금", r["insertTime"], r["coin"], float(r["amount"]), r.get("txId") or r.get("id", ""))
                 for r in c.get_deposit_history(startTime=a, endTime=b)]
                + [("출금", int(datetime.strptime(r["applyTime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() * 1000),
                    r["coin"], -float(r["amount"]), r.get("txId") or r.get("id", ""))
                   for r in c.get_withdraw_history(startTime=a, endTime=b)]
                + [("지갑 이체", r["time"], r["asset"], float(r["income"]), str(r.get("tranId", "")))
                   for r in c.futures_income_history(incomeType="TRANSFER", startTime=a, endTime=b, limit=1000)])
        for kind, ms, coin, amt, sid in rows:
            out.append({"t": datetime.fromtimestamp(ms / 1000, KST), "kind": kind, "asset": coin, "qty": amt,
                        "src_id": str(sid),
                        "note": "업비트와 오간 것으로 본다" if kind != "지갑 이체" else "현물↔선물 지갑"})
        a = b
    return out


def yf_dividends(tickers, since):
    import yfinance as yf
    out = []
    for t in tickers:
        dv = yf.Ticker(t).dividends
        for ts, v in dv[dv.index >= since].items():
            out.append((ts.strftime("%Y-%m-%d"), t, float(v)))
    return out


def load_confirmed(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def build(db_path, write_since, confirm_path=None, read_since=None):
    snaps = load_snapshots(db_path, read_since or read_since_for(write_since))
    if len(snaps) < 2:
        return []
    tickers = sorted({t for s in snaps if s["kis"] for t in s["kis"]["h"]})
    return compute(snaps, upbit_fills(snaps[0]["t"], snaps[-1]["t"]), yf_dividends(tickers, snaps[0]["date"]),
                   binance_events(snaps[0]["t"], snaps[-1]["t"]), load_confirmed(confirm_path) if confirm_path else {},
                   write_since, upbit_usdt_close)


SCHEMA = """CREATE TABLE IF NOT EXISTS cash_flows (
    date TEXT NOT NULL, account TEXT NOT NULL, kind TEXT NOT NULL, asset TEXT NOT NULL,
    qty REAL, amount_krw REAL, note TEXT, source TEXT NOT NULL, src_id TEXT NOT NULL DEFAULT '',
    seq INTEGER NOT NULL, is_external INTEGER NOT NULL, computed_at TEXT NOT NULL,
    UNIQUE (date, account, src_id, seq))"""


def write_events(db_path, events, write_since, computed_at):
    """쓰는 창의 줄을 한 트랜잭션으로 바꾼다. 실패하면 이전 줄이 그대로 남는다."""
    c = sqlite3.connect(db_path, timeout=30)
    try:
        c.execute(SCHEMA)
        with c:
            c.execute("DELETE FROM cash_flows WHERE date >= ?", (write_since,))
            c.executemany(
                "INSERT INTO cash_flows (date, account, kind, asset, qty, amount_krw, note, source, src_id, seq,"
                " is_external, computed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [(e["date"], e["account"], e["kind"], e["asset"], e.get("qty"), e["amount_krw"], e["note"],
                  e["source"], e["src_id"], e["seq"], e["is_external"], computed_at) for e in events])
    finally:
        c.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/home/ubuntu/assets.db")
    ap.add_argument("--write-since", help="이 날짜부터 다시 계산한다(기본: 오늘-%d일)" % WRITE_DAYS)
    ap.add_argument("--read-since", help="맥락을 읽기 시작할 날짜(기본: 쓰는 창에서 자동)")
    ap.add_argument("--confirm", default="/home/ubuntu/cash_flow_confirm.json")
    ap.add_argument("--write", action="store_true", help="cash_flows 표에 쓴다(없으면 출력만)")
    a = ap.parse_args()
    sys.path.insert(0, "/home/ubuntu")
    now = datetime.now(KST)
    ws = a.write_since or (now - timedelta(days=WRITE_DAYS)).strftime("%Y-%m-%d")
    events = build(a.db, ws, a.confirm, a.read_since)
    if a.write:
        write_events(a.db, events, ws, now.strftime("%Y-%m-%d %H:%M:%S"))
    for e in events:
        amt = "미상" if e["amount_krw"] is None else format(int(round(e["amount_krw"])), ",")
        q = " %s %.4f" % (e["asset"], e["qty"]) if e.get("qty") is not None else ""
        print("%s %-7s %-8s %15s%s %s" % (e["date"], e["account"], e["kind"], amt, q, e["note"]))
    print("written=%d since=%s" % (len(events), ws) if a.write else "dry since=%s" % ws)
    # 리포트가 읽는 자리(recommend_personal.run_cash_flow_ledger). 표시 아래는 리포트 줄뿐이다.
    print("---REPORT---")
    print("\n".join(report_lines(events, now.strftime("%Y-%m-%d"))))
