"""세 계좌의 하루 입출금을 잔고 변화와 매매 기록으로 가려낸다.

돈이 오가는 길(운영자 2026-11-17): 주식 ↔ 카카오뱅크, 업비트 ↔ 케이뱅크,
바이낸스 ↔ 업비트(테더로만). 그래서
- 업비트: 하루 원화 변화에서 체결분을 빼면 바깥 입출금(케이뱅크)이 남는다. 코인은
  수량으로 같은 계산을 해서, 산 테더가 잔량에 안 남았으면 그만큼 바이낸스로 나간 것이다.
  원화 나머지가 1백만 원 이상이면 가장 가까운 백만 원을 입출금으로, 남는 돈은 기타로 둔다
  (예치금 이용료처럼 매매 없이 들어오는 작은 돈이 같은 날 섞이기 때문이다).
- 바이낸스: 추정하지 않는다. 입금·출금·지갑 이체 내역을 그대로 읽는다.
- 주식: 하루 총자산 변화에서 "어제 수량 × 오늘 가격 변화" 를 뺀 나머지를 본다. 배당은
  예상액(수량 × 주당 배당 × 0.85)과 맞으면 배당으로 적는다. 매달 한 번 빠지는 연금 이체
  (-50만 원)는 RECURRING_KIS 로 잡는다. 매매 없는 날 1백만 원이 넘는 나머지가 백만 단위에
  2% 안으로 붙어 있으면 카카오뱅크 입출금으로 반올림하고(07-12 의 300만 원 입금이 그렇게
  300만 원 남짓으로 보였다), 그 밖은 "확인 필요" 로 둔다. 운영자가 확인해 준 것은
  --confirm 파일에 {날짜: {"amount_krw", "note"}} 로 적어 두면 그대로 쓴다.

서버 assets.db 의 일간 스냅샷(09:15)을 읽기만 한다. 매매 경로와 무관하다.
"""
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
FLOW_MIN_KRW = 1_000_000
UNIT_KRW = 1_000_000
DIV_TAX = 0.85
DIV_PAY_WINDOW_DAYS = 25
ROUND_TOL = 0.02  # 백만 단위에서 2% 안이면 입출금으로 본다(주식, 매매 없는 날만)
# 매달 한 번 있는 이동(운영자 2026-11-17). 연금은 환율 평가 흔들림 때문에 폭을 넓게 두고 매매 없는
# 날만 본다. 월말 입금(말일 1천만 원)은 금액이 커서 매매가 낀 날(결제 시차)에도 ±10% 로 잡는다.
RECURRING_KIS = [
    {"label": "연금 이체", "amount_krw": -500_000, "tol": 0.3, "trade_ok": False},
    {"label": "월말 입금", "amount_krw": 10_000_000, "tol": 0.1, "trade_ok": True},
]


# ── 순수 계산 ──────────────────────────────────────────────────────────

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


def round_unit(x, unit=UNIT_KRW):
    return float(round(x / unit) * unit)


def upbit_day(date, prev, cur, fills, prices):
    """업비트 하루 사건. prev/cur = {'KRW': 원화, 'coins': {코인: 수량}}, prices = {코인: 원화가격}."""
    out = []
    t_krw, t_qty = upbit_trade_delta(fills)
    res_krw = cur["KRW"] - prev["KRW"] - t_krw
    if abs(res_krw) >= FLOW_MIN_KRW:
        flow = round_unit(res_krw)
        out.append({"date": date, "account": "upbit", "kind": "입금" if flow > 0 else "출금",
                    "asset": "KRW", "amount_krw": flow, "note": "케이뱅크"})
        res_krw -= flow
    if abs(res_krw) >= 1:
        out.append({"date": date, "account": "upbit", "kind": "기타", "asset": "KRW",
                    "amount_krw": res_krw, "note": "매매 없이 바뀐 원화(예치금 이용료 등)"})
    for coin in sorted(set(prev["coins"]) | set(cur["coins"]) | set(t_qty)):
        dq = cur["coins"].get(coin, 0.0) - prev["coins"].get(coin, 0.0) - t_qty.get(coin, 0.0)
        if abs(dq) < 1e-6:
            continue
        val = dq * prices.get(coin, 0.0)
        out.append({"date": date, "account": "upbit", "kind": "코인 들어옴" if dq > 0 else "코인 나감",
                    "asset": coin, "qty": dq, "amount_krw": val,
                    "note": "바이낸스와 오간 것으로 본다" if coin == "USDT" else ""})
    return out


def kis_residual(prev, cur):
    """주식 하루 나머지(원). prev/cur = {'total_krw', 'h': {종목: (수량, 원화가격)}}."""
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
    # 하나씩, 그리고 전부 합친 것만 본다(조합 폭발을 피한다)
    for group in [[c] for c in cands] + ([cands] if len(cands) > 1 else []):
        exp = sum(c["usd"] for c in group)
        if exp > 0 and abs(usd - exp) <= max(5.0, 0.05 * exp):
            for c in group:
                c["paid"] = True
            return group, exp
    return None, 0.0


def kis_day(date, prev, cur, fx, pending, confirmed, recurring_seen):
    """recurring_seen = {(라벨, 'YYYY-MM')} — 매달 반복 이동은 그 달 첫 건만 잡는다(호출자가 계속 넘긴다)."""
    out = []
    resid, traded = kis_residual(prev, cur)
    if date in confirmed:
        amt = float(confirmed[date]["amount_krw"])
        out.append({"date": date, "account": "stock", "kind": "입금" if amt > 0 else "출금",
                    "asset": "KRW", "amount_krw": amt, "note": "운영자 확인: " + confirmed[date].get("note", "")})
        resid -= amt
    if resid > 0:
        group, exp = match_dividend(date, resid, fx, pending)
        if group:
            out.append({"date": date, "account": "stock", "kind": "배당", "asset": "USD",
                        "amount_krw": resid, "note": "예상 $%.2f (%s)" % (exp, ", ".join(c["ticker"] for c in group))})
            return out
    for r in RECURRING_KIS:
        if traded and not r["trade_ok"]:
            continue
        key = (r["label"], date[:7])
        if key not in recurring_seen and abs(resid - r["amount_krw"]) <= r["tol"] * abs(r["amount_krw"]):
            recurring_seen.add(key)
            out.append({"date": date, "account": "stock", "kind": "출금" if r["amount_krw"] < 0 else "입금",
                        "asset": "KRW", "amount_krw": float(r["amount_krw"]), "note": r["label"]})
            resid -= r["amount_krw"]
            break
    if abs(resid) >= FLOW_MIN_KRW:
        unit = round_unit(resid)
        if not traded and unit and abs(resid - unit) <= ROUND_TOL * abs(unit):
            # 매매 없는 날 백만 단위에 붙은 큰 돈 = 카카오뱅크 입출금(07-12 300만 원, 매달 1일 1천만 원)
            out.append({"date": date, "account": "stock", "kind": "입금" if unit > 0 else "출금",
                        "asset": "KRW", "amount_krw": unit, "note": "카카오뱅크(백만 단위 추정)"})
            resid -= unit
        else:
            out.append({"date": date, "account": "stock", "kind": "확인 필요", "asset": "KRW",
                        "amount_krw": resid,
                        "note": "매매가 낀 날이라 결제일 차이일 수 있다" if traded
                        else "매매·배당으로 설명 안 되고 백만 단위에서도 멀다"})
            return out
    if abs(resid) >= 1:
        out.append({"date": date, "account": "stock", "kind": "기타", "asset": "KRW",
                    "amount_krw": resid, "note": "환율·이자 등 작은 차이"})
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


# ── 읽기(서버에서만) ────────────────────────────────────────────────────

def load_snapshots(db_path, since):
    c = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    rows = c.execute("select snapshot_date, created_at, accounts_json from snapshots "
                     "where snapshot_date >= ? order by snapshot_date", (since,)).fetchall()
    c.close()
    out = []
    for d, ca, aj in rows:
        a = json.loads(aj or "{}")
        u, b, k = a.get("coin_upbit") or {}, a.get("coin_binance") or {}, a.get("stock_kis") or {}
        out.append({
            "date": d,
            "t": datetime.strptime(ca, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST),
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
    """t0~t1 체결. 업비트 조회 창은 7일까지라 나눠 부른다."""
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
                            "funds": float(funds), "fee": float(o.get("paid_fee") or 0)})
        a = b
    return out


def binance_events(t0, t1, fx_by_date):
    from binance.client import Client
    import config
    c = Client(config.BINANCE_API_KEY, config.BINANCE_API_SECRET)
    s, e, day = int(t0.timestamp() * 1000), int(t1.timestamp() * 1000), 86_400_000
    out, a = [], s
    while a < e:
        b = min(a + 29 * day, e)
        rows = ([("입금", r["insertTime"], r["coin"], float(r["amount"])) for r in c.get_deposit_history(startTime=a, endTime=b)]
                + [("출금", int(datetime.strptime(r["applyTime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() * 1000),
                    r["coin"], -float(r["amount"])) for r in c.get_withdraw_history(startTime=a, endTime=b)]
                + [("지갑 이체", r["time"], r["asset"], float(r["income"]))
                   for r in c.futures_income_history(incomeType="TRANSFER", startTime=a, endTime=b, limit=1000)])
        for kind, ms, coin, amt in rows:
            d = datetime.fromtimestamp(ms / 1000, KST).strftime("%Y-%m-%d")
            out.append({"date": d, "account": "binance", "kind": kind, "asset": coin, "qty": amt,
                        "amount_krw": amt * fx_by_date.get(d, 0.0) if coin == "USDT" else 0.0,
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


def build(db_path, since, confirm_path=None):
    snaps = load_snapshots(db_path, since)
    try:
        confirmed = json.load(open(confirm_path)) if confirm_path else {}
    except FileNotFoundError:
        confirmed = {}
    tickers = sorted({t for s in snaps if s["kis"] for t in s["kis"]["h"]})
    pending = expected_dividends(yf_dividends(tickers, since),
                                 {s["date"]: {t: q for t, (q, _) in s["kis"]["h"].items()} for s in snaps if s["kis"]})
    events, seen = [], set()
    for prev, cur in zip(snaps, snaps[1:]):
        prices = dict(prev["upbit"]["prices"]); prices.update(cur["upbit"]["prices"])
        events += upbit_day(cur["date"], prev["upbit"], cur["upbit"], upbit_fills(prev["t"], cur["t"]), prices)
        if prev["kis"] and cur["kis"]:
            events += kis_day(cur["date"], prev["kis"], cur["kis"], cur["kis"]["fx"], pending, confirmed, seen)
    fx = {s["date"]: s["kis"]["fx"] for s in snaps if s["kis"]}
    events += binance_events(snaps[0]["t"], snaps[-1]["t"], fx)
    return sorted(events, key=lambda e: (e["date"], e["account"]))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/home/ubuntu/assets.db")
    ap.add_argument("--since", required=True)
    ap.add_argument("--confirm", default="/home/ubuntu/cash_flow_confirm.json")
    ap.add_argument("--min-print", type=float, default=0.0, help="이보다 작은 기타는 출력에서 뺀다")
    a = ap.parse_args()
    sys.path.insert(0, "/home/ubuntu")
    ev = build(a.db, a.since, a.confirm)
    for e in ev:
        if e["kind"] == "기타" and abs(e["amount_krw"]) < a.min_print:
            continue
        q = " %s %.4f" % (e["asset"], e["qty"]) if "qty" in e else ""
        print("%s %-7s %-8s %15s%s %s" % (e["date"], e["account"], e["kind"],
                                          format(int(round(e["amount_krw"])), ","), q, e["note"]))
    print(json.dumps(ev, ensure_ascii=False), file=sys.stderr)
