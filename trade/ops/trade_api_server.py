"""
Trade API Server - Flask based
Provides web API to trigger auto_trade scripts + stock holdings management + asset dashboard
"""
from flask import Flask, jsonify, request
import subprocess
import threading
import os
import json
import sqlite3
import time
from datetime import datetime

app = Flask(__name__)
APP_HOME = os.environ.get('MONEYFLOW_APP_HOME', os.getcwd())

# 인증 토큰 (서버 환경변수 TRADE_PIN — 길고 랜덤한 값, 쓰기/설정변경 API 전용)
TRADE_PIN = os.environ.get('TRADE_PIN', '')
# 잔고조회(읽기전용) 전용 짧은 PIN — TRADE_PIN과 무관, 사용자가 직접 지정
DASHBOARD_PIN = os.environ.get('DASHBOARD_PIN', '')

# 잔고조회 API 무차별대입 방지: IP당 실패 횟수 제한 (in-memory, 프로세스 재시작 시 초기화)
_view_auth_fails = {}
RATE_LIMIT_WINDOW_SEC = 600
RATE_LIMIT_MAX_FAILS = 5

def _rate_limited(ip):
    now = time.time()
    fails = [t for t in _view_auth_fails.get(ip, []) if now - t < RATE_LIMIT_WINDOW_SEC]
    _view_auth_fails[ip] = fails
    return len(fails) >= RATE_LIMIT_MAX_FAILS

def _record_view_fail(ip):
    _view_auth_fails.setdefault(ip, []).append(time.time())

# CORS: 같은 서버에서만 허용 (포트 8080 = serve.py)
ALLOWED_ORIGINS = [o for o in os.environ.get('ALLOWED_ORIGINS', '').split(',') if o]  # 서버에서 환경변수로 설정

@app.after_request
def after_request(response):
    origin = request.headers.get('Origin', '')
    if not ALLOWED_ORIGINS:
        response.headers['Access-Control-Allow-Origin'] = '*'
    elif origin in ALLOWED_ORIGINS:
        response.headers['Access-Control-Allow-Origin'] = origin
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type, X-Auth-PIN')
    response.headers.add('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
    return response

def require_auth():
    """API 인증 체크. PIN이 없거나 불일치하면 403.
    localhost(127.0.0.1/::1) 호출은 신뢰(recommend_personal.py 등 서버 내부 cron/스크립트가
    daily snapshot 저장 등에 인증 없이 호출) — TCP peer 스푸핑 불가능하므로 안전.
    원격 요청은 헤더(X-Auth-PIN) 우선 — GET 요청도 URL/쿼리에 남기지 않고 인증 가능.
    JSON body/쿼리파라미터는 기존 POST 호출과의 하위호환용 fallback."""
    if request.remote_addr in ('127.0.0.1', '::1'):
        return True
    data = request.get_json(silent=True) or {}
    pwd = request.headers.get('X-Auth-PIN') or data.get('password') or request.args.get('password', '')
    if not TRADE_PIN or str(pwd) != TRADE_PIN:
        return False
    return True

def require_view_auth():
    """잔고조회(읽기전용) API 인증. TRADE_PIN 또는 DASHBOARD_PIN 둘 다 허용.
    localhost bypass는 require_auth() 와 동일. IP당 10분/5회 실패 초과 시 잠금(무차별대입 방지)."""
    if request.remote_addr in ('127.0.0.1', '::1'):
        return True
    ip = request.remote_addr
    if _rate_limited(ip):
        return False
    data = request.get_json(silent=True) or {}
    pwd = str(request.headers.get('X-Auth-PIN') or data.get('password') or request.args.get('password', ''))
    if (TRADE_PIN and pwd == TRADE_PIN) or (DASHBOARD_PIN and pwd == DASHBOARD_PIN):
        return True
    _record_view_fail(ip)
    return False

running_tasks = {}
HOLDINGS_FILE = os.environ.get('HOLDINGS_FILE', os.path.join(APP_HOME, 'my_stock_holdings.json'))

# [2026-07-03 보안] 강제거래 엔드포인트 제거: /api/trade/upbit (업비트 풀-에쿼티 강제매수)와
# 헬퍼 run_trade_async 를 삭제. 사유: TRADE_PIN 이 과거 git 히스토리에 노출됐고 포트 5000 이
# 외부에 열려 있어, PIN 만으로 임의 강제매수를 트리거할 수 있는 실질적 노출이었다. 강제거래는
# 필요 시 서버에서 직접 run_executor.sh/run_trade.sh 로만 수행한다(웹 노출 금지).
# 복원이 필요하면 git 이력 참조 후 인증 강화(길고 랜덤한 PIN + 포트 내부화 + rate-limit) 선행.

# --- Stock Holdings API ---
@app.route('/api/holdings', methods=['GET'])
def get_holdings():
    if not require_view_auth():
        return jsonify({"error": "인증 필요"}), 403
    try:
        with open(HOLDINGS_FILE, 'r') as f:
            data = json.load(f)
        return jsonify(data)
    except FileNotFoundError:
        return jsonify({"tickers": [], "updated": ""})

@app.route('/api/holdings', methods=['POST'])
def set_holdings():
    if not require_auth():
        return jsonify({"error": "인증 필요"}), 403
    data = request.get_json(silent=True) or {}
    tickers_str = data.get('tickers', '').strip().upper()
    if not tickers_str:
        holdings = {"tickers": [], "updated": datetime.now().strftime('%Y-%m-%d %H:%M')}
    else:
        tickers = [t.strip() for t in tickers_str.split() if t.strip()]
        holdings = {"tickers": tickers, "updated": datetime.now().strftime('%Y-%m-%d %H:%M')}
    with open(HOLDINGS_FILE, 'w') as f:
        json.dump(holdings, f, indent=2)
    return jsonify({"message": f"Saved {len(holdings['tickers'])} tickers", "holdings": holdings})

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify(running_tasks)

TRADE_STATE_FILE = os.environ.get('COIN_TRADE_STATE_FILE', os.path.join(APP_HOME, 'trade_state.json'))

@app.route('/api/cash_buffer', methods=['POST'])
def update_cash_buffer():
    data = request.get_json() or {}
    if str(data.get('password', '')) != TRADE_PIN:
        return jsonify({"error": "잘못된 비밀번호"}), 403
    new_buffer = data.get('cash_buffer')
    if new_buffer is None or not isinstance(new_buffer, (int, float)):
        return jsonify({"error": "cash_buffer 값 필요 (0.02~0.80)"}), 400
    if not (0.01 <= new_buffer <= 0.95):
        return jsonify({"error": "범위: 0.01~0.95"}), 400

    # Read existing state, update buffer
    state = {}
    try:
        with open(TRADE_STATE_FILE, 'r') as f:
            state = json.load(f)
    except Exception:
        pass
    state['cash_buffer'] = round(new_buffer, 2)
    state['buffer_pct'] = state['cash_buffer']
    state['buffer_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M')
    state['buffer_changed'] = True  # 다음 trade에서 트리거로 인식
    try:
        tmp = TRADE_STATE_FILE + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, TRADE_STATE_FILE)
    except Exception as e:
        return jsonify({"error": f"저장 실패: {e}"}), 500

    invest_pct = round((1 - new_buffer) * 100)
    return jsonify({"message": f"Cash buffer {new_buffer:.0%} (투자 {invest_pct}%) 설정 완료"})

@app.route('/api/cash_buffer', methods=['GET'])
def get_cash_buffer():
    try:
        with open(TRADE_STATE_FILE, 'r') as f:
            state = json.load(f)
        return jsonify({"cash_buffer": state.get('cash_buffer', state.get('buffer_pct', 0.02))})
    except Exception:
        return jsonify({"cash_buffer": 0.02})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

# ─── Asset Dashboard ────────────────────────────────────────────
ASSETS_DB = os.environ.get('ASSETS_DB', os.path.join(APP_HOME, 'assets.db'))

def init_assets_db():
    """SQLite 초기화 (v3: futures_krw 추가)."""
    conn = sqlite3.connect(ASSETS_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        snapshot_date TEXT UNIQUE NOT NULL,
        stock_krw REAL DEFAULT 0,
        coin_krw REAL DEFAULT 0,
        futures_krw REAL DEFAULT 0,
        cash_krw REAL DEFAULT 0,
        total_krw REAL DEFAULT 0,
        fx_rate REAL DEFAULT 0,
        usd_cash REAL DEFAULT 0,
        memo TEXT DEFAULT '',
        accounts_json TEXT DEFAULT '{}',
        created_at TEXT
    )""")
    # 기존 DB 마이그레이션
    try:
        conn.execute("ALTER TABLE snapshots ADD COLUMN futures_krw REAL DEFAULT 0")
    except Exception:
        pass
    conn.commit()
    conn.close()

init_assets_db()

@app.route('/api/assets/snapshots', methods=['GET'])
def get_snapshots():
    """전체 히스토리 조회."""
    if not require_view_auth():
        return jsonify({"error": "인증 필요"}), 403
    conn = sqlite3.connect(ASSETS_DB)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM snapshots ORDER BY snapshot_date").fetchall()]
    # 입출금 장부(cash_flow_ledger.py 가 09:15 리포트 직후 쓴다)의 그날 사건을 줄마다 붙인다.
    # 기타(작은 차이)는 화면에 안 쓰므로 뺀다. 표가 아직 없으면 빈 목록이다.
    flows, computed_at = {}, None
    has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cash_flows'").fetchone()
    if has_table:
        for f in conn.execute("SELECT date, account, kind, asset, qty, amount_krw, note, source, is_external "
                              "FROM cash_flows WHERE kind != '기타' ORDER BY date, account, seq"):
            flows.setdefault(f['date'], []).append(dict(f))
        computed_at = conn.execute("SELECT max(computed_at) FROM cash_flows").fetchone()[0]
    conn.close()
    for r in rows:
        r['flows'] = flows.get(r['snapshot_date'], [])
        r['flows_computed_at'] = computed_at
    return jsonify(rows)

@app.route('/api/assets/snapshots', methods=['POST'])
def save_snapshot():
    """스냅샷 저장 (upsert by date)."""
    if not require_auth():
        return jsonify({"error": "인증 필요"}), 403
    data = request.get_json() or {}
    date = data.get('month', data.get('snapshot_date'))  # 호환: month 또는 snapshot_date
    if not date:
        return jsonify({"error": "snapshot_date 필요 (예: 2026-03-26)"}), 400

    stock = float(data.get('stock_krw', 0))
    coin = float(data.get('coin_krw', 0))
    futures = float(data.get('futures_krw', 0))
    cash = float(data.get('cash_krw', 0))
    total = stock + coin + futures + cash
    fx_rate = float(data.get('fx_rate', 0))
    usd_cash = float(data.get('usd_cash', 0))
    memo = data.get('memo', '')
    accounts = json.dumps(data.get('accounts', {}), ensure_ascii=False)
    now = datetime.now().strftime('%Y-%m-%d %H:%M')

    conn = sqlite3.connect(ASSETS_DB)
    conn.execute("""INSERT INTO snapshots (snapshot_date, stock_krw, coin_krw, futures_krw, cash_krw, total_krw,
                    fx_rate, usd_cash, memo, accounts_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(snapshot_date) DO UPDATE SET
                    stock_krw=?, coin_krw=?, futures_krw=?, cash_krw=?, total_krw=?,
                    fx_rate=?, usd_cash=?, memo=?, accounts_json=?, created_at=?""",
                 (date, stock, coin, futures, cash, total, fx_rate, usd_cash, memo, accounts, now,
                  stock, coin, futures, cash, total, fx_rate, usd_cash, memo, accounts, now))
    conn.commit()
    conn.close()
    return jsonify({"message": f"{date} 저장 완료", "total_krw": total})

def _get_coin_balance_data() -> dict:
    """업비트 코인 잔고 자동 조회."""
    import pyupbit
    from config import UPBIT_ACCESS_KEY, UPBIT_SECRET_KEY
    upbit = pyupbit.Upbit(UPBIT_ACCESS_KEY, UPBIT_SECRET_KEY)
    balances = upbit.get_balances()
    total_krw = 0.0
    krw_balance = 0.0
    holdings = []
    for b in balances:
        if not isinstance(b, dict):
            continue
        currency = b.get('currency', '')
        bal = float(b.get('balance', 0)) + float(b.get('locked', 0))
        if currency == 'KRW':
            krw_balance = bal
            continue
        if bal <= 0:
            continue
        try:
            price = pyupbit.get_current_price(f"KRW-{currency}") or 0
        except Exception:
            price = 0
        val = bal * price
        if val >= 1000:
            holdings.append({
                'ticker': currency,
                'qty': bal,
                'price': price,
                'value': val,
                'weight_value_krw': val,
            })
            total_krw += val
    total_krw += krw_balance
    weights = {}
    if total_krw > 0:
        for h in holdings:
            weights[h['ticker']] = float(h.get('weight_value_krw', 0.0)) / total_krw
        weights['현금'] = krw_balance / total_krw
    return {
        "total_krw": total_krw,
        "krw_balance": krw_balance,
        "holdings": holdings,
        "weights": weights,
        "updated": datetime.now().strftime('%Y-%m-%d %H:%M')
    }


@app.route('/api/assets/coin_balance', methods=['GET'])
def get_coin_balance():
    if not require_view_auth():
        return jsonify({"error": "인증 필요"}), 403
    try:
        return jsonify(_get_coin_balance_data())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def _get_usdkrw_rate() -> float:
    """KIS 기준 USD/KRW 환율."""
    rate = 1500.0
    try:
        from auto_trade_kis import _get, KIS_ACCOUNT, KIS_ACCOUNT_PROD
        data = _get("/uapi/overseas-stock/v1/trading/foreign-margin", "TTTC2101R", {
            "CANO": KIS_ACCOUNT, "ACNT_PRDT_CD": KIS_ACCOUNT_PROD,
        }, retries=1)
        for item in data.get('output', []):
            if isinstance(item, dict) and item.get('natn_name') == '미국' and item.get('crcy_cd') == 'USD':
                rate = float(item.get('bass_exrt', 1500))
                break
    except Exception:
        pass
    return rate


def _get_upbit_usdt_krw_rate() -> float:
    """업비트 KRW-USDT 가격 기반 환율. 김프 반영 목적."""
    rate = 0.0
    try:
        import pyupbit
        price = pyupbit.get_current_price("KRW-USDT")
        if price and float(price) > 0:
            rate = float(price)
    except Exception:
        pass
    return rate


def _get_stock_balance_data() -> dict:
    """한투 해외주식 잔고 자동 조회.

    현금/총자산은 CTRP6548R(투자계좌자산현황)의 tot_asst_amt 기준 — 외화RP(USD)
    자동매매 스윕분을 포함한다. 해외주식 inquire-balance/present-balance 만으로는
    RP 가 누락되어 총자산이 ~RP 만큼 작게 잡힌다. CTRP6548R 실패 시 기존 방식 fallback.
    """
    from auto_trade_kis import (get_balance, get_buying_power_usd, get_account_asset,
                                get_unsettled_amounts)

    holdings_raw, _ = get_balance()
    stock_eval = sum(h['eval_amt'] for h in holdings_raw)
    buying_power = get_buying_power_usd()
    rate = _get_usdkrw_rate()

    asset = get_account_asset()  # CTRP6548R: RP 포함 총자산/현금 (KRW)
    ustl = get_unsettled_amounts()  # T+1 미결제 매도/매수 (KRW)
    ustl_net_krw = float(ustl.get("ustl_net_krw", 0.0))
    if asset.get("tot_asst_amt_krw", 0) > 0:
        # 앱 "계좌 총자산" 과 일치하는 결제기준(전일종가) 총자산을 그대로 사용.
        # 현금 = 실예수금(외화+원화+RP) + 미결제 순매도대금(ustl_net). T+1 결제 전
        # 매도대금이 예수금에 안 잡혀 현금이 과소표시되는 문제 보정 (2026-06-11,
        # 강제 리밸 후 "현금 3%" 혼선). 주식 = total - 실효현금 → 결제 후 앱과 수렴.
        total_krw = asset["tot_asst_amt_krw"]
        cash_krw = asset["cash_total_krw"] + ustl_net_krw  # 실효 현금
        stock_eval_krw = max(0.0, total_krw - cash_krw)
        rp_krw = asset.get("rp_krw", 0.0)
        deposit_krw = asset.get("deposit_krw", 0.0)
        total_usd = total_krw / rate if rate > 0 else stock_eval + buying_power
        cash_usd = cash_krw / rate if rate > 0 else buying_power
    else:
        # fallback: 기존 방식 (RP 누락)
        total_usd = stock_eval + buying_power
        total_krw = total_usd * rate
        cash_krw = buying_power * rate
        cash_usd = buying_power
        rp_krw = 0.0
        deposit_krw = buying_power * rate

    # 종목 평가액은 결제기준 주식합(stock_eval_krw, 앱과 일치)에 비례 스케일.
    # KIS now_pric2(live)·결제기준(전일종가) 가격기준 차이로 live 합(stock_eval×rate)이
    # 앱 주식합과 어긋나므로, 비중·잔차현금이 앱과 맞도록 결제기준으로 환산한다.
    _stock_eval_krw = locals().get('stock_eval_krw', None)
    _live_stock_krw = stock_eval * rate
    if _stock_eval_krw and _live_stock_krw > 0:
        _scale = _stock_eval_krw / _live_stock_krw
    else:
        _scale = 1.0
    holdings = []
    for h in holdings_raw:
        _live_val = float(h.get("eval_amt", 0.0)) * rate
        _val = _live_val * _scale   # 결제기준 환산 (앱과 일치)
        holdings.append({
            **h,
            "price_krw": float(h.get("current_price", 0.0)) * rate,
            "value_krw": _val,
            "value_krw_live": _live_val,
            "weight_value_krw": _val,
        })
    weights = {}
    if total_krw > 0:
        for h in holdings:
            weights[h['ticker']] = float(h.get('weight_value_krw', 0.0)) / total_krw
        weights['현금'] = cash_krw / total_krw
    return {
        "total_krw": total_krw,
        "total_usd": total_usd,
        "stock_eval_usd": stock_eval,
        "buying_power_usd": buying_power,
        "cash_usd": cash_usd,
        "cash_krw": cash_krw,
        "rp_krw": rp_krw,
        "deposit_krw": deposit_krw,
        "ustl_sll_krw": float(ustl.get("ustl_sll_krw", 0.0)),
        "ustl_buy_krw": float(ustl.get("ustl_buy_krw", 0.0)),
        "ustl_net_krw": ustl_net_krw,
        "exchange_rate": rate,
        "holdings": holdings,
        "weights": weights,
        "updated": datetime.now().strftime('%Y-%m-%d %H:%M')
    }


@app.route('/api/assets/stock_balance', methods=['GET'])
def get_stock_balance():
    if not require_view_auth():
        return jsonify({"error": "인증 필요"}), 403
    try:
        return jsonify(_get_stock_balance_data())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _get_binance_balance_data(exchange_rate: float | None = None) -> dict:
    """바이낸스 USDT-M 선물 잔고/포지션 조회."""
    from binance.client import Client
    import config

    rate = exchange_rate or _get_upbit_usdt_krw_rate() or _get_usdkrw_rate()
    api_key = getattr(config, 'BINANCE_API_KEY', '')
    api_secret = getattr(config, 'BINANCE_API_SECRET', '')
    client = Client(api_key, api_secret)

    account = client.futures_account()
    fut_total_usdt = float(account.get('totalMarginBalance') or account.get('totalWalletBalance') or 0.0)
    fut_available_usdt = float(account.get('availableBalance') or 0.0)
    unrealized_usdt = float(account.get('totalUnrealizedProfit') or 0.0)

    # Spot 잔고 합산 (USDT는 현금, 그 외 토큰은 holdings에 추가)
    spot_usdt = 0.0
    spot_other_value_usdt = 0.0
    spot_holdings = []
    try:
        spot_acc = client.get_account()
        spot_prices = None
        for b in spot_acc.get('balances', []):
            asset = b.get('asset', '')
            qty = float(b.get('free', 0)) + float(b.get('locked', 0))
            if qty <= 0:
                continue
            if asset == 'USDT':
                spot_usdt += qty
                continue
            # 다른 토큰: USDT 페어 시세로 평가, 없으면 0 처리
            if spot_prices is None:
                try:
                    spot_prices = {p['symbol']: float(p['price']) for p in client.get_all_tickers()}
                except Exception:
                    spot_prices = {}
            sym = asset + 'USDT'
            price = spot_prices.get(sym, 0.0)
            value = qty * price
            if value < 1.0:  # 1 USDT 미만 dust는 무시
                continue
            spot_other_value_usdt += value
            spot_holdings.append({
                "ticker": asset,
                "symbol": sym,
                "qty": qty,
                "entry_price": 0.0,
                "price": price,
                "price_krw": price * rate,
                "value_usdt": value,
                "value_krw": value * rate,
                "weight_value_krw": value * rate,
                "pnl_usdt": 0.0,
                "pnl_krw": 0.0,
                "account": "spot",
            })
    except Exception:
        pass

    total_usdt = fut_total_usdt + spot_usdt + spot_other_value_usdt
    available_usdt = fut_available_usdt + spot_usdt

    holdings = []
    for p in client.futures_position_information():
        qty = float(p.get('positionAmt') or 0.0)
        if abs(qty) <= 1e-12:
            continue
        symbol = p.get('symbol', '')
        mark = float(p.get('markPrice') or 0.0)
        entry = float(p.get('entryPrice') or 0.0)
        notional = abs(float(p.get('notional') or (qty * mark)))
        pnl = float(p.get('unRealizedProfit') or 0.0)
        margin_usdt = float(
            p.get('positionInitialMargin')
            or p.get('initialMargin')
            or p.get('isolatedMargin')
            or 0.0
        )
        lev = float(p.get('leverage') or 0.0)
        if margin_usdt > 0:
            real_notional = margin_usdt
            if lev <= 0:
                lev = notional / margin_usdt if margin_usdt > 0 else 1.0
        elif lev > 0:
            real_notional = notional / lev
        else:
            real_notional = notional
            lev = 1.0
        # BT 정합: 포지션 현재가치 = 진입시 배분자본(진입마진 = qty*entry/lev) + 미실현PnL.
        # 주의: positionInitialMargin(=notional/lev)은 현재가로 floating 이라 거기에 PnL 을 또 더하면
        # 손익을 (1+1/lev)배로 중복 반영함 → backtest_futures_v25.py margins[coin](진입 고정)+pnl 와 일치시킴.
        entry_margin = (abs(qty) * entry / lev) if lev > 0 else real_notional
        pos_value = entry_margin + pnl
        holdings.append({
            "ticker": symbol.replace("USDT", ""),
            "symbol": symbol,
            "qty": qty,
            "entry_price": entry,
            "price": mark,
            "price_krw": mark * rate,
            "value_usdt": pos_value,
            "value_krw": pos_value * rate,
            "weight_value_krw": pos_value * rate,  # 진입배분자본+미실현PnL = 실제 들고있는 금액(BT 정합)
            "leverage": lev,
            "notional_usdt": notional,
            "entry_margin_usdt": entry_margin,
            "pnl_usdt": pnl,
            "pnl_krw": pnl * rate,
        })
    # 전략 목표 비중(last_target) — 참고용 별도 필드로만 보존 (표시 기본값 아님)
    target_weights = {}
    raw_target = {}
    fut_cash_buf = 0.01
    try:
        with open(os.environ.get('BINANCE_STATE_FILE', os.path.join(APP_HOME, 'binance_state.json')), 'r') as f:
            state = json.load(f)
        last_target = state.get('last_target') or {}
        fut_cash_buf = float(state.get('fut_cash_buffer', state.get('cash_buffer', 0.01)))
        total_target = sum(float(v) for v in last_target.values() if isinstance(v, (int, float)))
        if total_target > 0:
            for k, v in last_target.items():
                if isinstance(v, (int, float)):
                    target_weights['현금' if str(k).upper() == 'CASH' else str(k)] = float(v) / total_target
                    raw_target[str(k).upper()] = float(v) / total_target
    except Exception:
        pass
    # 선물 실행이 실제로 맞추는 값은 명목(=equity×(1-buffer)×목표비중×L)이다.
    # value_usdt(진입마진+미실현PnL) 기준 비중만 보면 이익난 고레버리지 종목이 목표보다
    # 높게 보인다(08-25 SOL 0.374 vs 목표 0.261, 실제 명목은 목표의 -1.8%).
    # 그래서 명목 목표와 편차를 같이 실어 보낸다 — 편차가 체결 밴드(5%) 밖이면 다음 실행에서 주문이 나간다.
    for h in holdings:
        tw = raw_target.get(str(h.get('ticker', '')).upper(), 0.0)
        lev = float(h.get('leverage') or 0.0)
        tgt_notional = fut_total_usdt * (1 - fut_cash_buf) * tw * lev if tw > 0 and lev > 0 else 0.0
        h['target_notional_usdt'] = tgt_notional
        h['notional_dev'] = (float(h.get('notional_usdt', 0.0)) / tgt_notional - 1) if tgt_notional > 0 else None
    holdings.extend(spot_holdings)
    # 실제 구성비중 = 보유 현재가치(선물=마진+미실현PnL, 현물=시장가치) / 실제 계좌가치(equity=totalMarginBalance).
    # 손익을 포지션에 귀속시켜 물린 종목 비중이 실제로 줄어들게 함(현물/주식 카드와 동일하게 손익 반영).
    # 현금 = equity 나머지(잔여 자산). 합계 100%. (이전엔 바이낸스만 last_target 목표값 표시 예외였음.)
    weights = {}
    if total_usdt > 0:
        total_krw = total_usdt * rate
        pos_sum_krw = 0.0
        for h in holdings:
            wv = float(h.get('weight_value_krw', 0.0))
            weights[h['ticker']] = wv / total_krw
            pos_sum_krw += wv
        weights['현금'] = max(0.0, (total_krw - pos_sum_krw) / total_krw)
    return {
        "total_krw": total_usdt * rate,
        "total_usdt": total_usdt,
        "cash_usdt": available_usdt,
        "cash_krw": available_usdt * rate,
        "spot_usdt": spot_usdt,
        "spot_other_value_usdt": spot_other_value_usdt,
        "futures_total_usdt": fut_total_usdt,
        "futures_cash_usdt": fut_available_usdt,
        "unrealized_usdt": unrealized_usdt,
        "exchange_rate": rate,
        "holdings": holdings,
        "weights": weights,
        "target_weights": target_weights,
        "updated": datetime.now().strftime('%Y-%m-%d %H:%M')
    }


@app.route('/api/assets/binance_balance', methods=['GET'])
def get_binance_balance():
    if not require_view_auth():
        return jsonify({"error": "인증 필요"}), 403
    try:
        return jsonify(_get_binance_balance_data())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/assets/live_overview', methods=['GET'])
def get_live_overview():
    """한 번에 한투/업비트/바이낸스 실계좌 현황 조회."""
    if not require_view_auth():
        return jsonify({"error": "인증 필요"}), 403
    result = {"updated": datetime.now().strftime('%Y-%m-%d %H:%M'), "accounts": {}}
    total_krw = 0.0

    try:
        stock = _get_stock_balance_data()
        result["accounts"]["stock_kis"] = stock
        total_krw += float(stock.get("total_krw", 0.0))
    except Exception as e:
        result["accounts"]["stock_kis"] = {"error": str(e)}

    try:
        coin_data = _get_coin_balance_data()
        result["accounts"]["coin_upbit"] = coin_data
        total_krw += float(coin_data.get("total_krw", 0.0))
    except Exception as e:
        result["accounts"]["coin_upbit"] = {"error": str(e)}

    try:
        rate = _get_upbit_usdt_krw_rate()
    except Exception:
        rate = 0.0
    try:
        fut = _get_binance_balance_data(rate)
        result["accounts"]["coin_binance"] = fut
        total_krw += float(fut.get("total_krw", 0.0))
    except Exception as e:
        result["accounts"]["coin_binance"] = {"error": str(e)}

    # 환율 (2026-08-19 추가) — 대시보드·Daily Report 공용 단일 출처.
    # usdkrw = KIS 고시 기준환율(주식 계좌 KRW 환산 기준), usdt_krw = 업비트 KRW-USDT 실거래가.
    # 조회 실패는 0 으로 두고 표시측에서 "조회 실패"로 노출한다(기본값으로 덮지 않음).
    # coin_binance.exchange_rate 는 업비트 실패 시 KIS 로 fallback 되므로 여기선 쓰지 않는다.
    try:
        _fx_usdkrw = float((result["accounts"].get("stock_kis") or {}).get("exchange_rate", 0.0) or 0.0)
    except Exception:
        _fx_usdkrw = 0.0
    result["fx"] = {"usdkrw": _fx_usdkrw, "usdt_krw": float(rate or 0.0)}

    result["total_krw"] = total_krw
    return jsonify(result)


@app.route('/api/assets/rebalance', methods=['POST'])
def calc_rebalance():
    """리밸런싱 배분 계산."""
    data = request.get_json() or {}
    stock = float(data.get('stock_krw', 0))
    coin = float(data.get('coin_krw', 0))
    cash = float(data.get('cash_krw', 0))
    additional = float(data.get('additional_krw', 0))

    total = stock + coin + cash + additional
    if total <= 0:
        return jsonify({"error": "총자산이 0"}), 400

    # 목표 비중: 주식 58.8%, 코인 39.2%, 현금 2%
    target_stock = total * 0.588
    target_coin = total * 0.392
    target_cash = total * 0.02

    diff_stock = target_stock - stock
    diff_coin = target_coin - coin
    diff_cash = target_cash - cash

    return jsonify({
        "total": total,
        "current": {"stock": stock, "coin": coin, "cash": cash},
        "current_pct": {
            "stock": stock / total * 100,
            "coin": coin / total * 100,
            "cash": cash / total * 100
        },
        "target": {"stock": target_stock, "coin": target_coin, "cash": target_cash},
        "target_pct": {"stock": 58.8, "coin": 39.2, "cash": 2.0},
        "diff": {"stock": diff_stock, "coin": diff_coin, "cash": diff_cash},
        "action": {
            "stock": f"+{diff_stock:,.0f}원 매수" if diff_stock > 0 else f"{diff_stock:,.0f}원 매도/출금",
            "coin": f"+{diff_coin:,.0f}원 입금" if diff_coin > 0 else f"{diff_coin:,.0f}원 출금",
            "cash": f"+{diff_cash:,.0f}원 확보" if diff_cash > 0 else f"{diff_cash:,.0f}원 투자로",
        }
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
