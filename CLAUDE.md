# Cap Defend 프로젝트 규칙

## 전략 정의 원칙

### 전략은 이름이 아니라 구현이다

- `V22` 같은 버전명보다 실제 구현이 우선이다.
- 아래 중 하나라도 다르면 같은 전략으로 취급하면 안 된다:
  - 시그널 시점
  - 체결 시점
  - 앵커일
  - 카나리/헬스/선정/비중 규칙
  - 상태파일(`trade_state.json`, `signal_state.json`) 사용 방식
  - 거래비용, 슬리피지, 현금버퍼, 최소주문 처리
- docstring, 로그 배너, HTML 문구, 클래스명, 매뉴얼의 버전 표기가 stale일 수 있다.
- 버전 표기보다 실제 파라미터와 실행 순서를 기준으로 판단한다.

### Single Source of Truth

- 코인 전략 변경 시 최소 동기화 대상 (V24):
  - `trade/coin_live_engine.py` (앙상블 엔진)
  - `trade/executor_coin.py` (실매매 executor)
  - `strategies/cap_defend/unified_backtest.py` (V24 spot/fut BT 엔진, asset_type='spot'; 호출 `trade/v24_shadow_today.py`)
  - `strategies/cap_defend/recommend.py`
  - `strategies/cap_defend/recommend_personal.py`
  - `trade/ops/check_params_drift.py` (CANONICAL 표 — 안 고치면 매일 09:15 에 params drift 경고가 뜬다)
  - `OPERATION_MANUAL.md`
  - `CLAUDE.md`
  - 상태파일: `trade_state.json`
- 주식 전략 변경 시 최소 동기화 대상:
  - `trade/executor_stock.py`
  - `strategies/cap_defend/recommend.py`
  - `strategies/cap_defend/recommend_personal.py`
  - `signal_state.json` / `kis_trade_state.json` 사용 규칙
  - `trade/ops/check_params_drift.py` (CANONICAL 표 — 안 고치면 매일 09:15 에 params drift 경고가 뜬다)
  - `OPERATION_MANUAL.md`
  - `CLAUDE.md`
- 선물 전략 변경 시 최소 동기화 대상 (V25):
  - `strategies/cap_defend/futures_live_config.py`
  - `strategies/cap_defend/backtest_futures_v25.py` (V25 BT 엔진, CROSS + 동적 L)
  - `strategies/cap_defend/futures_ensemble_engine.py`
  - `strategies/cap_defend/backtest_futures_full.py`
  - `trade/auto_trade_binance.py`
  - `trade/ops/check_params_drift.py` (CANONICAL 표 — 안 고치면 매일 09:15 에 params drift 경고가 뜬다)
  - `strategies/cap_defend/recommend_personal.py`
  - `OPERATION_MANUAL.md`
  - `CLAUDE.md`
  - 상태파일: `binance_state.json`
- 세 자산 공통 — 공개 서빙 페이지 `strategies/cap_defend/strategy.html` 을 같이 고친다.
  서버 8080 으로 외부에 열려 있고 `strategies/cap_defend/strategy_guide.html` 이 그 페이지로
  안내한다. 손으로 쓴 정적 HTML 이라 전략을 바꿔도 저절로 안 따라온다 — 2026-11-03 에
  서버본이 V15·V17 이고 집 사본이 V20 인 채 공개되고 있던 것이 그 결과다.
  `tests/test_public_strategy_page.py` 가 정본 수치와 대조한다.
- 앵커일, 버퍼, 상태키, 모니터 기준통화가 다르면 "같은 전략"이라고 쓰지 않는다.
- 현행 전략의 앵커는 전부 봉 단위 스냅(snap_interval_bars)이다. `1/10/19`·`1/11/21` 같은 달력 앵커 표기는
  `legacy/` 와 `research/` 의 옛 스크립트에만 남아 있다 — 현행 스펙 근거로 인용하지 않는다.

## 코인 현물 전략 규칙 (V24, 재정의 2026-04-30)

V24 = 모든 자산 1D 단일 + drift trigger. 4h 멤버 제거, cron 1일 1회로 단순화.

### 코인 현물 V24

- D_SMA42 단일 (ENSEMBLE_WEIGHTS = {'D_SMA42': 1.0})
- snap_interval_bars=217, n_snapshots=7 (217 = 7 × 31, prime stagger=31)
- canary_hyst=0.015, universe_size=3, cap=1/3, health=mom2vol (vol_cap 5%, vol_lookback 90d)
- drift_threshold=0.10 (자본금 기준 half-turnover)
- drift 발화 시 refill v2 (라이브 `_apply_refill_v2_to_state`): mom2 음수(ms<0&ml<0) 코인 → fresh healthy 교체. BT 정합 = `unified_backtest.py` DRIFT_HEALTH_MODE='refill' (v24_shadow_today.py 가 설정). 검증(2026-06-06, strategies/cap_defend/research/bt_spot_refill_vs_anchor.py): drift=0.10 에서 refill ≡ anchor-only (5.4yr 종목교체 0일, CAGR/MDD/Cal 동일) — 발화일 보유코인이 항상 모멘텀 양수. 즉 현물 종목교체는 사실상 앵커(217)에서만. refill 은 미래 모멘텀급락+drift 동시 발생 대비 dormant 방어.
- 전환 후 재평가 post_flip_delay=5 (2026-10-18 도입). 카나리가 켜진 봉을 0 으로 세어 다섯 봉이
  지난 첫 회차에 전 스냅샷을 한 번 다시 고른다. 전환 봉에 헬스 통과 코인이 0 이면 전 스냅샷이
  현금으로 채워져 다음 스태거 자리까지 슬리브가 잠기는데(최장 31일), 드리프트는 현금 100%→현금
  100% 라 반회전율이 0 이어서 못 깨운다. 채택 BT(unified_backtest.post_flip_delay)에는 원래
  있었고 라이브에만 없었다. 전환 분기와 배타이고 앵커보다 앞이며, 앵커 위상(bar_counter)은
  건드리지 않는다. 중간에 카나리가 꺼지면 예약이 사라지고 다시 켜지면 0 부터 센다. 자료가 밀린
  회차(freshness 미달)에서는 예약을 소비하지 않는다. 발화 봉에는 드리프트·리필을 겹쳐 돌리지
  않는다. 끄는 법은 `post_flip_delay=0` 하나다 — 그러면 새 예약·발화만 멈추고 이미 체결된
  보유와 갱신된 스냅샷·앵커 위상은 그대로 둔다.
- 전략 가드 없음. Upbit warning/delisting 코인은 universe 에서 즉시 제외.
- 데이터 가드 하나 (2026-09-30, 토론 run-20260930T002529Z): 시총 목록은 마지막 유효 조회로부터
  `MARKET_META_MAX_AGE_H`=36시간까지만 쓴다(선물과 같은 값). 만료되면 일반 매매를 멈추고 경보한다.
  고정 목록 fallback 은 제거했다. 예외 하나 — BTC 완료봉으로 카나리 OFF 가 독립 확인되면 청산만
  허용한다(`EngineResult.liquidation_only`). 조회 실패를 빈 유니버스나 현금 100% 목표로 표현하지
  않는다 — 그건 전량청산 지시로 읽힌다. 구현은 `coin_live_engine.fetch_coingecko_top` /
  `_independent_canary` / `_market_meta_blocked`, 검증은 `trade/test_spot_market_meta_age.py`.
- TX: 0.4% 편도 (BT), 실매매는 Upbit 수수료. 채택 호출부 `trade/v24_shadow_today.py` 가
  `tx_cost=0.004` 를 넘기고 아래 "거래비용" 절의 코인 0.4% 와 같은 값이다. 엔진 기본값
  (`unified_backtest.py` 의 0.0004)은 호출부가 항상 덮어쓰므로 인용하지 않는다.
- 단독 sleeve (BT 6.1yr, 2020-10-01~2026-11-01, 라이브 체결규칙 정합, 앵커 7곳 평균):
  CAGR +51.6%, MDD -30.7%, Cal 1.69, Sharpe 1.54. 앵커 흔들림은 칼마 1.48~1.86 이라
  단일 앵커 수치를 인용하지 않는다(2026-11-02 실측, 커밋 5772d27).
  · 옛 표기 "Cal 4.35 / CAGR +77.6% / MDD -17.8% (5.8yr)" 는 2026-09-22 유니버스 결함 수정
    이전 기준이다. 그날 새 기준선(현물 칼마 2.17)을 정본으로 삼기로 했는데 문서 세 곳이
    안 따라왔다. 심볼표를 고정 40종에서 폴더 조회로 바꾼 것이 하락의 거의 전부다(history 그 항목).
  · 옛 표기 "Cal 4.63 / CAGR +82% (5.4yr)" 는 BT 에만 있던 5% 체결 밴드로 잰 값이라 stale.
    라이브(executor_coin)에는 상대 밴드가 없고 5,000원 절대 최소주문만 있어 BT 밴드를 0 으로 정합했다
    (2026-08-25, ai-debate run-20260825T071922Z). 절대 문턱은 슬리브 규모 대비 무의미함을 확인
    (research/bt_spot_min_order.py — 100만원 계좌 가정에서도 5.8년 자산곡선 최대괴리 0.2%).

### 실행 파라미터

- Executor: `trade/executor_coin.py` (cur_w 자본금 비중 산출 → engine 주입)
- Engine: `trade/coin_live_engine.py` (SCHEMA_VERSION='V24', drift_fire 평가)
- State: `trade_state.json` — `members/last_target_snapshot/rebalancing_needed/schema_version`
- Cron: `5 9 * * *` (선물과 동기, D봉 닫힘 직후 1일 1회)
- 알림: 리밸런싱 시점만 텔레그램.

### drift trigger

- half_turnover(cur_w, tgt_w) = sum(|tgt - cur|) / 2
- need_rebal = is_daily_bar AND (snap_fire OR (canary_on AND ht >= threshold))
- cur_w spot: Upbit 잔고 → KRW 환산 비중 (Cash 키 = 'Cash')

## 주식 전략 규칙 (V25, 도입 2026-05-29)

### 구성

- Universe: R6 = SPY, QQQ, VEA, EEM, GLD, VNQ (2026-12-04 PDBC 제외)
- Defense: IEF, BIL, GLD (2026-12-04 BNDX·PDBC 제외)
- 2026-12-04 종목군 변경: PDBC 는 연말 몰아주기 분배(2026-12-03 가격의 약 25%)가 가짜 드리프트와 종합과세를 만들어
  공격·방어에서 뺐다(운영자 10440). 방어는 2006·2008-09·2017 시작 창 순위합에서 BIL·IEF·GLD 가 두 판 평균
  상위(108개 중 5위, 기준선 BIL·GLD 25위)라 정했다(research/bt_stock_gfc_*.py, bt_stock_rate_regime.py).
  공격 7번째 칸 후보 18종·부동산 9종도 재 봤지만 지금 6종을 꾸준히 이기는 것이 없었다(bt_stock_off_slot*.py,
  bt_stock_reit_slot.py). 종목 적격 기준: 2017 이후 한 번 분배 3% 이하, ETN·K-1 조합형 제외.
  유니버스에서 빠진 종목을 든 스냅샷은 `executor_stock.refill_retired_snaps` 가 그날 신호로 다시 채운다(앵커 시간표 유지).
  채택 BT 모듈(bt_stock_coin_v3)은 옛 7종 상수를 들고 있다 — 신호 대조(signal_parity_daily)는 정본 표의 종목을 그 모듈에 넣어 돈다.
- EEM canary SMA200 + 0.5% hysteresis
- 선정: Z-score (Mom + Sharpe126) 랭킹 → 3-mom (30/72/230) 필터 → cap=1/3+Cash
  · Z-rank Mom = 가중 0.5×ret63 + 0.3×ret126 + 0.2×ret252 (채택 BT bt_stock_coin_v3.precompute 정의). 2026-06-06 정정: 라이브 calc_weighted_mom 이 순수252(V15 잔재)였어 채택BT와 종목선정 16.8% 어긋남 → 가중으로 수정, replay-diff 100% 정합. 함수명 믿지 말고 구현 확인.
- multi-snap n=3 stag=23 int=69 (prime stagger 23 그대로 유지)
- drift threshold 0.05 (V24 0.10 에서 강화)
- 종목 교체 = 앵커일(69일) OR drift 5pp 발화일 (V25 주식 한정, 2026-06-06). drift 발화 시 그날 fresh selection(Z-score 랭킹→3-mom 필터→top3 cap)으로 snap picks 리필 후 merge→체결. last_rebal_date 보존(앵커 cadence 유지). 채택 BT(bt_stock_mom3) 정합. executor 플래그 STOCK_DRIFT_REFILL=True (False 면 anchor-only 복귀). V24 코인/선물의 "앵커일에만 교체" 원칙과 구분.
- 가드 없음. EEM canary + 3-mom 필터 + 분산 = 유일 방어
- V25 를 한 명령으로 재현하는 백테스트 진입점은 없다. `run_current_stock_backtest.py` 는
  `CURRENT_V17` 설정으로 돌고 화면에도 V17 로 찍는다(2017~ 칼마 0.88) — 현행 성과로 인용하지
  않는다. 쓰는 엔진 `stock_engine.py` 의 `SP` 에 3-mom 필터·트랜치(69/23)·drift·cap 비중이
  없어서 값만 바꿔서는 안 된다. 라이브 신호는 `stock_strategy_v25.py` 순수함수가 정본이고,
  채택 근거 계산은 `research/bt_stock_mom3.py` 그리드에 있다.
  러너를 만드는 것은 2026-11-03 토론(run-20261103T053845Z)에서 보류했다 — 재개 조건은
  주식 재측정·회귀검증·단독 성과표 산출이 실제로 필요해질 때이고, 그때는 검증된 채택 계산을
  감싸는 얇은 단일 설정 러너로 만든다(SP 확장·새 엔진은 안 쓴다).
- 5.4yr BT (window rank-sum 1518 × 11 anchors): C 안 (multi+mom cap+Cash) avg_rank 1.246 vs B (현행) 2.471

### 통일 아키텍처 (V25 도입)

- 전략 모듈: `strategies/cap_defend/stock_strategy_v25.py` (순수 함수)
  · compute_offense / compute_defense / eem_canary / compute_strategy
- executor_stock.py 가 23:35 KST cron 에서 직접 전략 계산 (signal_state.json 의존 제거, fallback 으로만 유지)
- recommend / recommend_personal 은 같은 모듈을 호출해 Daily Report 표시 (single source of truth)
- 신호 fallback: signal_state.json V25 + 24h freshness 검증 통과 시만 사용. V24 fallback 은 첫 3 영업일 금지.

### 가드 (V25 도입 시)

- 가격 기준일 hard check: 모든 ticker last_date 일치 안 하면 SKIP
- yfinance T-1 확정 종가만 사용 (max_close_date = KST 어제, 장중 partial row 차단)
- Cold-start SKIP: prev_risk_on + canary_risk_on 둘 다 None + EEM 결측 → SKIP
- EEM 결측 시 risk_on 자동 변경 안 함 (prev_risk_on 유지)
- prev_risk_on=False 명시 보존 (or 연산 대신 None check)

### V24 → V25 마이그레이션 (2026-05-29)

- 주식 sleeve: Z-score Top3 EW → Z-score 랭킹 + 3-mom 필터 + cap=1/3+Cash
- universe: R7B (EWJ) → R7 (VNQ) — BT 와 일치
- drift threshold 0.10 → 0.05
- 코드 변경:
  · `strategies/cap_defend/stock_strategy_v25.py` (신설 — 순수 전략 함수)
  · `trade/executor_stock.py` (_fetch_strategy_prices + _compute_signal_v25 + 가드 5종)
  · `strategies/cap_defend/recommend.py` (모듈 호출)
  · `strategies/cap_defend/recommend_personal.py` (모듈 호출 + universe R7 통일)
- 채택 근거: window rank-sum 5 게이트 통과 (thr/window/plateau/cost stress 5x/multi-anchor)
- AI 토론 조건부 GO: critical 4건 수정 (prev_risk_on, T-1 date, EEM 결측, signal freshness) 모두 적용

## 선물 전략 규칙 (V25, 도입 2026-05-28)

### 구성

- Sleeve: D_SMA42 단일 (V24 와 동일) — snap_interval_bars=95, n_snapshots=5, drift_threshold=0.015
- canary_hyst=0.015, universe_size=3, cap=1/3, health_mode=mom2vol
- 동적 per-coin L (V25 신규): 각 코인 L = min(BTC_cap, K2_per_coin)
  · BTC cap: BTC/SMA42 ratio > 1.05 → L4, > 1.015 → L3, else L2
  · K2 per-coin: close/SMA7 ratio > 1.075 → L4, > 1.025 → L3, else L2
- 마진모드: CROSS (V24 ISOLATED → V25 CROSS)
- 단독 sleeve BT (backtest_futures_v25.py, 5.6yr, tx 0.0006): CAGR 312%, MDD -38.3%, Cal 8.12 (V24 4.05 대비 +4.07)
- alloc 60/20/20 + T1 25pp + T3U 20% (원화 기준): Cal 3.95 / MDD -20.6% / CAGR 81.0% / Sharpe 1.76 (5.8yr, 송금 지연 5영업일). 아래 "자산배분" 절이 정본

### 실행 파라미터 (V25)

- 레버리지: 동적 (Lmin=2, Lmid=3, Lmax=4). per-coin min(BTC_cap, K2)
- 스탑: 없음 (STOP_PCT=0)
- 캐시 가드: 없음 (STOP_GATE_CASH_THRESHOLD=0)
- 가드 없음 — 분산 + per-coin L 다이내믹이 유일 방어
- 거래비용: 0.04% (바이낸스 maker)
- 유지증거금: BTC/ETH 0.4%, 알트 0.5~0.65% (실 tier 기준, BT 0.4% 보수적)
- 마진모드: CROSSED (auto_trade_binance.py MARGIN_TYPE = 'CROSSED')
- 4h fetch 제거, 1d 1회 cron (`5 9 * * *`)
- 디버그 로그: DEBUG_LEVERAGE=True, DEBUG_MARGIN=True
- 체결 밴드: DELTA_THRESHOLD=0.05 (명목 편차 ±5%). 채택 BT `_execute_rebalance` 수량 ±5% 와 정합(2026-08-25).
  매도·매수 게이트와 needs_rebalance(완료 판정) 세 곳을 함께 지배한다. 목표비중 0 전량청산·미보유 신규진입·
  카나리 OFF 청산·레버리지/마진 변경은 밴드를 타지 않는다. 주문 실패 시엔 밴드와 무관하게 rebalancing_needed 유지.
- cash buffer: 1% (CASH_BUFFER). 값은 `binance_state.json` 의 `fut_cash_buffer` 로 읽고,
  코드 기본값(`CASH_BUFFER_DEFAULT`)도 같은 1% 다.
- 코인당 상한 cap=1/3 은 선정 경로만이 아니라 리필 경로에도 건다 (2026-10-02). 스냅샷 안에
  저장되는 목표 비중에 적용하고, 채울 후보가 빈 자리 수보다 적어 못 나눈 몫은 현금에 남긴다.
  코인당 받는 몫 = `min(replaced/후보수, max(0, cap - 그 코인의 기존 비중))`. 풀·정렬·BTC 취급·
  선발 수·리필 발화 조건은 안 바꾼다. 이미 상한을 넘겨 저장된 비중은 소급해서 안 줄인다
  (다음 정규 갱신까지 유지). 구현 `trade/auto_trade_binance.py` apply_refill_v2_fut 와
  `strategies/cap_defend/backtest_futures_v25.py` 리필 블록, 시험 `trade/test_fut_refill_cap.py`.

### V24 → V25 마이그레이션 (2026-05-28)

- 선물 sleeve: D_SMA42 + L3 ISO → D_SMA42 + 동적 L4 max + CROSS
- 코인 spot / 주식 sleeve: V24 유지 (변경 없음)
- 자산배분: 2026-11-01 에 60/25/15 → 60/20/20 (T1 25pp). 아래 "자산배분" 절이 정본.
- 코드 변경:
  · `strategies/cap_defend/futures_live_config.py` (LEVERAGE_MIN/MID/MAX, K2_*, BTC_CAP_*, MARGIN_TYPE)
  · `trade/auto_trade_binance.py` (LEVERAGE_FLOOR/MID/CEILING=2/3/4, SCHEMA_VERSION='V25', _calc_btc_cap_lev/_calc_percoin_k2_lev, set_margin_type 기본 CROSSED)
  · `strategies/cap_defend/backtest_futures_v25.py` (신규 — CROSS 청산 모델 + build_K2_signal 헬퍼)
  · `strategies/cap_defend/recommend_personal.py` (STRATEGY_VERSION='V25', 선물 sleeve 설명)
- 채택 근거: K2 (SMA=7 h=2.5%) plateau center 검증 (25 cfg window rank-sum 1위). J (mom-based) Cal 7.45 대비 K2 8.12 + MDD 7pp 개선.

### 스냅·스태거 서로소 설계 (V24 이후 유지)

- 스냅 개수는 자산군끼리 서로소: spot n=7, fut n=5, stock n=3 (gcd=1).
- 스태거는 서로 다른 소수: stock=23, spot=31, fut=19.
- 목적은 하나다 — 세 자산이 같은 날 동시에 종목을 갈아타지 않게 한다. 파라미터를 바꿀 때
  이 성질을 깨지 않는지 먼저 확인한다.
- cron 은 전 자산 1일 1회(`5 9 * * *`), 주식만 23:35 평일.
- V22→V24 전환 절차와 마이그레이션 스크립트는 2026-04-30 에 끝났고 삭제했다(git 이력 참조).

### 자산배분 (2026-11-01 갱신 — per-sleeve buffer + 수동 송금)

- 주식 계좌 60% / 업비트 20% / 바이낸스 20% (각 sleeve 계좌 내부에 cash buffer 포함)
  - 정본: 라이브 코드 STOCK_RATIO/COIN_RATIO/FUTURES_RATIO = 0.60/0.20/0.20 (recommend.py, recommend_personal.py)
  - 2026-11-01 합동 격자(6,656칸)에서 수익 1위로 60/25/15 → 60/20/20 확정. 조건은 T1 25pp · T3U 20%.
    비중과 문턱은 한 짝이다 — 비중만 옮기고 T1 을 20pp 로 두면 Cal 3.70 으로 옛 60/25/15(3.87)보다 나쁘다.
  - 성과 정본은 원화 기준이다 (2026-11-03, 커밋 6268fa9, history #156):
    Cal 3.95 / CAGR 81.0% / MDD -20.6% / Sharpe 1.76 / 송금 2.62회per년 (5.8yr, 송금 지연 5영업일,
    앵커 7곳 평균, 거래비용 기본). 같은 자재의 달러 기준은 3.82 / 72.4% / -19.1% / 1.63 / 2.05 다.
    운영자 자산이 원화 기준이라 원화 쪽을 인용한다.
  - 옛 표기 "Cal 4.07 / CAGR 76.4% / MDD -18.8% / Sharpe 1.84" 는 10-31 격자 당시 곡선이라 stale.
    지금 엔진으로 다시 만든 곡선은 달러 기준으로도 3.82 다 — 10-18 체결층 정합(cf766bd·163e382)과
    11-02 전략 가드 기본값(7de5788)이 그 격자 뒤에 들어갔다. 통화 때문이 아니라 엔진 때문에 내려간 것이다.
  - 원화 환산식: 전일 현금비중 c 에서 코인 부분만 환율·김프를 받는다 —
    (1-c)·[(1+r/(1-c))·(1+환율증감)·(1+김프증감)-1]. 주식 현금 7%는 달러(환율만), 현물 현금 1%는
    원화(환산 없음), 선물 현금 1%는 테더(테더 김프까지). 재현은
    `strategies/cap_defend/research/krw_ledger_*.py` 넷.
  - 문턱 25pp/20% 는 원화로 다시 재도 유지다 — 통화 4단계 × 문턱 9 × 앵커 7 × 비용 2벌에서
    사전등록 다섯 관문을 두 벌 다 통과한 후보가 0 건이었다. 사전등록은 `krw_ledger_prereg.md`.
  - stock 실투자 = 60 × 0.93 = 55.8% of total (7% 계좌 내 cash buffer 제외)
  - total cash ≈ 4.6% of total (60×0.07 + 20×0.01 + 20×0.01)
- Per-sleeve cash buffer (V24 B 안):
  - stock 계좌 (KIS): 7% cash (계좌 내부 cash buffer, 송금 즉시 활용)
  - spot 계좌 (Upbit): 1% KRW
  - fut 계좌 (Binance): 1% USDT
  - 총 cash ≈ 5% of total
  - 버퍼 값은 슬리브마다 자기 상태파일에서만 읽는다. stock=`kis_trade_state.json` 의
    `stock_cash_buffer`, spot=`trade_state.json` 의 `spot_cash_buffer`,
    fut=`binance_state.json` 의 `fut_cash_buffer`. 세 키를 한 파일에 모아두면 자기 파일이 아닌
    슬리브는 그 값을 못 보고 코드 기본값으로 돈다 — 2026-05-26 마이그레이션이 셋을
    `trade_state.json` 에만 써서 선물이 2026-09-06 까지 2% 로 돌았다(2026-09-06 1% 로 교정).
- 리밸 트리거 (OR 조합):
  - T1: half_turnover (sum|cur_w - tgt_w|/2) ≥ 25pp
  - T3U_can: max((tgt - cur_w)/tgt) ≥ 20% AND 해당 sleeve canary ON
    - stock sleeve canary = EEM Risk-On (live: SMA200 hyst 0.5% dead-zone — V25 정합)
    - spot sleeve canary = BTC > SMA42*(1+1.5%)
    - fut sleeve canary = binance_state.json strat.canary_on
- 자산배분 자동 rebal 폐지 (B 안 핵심):
  - alloc_transit phantom buffer 시스템 (cap_ratio 자동 적용) 영구 비활성화
  - 트리거 ON 시 텔레그램 알림만 (송금 제안 메시지 + 수동 권장)
  - 사용자가 직접 KIS ↔ Upbit/Binance 송금 수행
  - 각 sleeve executor 는 자기 계좌 내부에서만 자동매매 (sleeve 내부 신호 — V24 stock SP / spot D_SMA42 / fut D_SMA42)
- 알림 rate-limit: 같은 reason 24h 내 1회만 전송
- 폐지된 시스템 (자료 보존):
  - alloc_transit phantom buffer 옵션 D (2026-05-23~2026-05-26)
  - 자동 cap_ratio + cap_defend 매도 트리거
- BT 결과 (5.13yr, V24 sleeve, 알림 시점 100% 송금 가정):
  - alloc 60/20/15 + buffer (6/1/1): CAGR 71.2%, Cal 3.88, MDD -18.4%, 누적 14.99x, fire 16
  - 라이브 트리거는 T1 ht>=25pp OR T3U_can 20% 다. 정본은 recommend_personal.py 의
    REBAL_HT_THRESHOLD=0.25 과 REBAL_T3U_REL=0.20 이고, 위 "리밸 트리거" 절과 같은 값이다.
    (이 자리에 2026-05-23 채택분 T1=13 이 남아 있었다. 2026-10-16 에 코드와 대조해 지웠다.)
  - 트리거 변경 (T3U=25 state) Cal +0.04 향상은 라이브 안정성 손해로 미채택

## 백테스트 필수 규칙

### Look-Ahead Bias 금지

- **시그널: t-1일 종가 기준, 체결: t일 가격**. 반드시 분리한다.
- 실매매: 09:20에 전일 종가 판단 후 당일 매매.
- 코인: `sig_date = prev_date` (`prev_date is None`일 때만 첫날 예외).
- 주식: `sig_date = prev_trading_date`.
- 카나리, 헬스, 선정 모두 같은 `sig_date`를 써야 한다.
- 모니터는 예외적으로 장중 현재가를 보되, 비교 기준은 반드시 "저장된 전일 완료봉"과 "저장된 SMA"여야 한다.
- `iloc[-1]`이 진행 중 봉일 수 있는 곳에서는 전일 기준이면 `iloc[-2]`를 명시한다.

### 일간 리밸런싱

- 코인/주식 모두 **매일** 루프를 돈다. 월간 전략이라도 월 1회만 돌리면 안 된다.
- 카나리, pending 복구는 매일 체크한다.
- 종목 교체(snapshot)는 앵커일에만 한다. (예외: V25 주식 sleeve 는 drift 5pp 발화일에도 fresh selection 으로 교체 — 위 "주식 전략 규칙 V25" 참조. 코인/선물 V24 는 앵커일에만.)
- 월간 리밸런싱의 의미는 "매일 상태를 점검하되, 종목 교체는 앵커일(+V25 주식은 drift 발화일)에만"이다.
- 앵커일은 전략 파라미터다. 변경 시 백테스트, 실매매, 히스토리 생성, 매뉴얼, HTML 문구를 동시에 수정한다.

### 엔진 선택

- **코인: 구 엔진(3-snapshot 합성)** 기준을 유지한다.
- V15 독립 트랜치 엔진은 실매매와 불일치하므로 사용 금지.
- 3-snapshot은 독립 포트폴리오 3개를 따로 체결하는 것이 아니라, 비중을 합산(merge)해 단일 포트폴리오로 리밸런싱한다.
- 이벤트 처리 순서도 전략 일부다. 순서를 바꾸면 다른 전략이다.
- 코인 기본 순서는 다음과 같이 유지한다:
  - crash/cooldown
  - canary flip
  - DD/헬스 제거
  - PFD/앵커 갱신
  - drift/재진입
  - execute_rebalance

### 파라미터 키와 기본값

- 코인 엔진(`coin_engine.py`)이 인식하는 키만 사용한다.
- 카나리: `K1`, `K8` 등.
- 헬스: `H1`, `HK` 등.
- 선정: `baseline`, `S1`~`S10`.
- 비중: `baseline`, `WC`, `W1`, `W2`.
- 리스크: `G5`.
- `selection='mcap'`, `weighting='ew'` 같은 비표준 키는 엔진 fallback을 일으켜 의도와 다른 결과가 나온다.
- `B()` 기본값은 중립이 아니다.
- `B()` 기본값 함정:
  - `sma_period=150`
  - `canary_band=0`
  - `health_sma=2`
  - `health_mom_short=21`
- V14+ 계열은 필요한 값을 모두 명시적으로 덮어쓴다.
- 주식 `SP()`도 마찬가지다. `canary_assets`, `select`, `weight`, `sharpe_lookback`, `crash`, `crash_thresh`, `crash_cool`은 핵심값을 항상 명시한다.
- 파라미터를 바꾼 뒤에는 실제 `Params/SP` 객체에 어떤 값이 들어갔는지 확인한다.

### 현금 키 규칙

- 백테스트/엔진 계열 코드는 현금 키로 주로 `CASH`를 쓴다.
- 실매매/리포트 계열 코드는 현금 키로 주로 `Cash`를 쓴다.
- 딕셔너리 비교, merge, 동기화 코드에서는 `Cash`와 `CASH`를 혼동하지 않는다.
- 백테스트 코드를 실매매 쪽으로 옮길 때 가장 먼저 현금 키를 확인한다.

### 거래비용

- 코인: 0.4% 편도 기준 유지.
- 주식: 0.1% 편도 기준 유지.
- 거래비용을 바꾸면 성과표만이 아니라 턴오버 해석도 같이 바뀐다.
- 실매매 최소주문, 분할매매, 슬리피지 제약이 백테스트와 크게 다르면 성과를 직접 비교하지 않는다.

### 상태/캐시/기준통화

- `trade_state.json`, `signal_state.json`은 단순 캐시가 아니라 전략 상태다.
- hysteresis dead zone에서는 이전 상태(`coin_risk_on`)를 반드시 참조한다.
- `recommend_personal.py`는 단순 리포트가 아니라 `signal_state.json`과 `trade_state.json`을 갱신하는 stateful 코드다.
- 상태파일 삭제는 단순 초기화가 아니다.
- 상태파일이 없으면 다음과 같은 동작 변화가 생긴다:
  - hysteresis dead zone fallback
  - 첫 실행 시 전 트랜치를 현재 신호로 초기화
  - flip/PFD 문맥 손실
- 상태파일 저장은 항상 원자적 저장(`tmp` + `os.replace`)으로 한다.
- HOLD일에도 monitor 캐시는 갱신해야 한다. stale cache를 남기면 monitor가 잘못 동작한다.
- 모니터 카나리/crash 비교는 USD 기준을 유지한다.
- `coin_peaks` 같은 장기 캐시는 stale 오발동 위험이 크므로 전략 로직에 쓰지 않는다.
- 긴급청산 후에는 `pending_trades`, `tranches`, `coin_risk_on` 캐시를 함께 정리한다.

### 데이터 정합성

- 마지막 데이터 날짜가 목표 날짜와 맞지 않는 자산은 제외한다.
- 코인 Yahoo 종가와 Upbit KRW 종가가 심하게 어긋나면 해당 자산을 제외한다.
- 주식은 가급적 adjusted close 기준을 유지한다.
- `get_price()`의 `ffill`은 편의 기능이지 공짜 체결이 아니다. 비거래/누락 데이터 구간에서 체결 해석을 조심한다.
- 백테스트, 리포트, 모니터가 서로 다른 기준통화나 다른 가격 소스를 쓰면 결과 해석을 분리한다.

### 과적합 방지

- 10-anchor 평균 사용: 코인 `(1,10,19)`~`(10,19,28)`.
- 평균만 보지 말고 anchor 간 분산도 본다.
- `sigma(Sharpe)`는 낮을수록 좋다. 기존 경험상 0.1 이하를 robust 후보로 본다.
- 파라미터 인접값에서 성과가 유사해야 한다.
- 단일 기간 최적이 아니라 다기간(`2018~`, `2019~`, `2021~`) 일관성을 확인한다.
- 성과 개선이 turnover/비용 증가로 설명되면 채택하지 않는다.

## 실매매 운영 규칙

### 주문/리밸런싱

- 매매 전 미체결 주문을 먼저 정리하고 잔고를 본다.
- 리밸런싱은 **매도 먼저, 매수 나중** 순서를 유지한다.
- 최소주문 금액 미만은 강제로 맞추지 않는다.
- 부분 미체결은 `pending_trades`에 저장하고 monitor가 복구한다.
- `--force`는 강제 재실행이지, 앵커를 소모하는 이벤트가 아니다.
- `target_amount`와 `cash_buffer`는 배분 규모를 바꾸는 값이지, 신호 로직을 바꾸는 값이 아니다.

### 모니터 주의사항

- `auto_trade --monitor`의 중복 방지는 `run_trade.sh`의 flock이 담당한다.
- 모니터 내부에 별도 flock을 넣으면 자기 차단이 발생하므로 금지.
- monitor는 긴급 탈출 + pending 복구용이다. 월간 리밸런싱 엔진을 복제하지 않는다.
- cash buffer 변경은 `trade_state['buffer_changed']`로 기록하고, 다음 `--trade` 실행에서 처리한다.
- monitor는 buffer 변경만으로 매매하지 않는다.

## 기본 테스트 명령 (2026-08-31)

```
cd /home/gmoh/mon/251229 && bash run_tests.sh
```

- 코드 변경의 완료·통과·정상 선언은 실제 결과물 확인 + 이 명령 한 번의 전체 출력으로 한다.
  한 번의 실행이 파일 여러 개를 돌려도 테스트 결과 한 개로 본다.
- 대상은 `tests/test_*.py` 와 `trade/test_*.py`. 새 테스트는 같은 이름 규칙으로 두면 자동 포함된다.
- `tests/smoke_v25_leverage_down.py` 는 실계좌에 주문을 낸다. 이름 규칙(`test_` 접두)에서 빠져 있어
  이 명령으로는 실행되지 않는다. 손으로도 실행 금지.
- 이 명령 밖에서 별도 명령·목록·실행기로 도는 비교·기준선·특성·변이 검사는 새로 만들지도, 기존 것을
  판정 근거로 꺼내지도 않는다(운영자 지시 2026-08-31, dotfiles CLAUDE.md c7c0b9b).
- 백테스트 연구 스크립트(`strategies/cap_defend/research/*.py`)는 테스트가 아니라 실험이다.
  이 명령에 넣지 않는다.

## 코드 수정 시 규칙

### recommend는 항상 두 개 수정

- `strategies/cap_defend/recommend.py`와 `strategies/cap_defend/recommend_personal.py`를 동시에 본다.
- UI 문구만 같은 것이 아니라, 신호 계산식, 표시 컬럼, 설명 문구, 버퍼 반영 여부까지 같이 점검한다.

### 상태 스키마 변경 시

- `trade_state.json` 키를 추가/변경하면 아래를 함께 점검한다:
  - `trade/executor_coin.py`
  - `strategies/cap_defend/recommend_personal.py`
  - `trade/api_server.py`
  - 운영 매뉴얼
- 핵심 상태키 예시:
  - `coin_risk_on`
  - `tranches`
  - `last_flip_date`
  - `pfd_done`
  - `pending_trades`
  - `cash_buffer`
  - `buffer_changed`
  - `btc_sma60_usd`
  - `btc_prev_close_usd`
- 가능한 한 하위호환 fallback을 남긴다.

### 서버 배포 순서

1. 로컬 수정 + 테스트
2. `scp`로 서버 배포
3. 서버에서 실행 확인
4. API 서버 변경 시 재시작
5. git commit + push

### 서버 파일 매핑

운영 매핑·cron·헬스체크·복구 절차는 `SERVER_OPS.md` 참조 (단일 source of truth).
요약:

- `strategies/cap_defend/recommend.py` → `~/recommend.py`
- `strategies/cap_defend/recommend_personal.py` → `~/recommend_personal.py`
- `trade/executor_coin.py` → `~/executor_coin.py`
- `trade/executor_stock.py` → `~/executor_stock.py`
- `strategies/cap_defend/stock_strategy_v25.py` → `~/stock_strategy_v25.py`
- `trade/ops/check_params_drift.py` → `~/check_params_drift.py`
- `trade/auto_trade_binance.py` → `~/auto_trade_binance.py`
- `trade/coin_live_engine.py` → `~/coin_live_engine.py`
- `trade/ops/serve.py` → `~/serve.py`
- `trade/ops/trade_api_server.py` → `~/trade_api_server.py`
- `trade/ops/cash_flow_ledger.py` → `~/cash_flow_ledger.py` (입출금 장부. 개인 리포트가 부르고 assets.db cash_flows 표에 쓴다. 매매 경로 아님)
- `trade/ops/watchdog_serve.sh` → `~/watchdog_serve.sh`
- `trade/ops/run_executor.sh` → `~/run_executor.sh`
- `trade/ops/run_recommend.sh` → `~/run_recommend.sh`
- `trade/ops/parity_watch.py` → `~/parity_watch.py` (집 감시의 침묵을 서버에서 잡는다. 매매 경로 아님)
- `trade/ops/server_alert_log.py` → `~/server_alert_log.py` (서버가 보낸 경보를 적는다. 매매 경로 아님)
- `trade/ops/server_alert_relay.py` → 집에서만 돈다 (10분마다 서버 경보를 이 세션에 주입)
- `trade/ops/pull_state_backups.py` → 집에서만 돈다 (매시 30분, 서버 상태파일 백업을 집으로)
- `trade/ops/check_state_backup_health.py` → 집에서만 돈다 (매시 40분, 그 수신이 멈췄는지 본다)
- `trade/ops/crontab.txt` → `crontab -l` 사본

### 일간 리포트 입출금에 "확인 필요" 가 뜨면 운영자에게 묻는다

중계된 일간 리포트에 "확인 필요" 줄이 있으면, 세션이 원인을 짐작했더라도 운영자에게 그날
입출금이 있었는지 묻는다(운영자 텔레그램 10520). 답을 받으면 서버 `~/cash_flow_confirm.json`
에 그날 항목을 넣는다(입출금 아님이면 `amount_krw` 0, 백업 먼저). 그다음
`python3 ~/cash_flow_ledger.py` 로 결과를 먼저 보고 `--write` 로 장부를 고친다.

### 서버가 보낸 경보는 집 세션에 자동으로 들어온다

서버 감시(`parity_watch.py`·`balance_read_watch.py`)는 서버 자기 텔레그램 봇으로 운영자에게
알린다. 그 통로는 집 유저봇을 일부러 안 탄다 — 집이 죽어도 알림이 나가야 하기 때문이다.
그래서 집 세션은 그 경보를 못 봤고, 운영자가 손으로 옮겨 적어야 알았다(2026-10-30 텔레그램 9365).
이제 보낸 글을 서버 `~/server_alerts.jsonl` 에 적고 집 크론(`*/10`)의
`trade/ops/server_alert_relay.py` 가 아직 안 본 줄만 세션에 주입한다. 서버 통로는 그대로 둔다.
새 경보를 더할 때는 보내는 자리에서 `server_alert_log.record(<출처>, <글>, sent=<보냈나>)` 를
같이 부른다 — 안 부르면 그 경보만 다시 세션에 안 들어온다.

### 신호 대조를 손으로 다시 돌릴 때는 껍데기로 돌린다

`trade/ops/signal_parity_daily.py` 를 맨손으로 부르지 않는다. 반드시
`./trade/ops/run_signal_parity.sh parity` 로 부른다. 맨손 실행은 세 가지를 안 한다 —
그날 로그(`logs/signal_parity_<날짜>.log`)를 안 쓰고, 서버에 영수증
(`/home/ubuntu/parity-receipts/<날짜>.parity.json`)을 안 올리고, 판정이 나쁠 때 이 세션에
주입을 안 한다. 그래서 집에서 원인을 고쳐 깨끗해져도 서버의 `parity_watch.py` 는 옛 영수증을
그대로 읽고, 11:40 에 운영자에게 "주식 비교 못 함" 경보를 쏜다(2026-10-24 실제 발생).
확인은 서버 `python3 ~/parity_watch.py --dry-run` 이 "판정: 정상" 을 찍는 것이다 —
그 명령은 디스크 상태를 안 바꾸고 알림도 안 보낸다.

## 데이터 품질

- `historical_universe.json` 류의 월초 시점 시총 데이터는 생존편향 방지에 필수다.
- 가격 CSV는 코인/주식 모두 기준 컬럼(`Adj_Close` 또는 전략 정의된 close)을 명확히 고정한다.
- Yahoo, Upbit, Binance fallback은 각각 역할이 다르다:
  - 백테스트/리포트 기준 시계열
  - 실매매 체결가/현재가
  - 모니터 응급 fallback
- 서로 다른 소스를 혼용하면 반드시 문서에 남긴다.

## 실험 기록 위치 (2026-08-20)

- 계획·현재 상태: `progress.md`
- 보고서: `reports/YYYY-MM-DD-주제.html` 한 파일 (설명 문서는 HTML 기본)
- 중간로그·원시출력: `logs/` 또는 `state/<job-id>/` (둘 다 git 미추적)
- 결론: `history.md` 한 항목 — 무엇을 재봤고 무엇이 판명됐나 + 보고서 경로. 본문을 옮기지 않는다.
  기각된 것은 "다시 하면 시간낭비"를 반드시 명시한다.
- 현재 유효한 결정 compact view: `history/active.md`. 이 파일은 손으로 고치지 않는다 —
  `update_active_memory.sh` 가 매 Stop 에 history.md 로부터 재생성한다(git 미추적).
  실험 시작 전 먼저 읽고, 거기 기각 목록에 있으면 다시 돌리지 않는다.
  의도적 재현이면 왜 다시 도는지를 남긴다.
- 기각된 실험은 반드시 `- 실험/실패: <내용> 재시도 시 시간낭비` 형식 한 줄로 history.md 에 적는다.
  생성기가 `^- 실험/실패` 로만 긁어가므로 형식이 다르면 다음 세션에 안 실린다.
- 연구 스크립트는 `research/` 또는 `strategies/cap_defend/research/`. BT SSoT 엔진 오염 금지.

## 전략 연구 방법론

### 기본 원칙

- 한 번에 한 가지 가설만 바꾼다.
- baseline을 먼저 고정하고, 한 실험에서 바뀐 축을 명확히 기록한다.
- "성능이 좋아 보인다"가 아니라 "왜 좋아져야 하는지"를 먼저 적고 시작한다.
- 규칙 추가 전에는 반드시 기존 실패 사례를 재현 가능한지 확인한다.

### 검증 절차

- In-sample에서 후보를 좁힌 뒤, 최근 구간은 holdout처럼 따로 본다.
- 단일 전체기간 성과보다 서브기간 일관성을 우선한다.
- anchor 평균과 anchor 분산을 함께 확인한다.
- 파라미터 그리드에서 최고점 하나보다 plateau 존재 여부를 본다.
- 새 규칙은 반드시 ablation으로 검증한다.
  - 규칙 ON
  - 규칙 OFF
  - 관련 파라미터 ±인접값
- CAGR, Sharpe만 보지 말고 MDD, Calmar, turnover, rebal 횟수, cash 체류시간을 함께 본다.
- 개선 폭이 거래비용 반영 후에도 유지되는지 확인한다.

### 채택 기준

- 최근 구간만 좋아지고 과거 구간이 망가지면 기각.
- anchor 하나에서만 유난히 좋으면 기각.
- 실매매 엔진으로 이식 불가능하거나 stateful 로직을 재현 못 하면 기각.
- 설명 문구가 길어지고 예외처리가 계속 붙는 규칙은 우선 의심한다.

## 새로운 전략 아이디어 테스트 절차

1. 가설을 한 줄로 적는다.
2. baseline 버전과 바꾸려는 축을 명시한다.
3. 실험 코드는 먼저 백테스트 전용으로 넣고, 실매매 코드는 바로 건드리지 않는다.
4. 최소 3개 시작시점과 10-anchor 평균으로 1차 검증한다.
5. 인접 파라미터와 ablation으로 2차 검증한다.
6. 실제 거래 로그 관점에서 최근 몇 개월 구간을 수동 점검한다.
7. 실매매 엔진으로 같은 상태전이와 같은 이벤트 순서를 재현할 수 있는지 확인한다.
8. 채택 결정 후에만 `trade/coin_live_engine.py`, `trade/executor_coin.py`, `recommend*.py`, 매뉴얼, `CLAUDE.md`를 동기화한다.
9. 서버 반영 전 dry-run 또는 소액/모의 shadow 기간을 둔다.
10. 반영 직후 1주일은 HTML, 로그, state 파일, pending, monitor 동작을 집중 점검한다.

## 전략 변경 시 체크리스트

- [ ] 백테스트 코드 업데이트 (`unified_backtest.py` V24 spot/fut, 호출 `v24_shadow_today.py` / `legacy/backtest_official.py` legacy 참조)
- [ ] `trade/coin_live_engine.py` + `trade/executor_coin.py` 동기화
- [ ] `recommend.py` + `recommend_personal.py` 동시 수정
- [ ] 앵커일 정의 일치 확인
- [ ] 카나리 hysteresis와 `coin_risk_on` state 참조 일치 확인
- [ ] health/selection/weighting/risk 키가 엔진 인식값과 정확히 일치하는지 확인
- [ ] cooldown / drift threshold 값 확인
- [ ] `trade_state.json` 스키마 영향 확인
- [ ] `OPERATION_MANUAL.md` 업데이트
- [ ] 메모리(`MEMORY.md`) 업데이트
- [ ] `CLAUDE.md`에 새 교훈 반영
- [ ] 서버 배포 + 실행 확인

## 백테스트 ↔ 실매매 차이점

- 백테스트: 무조건 체결. 실매매: 슬리피지, 미체결, 분할매매, 최소주문 제약 존재.
- 백테스트: tx 0.4%로 단순화. 실매매: 거래소 수수료 + 유동성 제약 + 분할체결.
- 백테스트: 엔진 내부 `CASH`. 실매매/리포트: `Cash`.
- 백테스트 앵커와 실매매 트랜치일이 다르면 성과를 직접 1:1 비교하지 않는다.
- `OPERATION_MANUAL.md`는 운영 기준 문서이고, 실제 truth는 코드와 상태 전이까지 포함한다.

## BT↔라이브 선정 정합 (통제 패리티 증명, 2026-06-06)

코인 현물·선물 라이브 선정함수와 채택 BT 선정함수에 동일 유니버스·동일 OHLCV·
동일 BTC 카나리를 주입해 일별 picks/weights 100% 일치를 증명. read-only 하니스.

- 현물: `coin_live_engine.compute_member_target` vs `unified_backtest.run(asset_type='spot')`
  → 2005일 picks/weights 100% 일치 (`strategies/cap_defend/research/parity_spot.py`).
- 선물: `auto_trade_binance.compute_strategy_target` vs `unified_backtest.run(asset_type='fut')`
  → 2004일 picks/weights 100% 일치 (`strategies/cap_defend/research/parity_fut.py`).
- 결론: 선정 로직(후보순→mom2vol헬스→top3→greedy흡수→cap→카나리 hyst→snap merge)이
  라이브=BT 완전 동일. 주식 같은 점수정의(순수252 vs 가중) 버그 없음 확인.

하니스 설계 핵심 (재현 시 주의):
- BT `run()` 루프는 `bar_i = sma_period+1` 부터 시작 → `trace[0].date != all_dates[0]`.
  정렬은 각 trace 항목의 date 직전 `all_dates` 항목(=prev_date=signal)으로 키잉. (43일 어긋남 주의.)
- snap 머신 무력화: `n_snapshots=1, snap_interval_bars=1` → combined = 매봉 fresh 선정.
- 가드 OFF (라이브 무가드 정합): `dd_lookback=0, bl_drop=0, crash_threshold=-10`.
  2026-11-02 부터 이것이 `unified_backtest.run()` 의 기본값이다(커밋 7de5788) —
  안 넘기면 라이브 정합으로 돈다. 그 전에는 기본값이 가드를 켠 채였고, 안 넘긴
  호출부가 경고 없이 라이브와 다른 전략을 쟀다(history #114·#115). 옛 결과를
  재현하려면 그 호출에 `dd_lookback=60, dd_threshold=-0.25, bl_drop=-0.15,
  bl_days=7, crash_threshold=-0.10` 을 명시로 넘긴다. 가드를 켜서 재는 실험은
  지금도 명시로 넘기면 그대로 돈다 — 알고리즘은 안 지웠다.
- 선물 라이브는 `index[-2]`=signal (index[-1]=진행중봉) → bslice 를 d+1 까지 줘 정렬.

체결층·리필 정합 (2026-10-18 운영자 지시로 맞췄다 — 선정층 패리티와 별개 축이다):
- 선물 증액 증거금: `backtest_futures_v25.py` 의 add_margin 은 그 시점 목표 레버리지로 나눈다.
  진입 시점 레버리지로 나누면 L 이 오른 날(2→4) 증거금을 두 배로 잡아 현금이 어중간할 때
  증액을 통째로 건너뛰고, 라이브(레버리지를 먼저 바꾸고 목표 명목으로 주문)와 포지션이 갈린다.
- 선물 보유분 증거금 재표시: 리밸런싱 때 보유분 margin 을 `holdings×entry/현재 L` 로 다시 맞추고
  차액을 capital 과 주고받는다. 크로스에서 L 이 오르면 묶인 개시증거금이 풀려 다른 코인을 살
  현금이 된다. 지갑(capital + margins 합)은 안 변해서 평가액·청산 모델에 영향이 없다.
  현금이 모자라 더 묶지 못하는 경우는 가능한 만큼만 묶는다(바이낸스가 -4131 로 거부하는 자리).
  자리는 매도 루프와 매수 루프 사이다 — 라이브 순서가 그렇다(L 인하 시 비율만큼 사전매도
  3805 행 → set_leverage 3878 행 → execute_rebalance). 매도보다 먼저 돌리면 현금이 모자라
  덜 묶인 상태에서 매도가 또 비례 차감해, 매도 뒤 남는 증거금이 필요한 양에 못 미친다
  (4→3배에서 수량 2.475 인데 증거금 63.75, 라이브는 82.5). 자리를 지키는 검사는
  `trade/test_fut_margin_order.py` — 엔진 소스에서 `_execute_rebalance` 를 떼어내 돌리므로
  식을 베껴 둔 사본이 아니다.
- 현물 주문 크기 평가액: `unified_backtest._execute_rebalance` 는 `pv_date=prev_date` 로 신호봉
  종가를 쓴다. 체결가가 t 봉 Open 인데 평가액만 t 봉 Close 로 재면 그날 결과를 미리 본다.
  선물 엔진은 원래 그렇게 돼 있었고 현물에만 빠져 있었다. 이 셋을 되돌리면 과거 현물 수치가
  연복리 0.3~0.5%p 높게 나오던 상태로 돌아간다.
- 선물 드리프트 리필 후보 풀: 라이브 `apply_refill_v2_fut` 와 같은 모양이어야 한다 — 그날
  유니버스 전체에서 `mom_short>0 AND mom_long>0` 인 코인을 모아 단기 모멘텀 내림차순(동률은
  심볼순)으로 세운다. 변동성 상한도 상위 선발도 안 건다. BT 가 `_compute_weights` 결과(변동성까지
  걸러 고른 상위 3개)를 심볼순으로 쓰면 후보가 셋 이하로 줄고 순서도 달라 리필이 다른 코인을
  집는다. BT 쪽 유니버스는 `get_mcap(t-1)` 이다 — `bars` 전체를 쓰면 나중에 상위로 올라온 코인이
  과거에 섞여 생존편향이 된다. 검사 `trade/test_fut_refill_pool.py`(엔진에서 `_refill_pool` 을
  떼어내 돌린다).
- 현물 리필 풀도 같은 기준이다. `unified_backtest._refill_v2_snapshots` 는 넓은 풀을 모멘텀순으로
  쓰고 있었지만 대상을 `bars` 전체로 잡고 있어서 `get_mcap(t-1)` 로 좁혔다. 역사 구간 곡선은
  안 바뀐다 — 앵커 셋 × pfd 둘을 바꾸기 전후로 재니 최대 상대차 2.2e-16(부동소수점 1 ulp)다
  (`research/spot_refill_pool_delta.py`, 로그 `state/20261018-aligned3/spot_pool_delta.log`).
  현물 리필이 역사에서 한 번도 종목을 안 바꿨다는 2026-06-06 확인과 같은 얘기다.

남은 구조적 차이 (버그 아님, 의도/미세):
- 유니버스 소스: 라이브=CoinGecko 실시간 top40, BT=`historical_universe.json` point-in-time(생존편향 방지).
  동일 엔진에서 fixed vs point-in-time mcap 비교 시 picks 가 5.69%(114/2005일) 갈림 = 의도된 BT↔라이브 갭(체결 슬리피지급). 선정 로직이 아닌 입력 차이.
- 선물 종가 자름: 라이브=`[:-1]`, BT=`ffill[:ci+1]`. 정상(무결측) 일봉 동일, 결측/stale 봉만 1봉 차. 통일은 dry-run+승인 후 별도 (DEFER).
- 카나리 BTC: 라이브 spot override, BT perp. SMA42 경계일만 영향. 통일 DEFER.
- 운영 stale: `BTCUSDT_1h.csv` 등 1h 입력이 밀리면 shadow 검증 약화 → 데이터 신선도 모니터 필요.
- 주문 가능액: BT 는 `capital` 하나로 살 수 있나를 판단하고 증거금을 진입가 기준으로 묶어둔다.
  바이낸스 크로스의 주문 가능액은 현재 명목금액과 미실현손익을 반영하므로, 값이 오른 구간에서
  라이브가 살 수 있는 자리를 BT 가 못 사는 쪽으로 어긋난다(BT 가 보수적). 고치려면 매 봉
  시가평가 재표시가 필요해 체결층 정합과 별개의 변경이다 — 2026-10-18 에 안 했다.
- 레버리지 인하의 사전매도 왕복: 라이브는 비율만큼 먼저 팔고 execute_rebalance 가 되사므로
  목표가 같아도 매매 두 번이 난다. BT 는 목표 축소로만 처리해 그 왕복 비용이 빠진다
  (BT 가 낙관적). 두 어긋남은 방향이 반대라 서로 상쇄되지 않는다 — 각각 다른 날에 난다.
- 비용 5배 칸은 "같은 매매에 비용만 올린" 실험이 아니다. 비용이 오르면 현금이 모자라 주문이
  통째로 생략되는 자리가 생겨 노출 자체가 바뀐다. 스트레스 칸은 강건성 신호로만 읽는다.
