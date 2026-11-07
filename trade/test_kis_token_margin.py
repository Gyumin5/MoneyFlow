#!/usr/bin/env python3
"""토큰을 밤에 미리 받는 규칙 (2026-11-07).

왜 있나. 증권사 접근토큰은 발급 시각부터 24시간이라, 아침 09:15 리포트가 받은
토큰은 다음 날 그 리포트 직전에 끝난다 — 리포트가 자기가 쓸 토큰을 매일 그
자리에서 새로 받는 구조이고, 그 한 번이 막히면 그날 기록이 통째로 빈다
(2026-11-07 발급 403 EGW00002). 밤 계좌 감시(20시~06시 매시)가 남은 수명이
짧은 토큰을 미리 바꾸면 발급 자리가 20시로 옮겨가고 실패해도 열 번 더 시도한다.

확인하는 것 다섯.
  1. 만료시각 형식 — 일간 리포트 쪽 auto_trade_kis 가 읽는 '%Y-%m-%d %H:%M:%S' 로 쓴다.
     여기가 어긋나면 밤에 미리 받아도 리포트가 그 캐시를 못 읽고 또 발급한다.
  2. 읽기는 두 형식을 다 받는다 — 옛 캐시('T' 로 이은 것)도 읽어야 한다.
  3. 여유 0 은 지금까지와 같다 — 집행기·리포트의 판정이 안 바뀐다.
  4. 여유를 주면 곧 끝날 토큰을 없는 것으로 본다(=그 자리에서 다시 받는다).
  5. 하룻밤에 한 번만 받는다 — RENEW_BELOW_H 가 경계 둘 사이에 있다.

망도 발급도 안 탄다. 임시 캐시 파일과 순수 함수만 본다.
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'ops'))

import executor_stock as E  # noqa: E402


def _load_watch():
    path = os.path.join(HERE, 'ops', 'balance_read_watch.py')
    spec = importlib.util.spec_from_file_location('balance_read_watch', path)
    mod = importlib.util.module_from_spec(spec)          # type: ignore[arg-type]
    spec.loader.exec_module(mod)                         # type: ignore[union-attr]
    return mod


W = _load_watch()

KIS_FMT = '%Y-%m-%d %H:%M:%S'   # 일간 리포트 쪽 auto_trade_kis 가 strptime 으로 읽는 형식


class TestExpiryFormat(unittest.TestCase):
    """같은 캐시 파일을 두 모듈이 같이 읽는다 — 형식이 갈리면 밤 발급이 헛돈다."""

    def test_증권사가_준_만료시각을_그대로_쓴다(self):
        got = E._token_expiry({'access_token_token_expired': '2026-11-08 09:15:37'})
        self.assertEqual(got, '2026-11-08 09:15:37')

    def test_리포트_쪽_형식으로_읽힌다(self):
        got = E._token_expiry({'access_token_token_expired': '2026-11-08 09:15:37'})
        self.assertEqual(datetime.strptime(got, KIS_FMT),
                         datetime(2026, 11, 8, 9, 15, 37))

    def test_만료시각이_없거나_깨졌으면_우리_추정으로_쓰되_형식은_같다(self):
        for data in ({}, {'access_token_token_expired': ''},
                     {'access_token_token_expired': '2026/11/08T09:15'}):
            got = E._token_expiry(data)
            parsed = datetime.strptime(got, KIS_FMT)        # 형식이 어긋나면 여기서 터진다
            left = (parsed - datetime.now()).total_seconds() / 3600.0
            self.assertTrue(22.9 < left < 23.1, f'{data} → 남은 수명 {left:.2f}시간')


class TestCacheMargin(unittest.TestCase):
    """여유를 준 캐시 읽기."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.real = E.TOKEN_FILE
        E.TOKEN_FILE = os.path.join(self.dir.name, 'tok.json')

    def tearDown(self):
        E.TOKEN_FILE = self.real
        self.dir.cleanup()

    def _write(self, hours_left: float, fmt=KIS_FMT):
        exp = datetime.now() + timedelta(hours=hours_left)
        with open(E.TOKEN_FILE, 'w') as f:
            json.dump({'token': 'TOK',
                       'expires': exp.strftime(fmt) if fmt else exp.isoformat()}, f)

    def test_여유_없이는_살아_있으면_쓴다(self):
        self._write(0.5)
        self.assertEqual(E._read_token_cache(), 'TOK')

    def test_옛_형식_캐시도_읽는다(self):
        self._write(0.5, fmt=None)                   # 'T' 로 이은 옛 ISO
        self.assertEqual(E._read_token_cache(), 'TOK')

    def test_이미_끝난_것은_여유와_무관하게_없는_것이다(self):
        self._write(-0.1)
        self.assertIsNone(E._read_token_cache())

    def test_여유를_주면_곧_끝날_것은_없는_것으로_본다(self):
        self._write(13.0)                            # 아침 리포트 직전에 끝나는 토큰
        self.assertEqual(E._read_token_cache(), 'TOK')
        self.assertIsNone(E._read_token_cache(timedelta(hours=W.RENEW_BELOW_H)))

    def test_여유보다_길면_그대로_쓴다(self):
        self._write(22.0)
        self.assertEqual(E._read_token_cache(timedelta(hours=W.RENEW_BELOW_H)), 'TOK')

    def test_깨진_캐시는_여유와_무관하게_없는_것이다(self):
        with open(E.TOKEN_FILE, 'w') as f:
            f.write('{쓰다 만')
        self.assertIsNone(E._read_token_cache(timedelta(hours=15)))


class TestNightlyOnce(unittest.TestCase):
    """하룻밤에 한 번만 받는가 — 회차별 판정을 캐시 없이 식으로 재현한다."""

    @staticmethod
    def _needs(now: datetime, expires: datetime) -> bool:
        return not (now + timedelta(hours=W.RENEW_BELOW_H) < expires)

    def test_아침에_받은_토큰은_그날_밤_20시에_바뀐다(self):
        # 09:15 발급 + 24시간 → 다음 날 09:15. 20:00 에 남은 수명 13.25시간.
        exp = datetime(2026, 11, 8, 9, 15)
        self.assertTrue(self._needs(datetime(2026, 11, 7, 20, 0), exp))

    def test_20시에_받으면_그날_밤_나머지는_안_받는다(self):
        got = datetime(2026, 11, 7, 20, 0)
        exp = got + timedelta(hours=24)               # 11-08 20:00
        rest = [datetime(2026, 11, 7, h, 0) for h in (21, 22, 23)]
        rest += [datetime(2026, 11, 8, h, 0) for h in range(0, 7)]
        for t in rest:
            self.assertFalse(self._needs(t, exp), f'{t} 에 또 받으려 한다')

    def test_새벽_6시_경계가_안_걸린다(self):
        # 전날 20:00 발급분은 06:00 에 남은 수명이 정확히 14.0시간이다.
        self.assertLess(W.RENEW_BELOW_H, 14.0)

    def test_저녁_8시_경계는_걸린다(self):
        # 아침 09:15 발급분은 20:00 에 남은 수명이 13.25시간이다.
        self.assertGreater(W.RENEW_BELOW_H, 13.25)

    def test_다음날_20시에는_다시_받는다(self):
        exp = datetime(2026, 11, 8, 20, 0)
        self.assertTrue(self._needs(datetime(2026, 11, 8, 20, 0), exp))

    def test_23시35분_집행기는_밤_토큰을_그대로_쓴다(self):
        # 집행기는 여유 0 으로 본다 — 20:00 발급분이 살아 있으므로 또 받지 않는다.
        exp = datetime(2026, 11, 8, 20, 0)
        self.assertTrue(datetime(2026, 11, 7, 23, 35) < exp)


class TestWatchState(unittest.TestCase):
    """조회 실패와 발급 실패를 따로 센다 — 창구가 다르다."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.real = W.STREAK_FILE
        W.STREAK_FILE = os.path.join(self.dir.name, 'streak.json')

    def tearDown(self):
        W.STREAK_FILE = self.real
        self.dir.cleanup()

    def test_네_칸을_오가며_보존한다(self):
        state = {'fail_streak': 0, 'alerted': False,
                 'token_fail_streak': 2, 'token_alerted': False}
        self.assertTrue(W._write_state(state))
        self.assertEqual(W._read_state(), state)

    def test_기록이_없으면_처음부터_센다(self):
        self.assertEqual(W._read_state(),
                         {'fail_streak': 0, 'alerted': False,
                          'token_fail_streak': 0, 'token_alerted': False})

    def test_옛_기록에_토큰_칸이_없어도_읽는다(self):
        with open(W.STREAK_FILE, 'w') as f:
            json.dump({'fail_streak': 1, 'alerted': True, 'updated_at': W._now()}, f)
        got = W._read_state()
        self.assertEqual(got['fail_streak'], 1)
        self.assertEqual(got['token_fail_streak'], 0)


class TestIssueCooldown(unittest.TestCase):
    """발급이 막힌 회차에 창구를 거듭 두드리지 않는다 (증권사 제한 1분 1회)."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.real_file, self.real_fail = E.TOKEN_FILE, E._token_fail
        E.TOKEN_FILE = os.path.join(self.dir.name, 'tok.json')
        E._token_fail = ()

    def tearDown(self):
        E.TOKEN_FILE, E._token_fail = self.real_file, self.real_fail
        self.dir.cleanup()

    def test_방금_막혔으면_요청을_안_보낸다(self):
        import time as _t
        E._token_fail = (_t.time(), 'HTTP 403 EGW00002')
        with self.assertRaises(RuntimeError) as cm:
            E._get_token()
        self.assertIn('EGW00002', str(cm.exception))

    def test_살아_있는_캐시가_있으면_막힌_기억과_무관하게_쓴다(self):
        import time as _t
        E._token_fail = (_t.time(), 'HTTP 403 EGW00002')
        exp = datetime.now() + timedelta(hours=5)
        with open(E.TOKEN_FILE, 'w') as f:
            json.dump({'token': 'TOK', 'expires': exp.strftime(KIS_FMT)}, f)
        self.assertEqual(E._get_token(), 'TOK')

    def test_오래된_기억은_길을_막지_않는다(self):
        import time as _t
        E._token_fail = (_t.time() - E.TOKEN_FAIL_COOLDOWN_S - 1, 'HTTP 403 EGW00002')
        # 캐시가 없으니 실제 요청으로 가야 한다 — 망을 안 타려고 요청 직전에서 끊는다.
        real_post = E.requests.post

        def _boom(*a, **k):
            raise AssertionError('요청 시도함')
        E.requests.post = _boom
        try:
            with self.assertRaises(AssertionError):
                E._get_token()
        finally:
            E.requests.post = real_post


if __name__ == '__main__':
    unittest.main(verbosity=2)
