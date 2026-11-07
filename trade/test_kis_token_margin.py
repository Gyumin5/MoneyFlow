#!/usr/bin/env python3
"""토큰을 밤에 미리 받는 규칙 (2026-11-07).

왜 있나. 접근토큰 수명이 23시간이라, 아침 09:15 리포트가 받은 토큰은 다음 날 아침
리포트 직전에 끝난다. 발급 기회가 하루 한 번뿐이고 그 한 번이 막히면 그날 기록이
통째로 빈다 — 2026-11-07 에 발급이 403(EGW00002)으로 막혀 실제로 그랬다.
밤 계좌 감시(20시~06시 매시)가 "다음 아침 리포트까지 못 버티는 토큰" 을 미리 바꾸면
발급 자리가 20시로 옮겨가고 실패해도 열 번 더 시도한다.

확인하는 것 넷.
  1. 기한 — 다음 아침 리포트 시각 + 여유 2시간을 바르게 집는다(자정을 넘는 회차 포함).
  2. 여유 0 은 지금까지와 같다 — 집행기·리포트의 판정이 안 바뀐다.
  3. 여유를 주면 곧 끝날 토큰을 없는 것으로 본다(=그 자리에서 다시 받는다).
  4. 자리가 20시에 머문다 — 20시에 받은 토큰은 그날 밤 나머지 회차를 다시 안 받는다.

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


class TestDeadline(unittest.TestCase):
    """기한 = 다음 아침 리포트 + 여유."""

    def test_밤_20시면_다음날_아침이다(self):
        self.assertEqual(W.token_deadline(datetime(2026, 11, 7, 20, 0)),
                         datetime(2026, 11, 8, 11, 15))

    def test_자정_뒤에도_같은_아침을_본다(self):
        self.assertEqual(W.token_deadline(datetime(2026, 11, 8, 2, 0)),
                         datetime(2026, 11, 8, 11, 15))

    def test_새벽_6시도_같은_아침이다(self):
        self.assertEqual(W.token_deadline(datetime(2026, 11, 8, 6, 0)),
                         datetime(2026, 11, 8, 11, 15))

    def test_리포트_시각_정각은_다음날로_넘긴다(self):
        self.assertEqual(W.token_deadline(datetime(2026, 11, 8, 9, 15)),
                         datetime(2026, 11, 9, 11, 15))


class TestCacheMargin(unittest.TestCase):
    """여유를 준 캐시 읽기."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.real = E.TOKEN_FILE
        E.TOKEN_FILE = os.path.join(self.dir.name, 'tok.json')

    def tearDown(self):
        E.TOKEN_FILE = self.real
        self.dir.cleanup()

    def _write(self, hours_left: float):
        exp = datetime.now() + timedelta(hours=hours_left)
        with open(E.TOKEN_FILE, 'w') as f:
            json.dump({'token': 'TOK', 'expires': exp.isoformat()}, f)

    def test_여유_없이는_살아_있으면_쓴다(self):
        self._write(0.5)
        self.assertEqual(E._read_token_cache(), 'TOK')

    def test_이미_끝난_것은_여유와_무관하게_없는_것이다(self):
        self._write(-0.1)
        self.assertIsNone(E._read_token_cache())

    def test_여유를_주면_곧_끝날_것은_없는_것으로_본다(self):
        self._write(13.0)                     # 아침 리포트 직전에 끝나는 토큰
        self.assertEqual(E._read_token_cache(), 'TOK')
        self.assertIsNone(E._read_token_cache(timedelta(hours=15)))

    def test_여유보다_길면_그대로_쓴다(self):
        self._write(22.0)
        self.assertEqual(E._read_token_cache(timedelta(hours=15)), 'TOK')

    def test_깨진_캐시는_여유와_무관하게_없는_것이다(self):
        with open(E.TOKEN_FILE, 'w') as f:
            f.write('{쓰다 만')
        self.assertIsNone(E._read_token_cache(timedelta(hours=15)))


class TestNightlyOnce(unittest.TestCase):
    """하룻밤에 한 번만 받는가 — 회차별 판정을 캐시 없이 식으로 재현한다."""

    @staticmethod
    def _needs(now: datetime, expires: datetime) -> bool:
        return not (now + (W.token_deadline(now) - now) < expires)

    def test_20시에_받으면_그날_밤_나머지는_안_받는다(self):
        got = datetime(2026, 11, 7, 20, 0)
        exp = got + timedelta(hours=23)               # 11-08 19:00
        rest = [datetime(2026, 11, 7, h, 0) for h in (21, 22, 23)]
        rest += [datetime(2026, 11, 8, h, 0) for h in range(0, 7)]
        for t in rest:
            self.assertFalse(self._needs(t, exp), f'{t} 에 또 받으려 한다')

    def test_다음날_20시에는_다시_받는다(self):
        exp = datetime(2026, 11, 8, 19, 0)
        self.assertTrue(self._needs(datetime(2026, 11, 8, 20, 0), exp))

    def test_아침에_받은_토큰은_그날_밤_20시에_바뀐다(self):
        exp = datetime(2026, 11, 8, 9, 15)            # 11-07 10:15 발급분
        self.assertTrue(self._needs(datetime(2026, 11, 7, 20, 0), exp))


if __name__ == '__main__':
    unittest.main(verbosity=2)
