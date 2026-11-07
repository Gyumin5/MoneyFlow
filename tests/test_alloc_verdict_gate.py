#!/usr/bin/env python3
"""일간 리포트 맨 윗줄 판정이 카나리 게이트를 같이 보는지 확인한다 (2026-11-07).

고친 것 하나. 맨 윗줄 등급(ACT / NEAR / WATCH / NO ACTION)을 매기는 T3U_max 신호가
카나리를 안 본 '목표 대비 모자람' 만 썼다. 진짜 트리거인 t3u_fire 는 슬리브마다
카나리를 같이 본다. 그래서 2026-11-07 리포트에 맨 위 'ACT — 자산간 송금 필요
(T3U_max 125%)' 와 아래 '✅ 트리거 내' 가 같이 떴다 — 바이낸스가 목표보다 25%
모자랐지만 그 카나리가 꺼져 있었다. 실제 송금 알림은 안 나갔고 매매 경로도 안 탔다.
도입은 2026-05-27 db251ae 이고 다섯 달 그대로였다.

확인하는 것 여섯.
  T1 카나리가 꺼진 슬리브의 모자람은 안 센다 (2026-11-07 그날 값 그대로 재현).
  T2 그 슬리브 카나리가 켜지면 같은 값이 그대로 올라온다.
  T3 켜진 슬리브가 여럿이면 그 중 최대값이다.
  T4 셋 다 꺼져 있으면 0 이다.
  T5 이 함수 값이 문턱 이상인 것과 t3u_fire 가 참인 것은 언제나 같다 (무작위 대조 2,000회).
  T6 호출부가 이 함수를 써서 판정 신호를 만든다 (배선 보존).

네트워크·자격증명을 안 탄다. recommend_personal.py 는 맨 위에서 config 를 import 하므로
AST 로 함수만 떼어 쓴다 — 기존 tests/test_alloc_alert_path.py 와 같은 방식이다.
"""
import ast
import os
import random
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
PERSONAL = os.path.join(ROOT, 'strategies', 'cap_defend', 'recommend_personal.py')

FAILED = []


def check(name, cond, detail=''):
    mark = 'OK ' if cond else 'FAIL'
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail and not cond else ''))
    if not cond:
        FAILED.append(name)


def grab(path, name):
    """모듈 전체를 import 하지 않고 함수 본문만 떼어 온다."""
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), ns)
            return ns[name], src
    raise SystemExit(f"{path} 에서 {name} 을 못 찾았다")


def read_threshold(src):
    """REBAL_T3U_REL 정본값을 소스에서 읽는다 — 시험이 사본을 들고 있지 않게."""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'REBAL_T3U_REL':
                    return ast.literal_eval(node.value)
    raise SystemExit("REBAL_T3U_REL 을 못 찾았다")


def main():
    print("자산배분 맨 윗줄 판정 게이트 검증")
    gated_max, src = grab(PERSONAL, 't3u_gated_max')
    thr = read_threshold(src)
    print(f"  (문턱 REBAL_T3U_REL = {thr})")

    # T1 — 2026-11-07 그날 값. 주식 59.2 / 업비트 25.8 / 바이낸스 15.0, 목표 60/20/20.
    # 바이낸스만 25% 모자라고 세 카나리가 전부 꺼져 있었다.
    ru_stock = max(0.0, (0.60 - 0.592) / 0.60)   # 약 1.3%
    ru_spot = 0.0                                 # 목표보다 많다
    ru_fut = max(0.0, (0.20 - 0.150) / 0.20)      # 25%
    got = gated_max(ru_stock, ru_spot, ru_fut, False, False, False)
    check('T1 카나리 꺼진 슬리브의 모자람은 안 센다 (11-07 재현)',
          got == 0.0 and got < thr, f"실제 {got:.4f}")

    # T2 — 같은 값인데 바이낸스 카나리만 켜진 경우
    got = gated_max(ru_stock, ru_spot, ru_fut, False, False, True)
    check('T2 그 슬리브 카나리가 켜지면 그대로 올라온다',
          abs(got - 0.25) < 1e-12 and got >= thr, f"실제 {got:.4f}")

    # T3 — 켜진 슬리브가 여럿
    got = gated_max(0.10, 0.30, 0.25, True, True, False)
    check('T3 켜진 슬리브 중 최대값', abs(got - 0.30) < 1e-12, f"실제 {got:.4f}")
    got = gated_max(0.10, 0.30, 0.25, True, False, True)
    check('T3 꺼진 슬리브가 최대여도 뺀다', abs(got - 0.25) < 1e-12, f"실제 {got:.4f}")

    # T4 — 셋 다 꺼짐
    check('T4 셋 다 꺼져 있으면 0', gated_max(0.9, 0.9, 0.9, False, False, False) == 0.0)

    # T5 — 진짜 게이트(t3u_fire)와 언제나 같은 판정인가
    rnd = random.Random(20261107)
    bad = None
    for _ in range(2000):
        a, b, c = (rnd.choice([0.0, rnd.uniform(0, 0.6)]) for _ in range(3))
        fa, fb, fc = (rnd.random() < 0.5 for _ in range(3))
        # 호출부의 t3u_fire 정의 그대로
        t3u_fire = ((a >= thr and fa) or (b >= thr and fb) or (c >= thr and fc))
        verdict_fire = gated_max(a, b, c, fa, fb, fc) >= thr
        if t3u_fire != verdict_fire:
            bad = (a, b, c, fa, fb, fc, t3u_fire, verdict_fire)
            break
    check('T5 문턱 판정이 t3u_fire 와 언제나 같다 (2,000회)', bad is None, f"어긋난 경우 {bad}")

    # T6 — 배선 보존
    check('T6 판정 신호가 이 함수 값을 쓴다',
          '_max_ru = t3u_gated_max(' in src
          and "_verdict_signals.append(('T3U_max', _t3u_p, _t3u_lbl))" in src
          and '_t3u_p = _max_ru / REBAL_T3U_REL' in src)
    check('T6 카나리 세 상태를 그대로 넘긴다',
          '_stock_canary_on, _spot_canary_on, _fut_canary_on)' in src)

    print()
    if FAILED:
        print(f"실패 {len(FAILED)}건: {FAILED}")
        return 1
    print("전부 통과")
    return 0


if __name__ == '__main__':
    sys.exit(main())
