"""일간 리포트가 입출금 장부를 부르는 자리를 확인한다(토론 run-20261118T003100Z).

장부가 성공하면 그 리포트 줄을 그대로 받고, 실패하면 한 줄 실패 안내만 받는다 — 어느 쪽이든
예외가 리포트로 새지 않는다. recommend_personal.py 는 맨 위에서 config 를 import 하므로 함수만
AST 로 떼어 오고, 장부 대신 가짜 스크립트를 같은 폴더에 둔다.
"""
import ast
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
PERSONAL = os.path.join(ROOT, 'strategies', 'cap_defend', 'recommend_personal.py')


def _grab(fake_dir):
    src = open(PERSONAL, encoding='utf-8').read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == 'run_cash_flow_ledger':
            ns = {'os': os, 'sys': sys, 'ASSETS_DB': os.path.join(fake_dir, 'assets.db'),
                  '__file__': os.path.join(fake_dir, 'recommend_personal.py')}
            exec(compile(ast.Module(body=[node], type_ignores=[]), PERSONAL, 'exec'), ns)
            return ns['run_cash_flow_ledger'], src
    raise AssertionError('run_cash_flow_ledger 를 못 찾았다')


def _run_with(script_body):
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'cash_flow_ledger.py'), 'w') as f:
            f.write(script_body)
        fn, _ = _grab(d)
        return fn()


def test_success_returns_report_lines_after_marker():
    lines = _run_with('print("2026-11-17 upbit 출금")\nprint("---REPORT---")\n'
                      'print("📒 입출금")\nprint("  업비트 출금 " + format(-10_000_000, ",") + "원 케이뱅크")\n')
    assert lines == ['📒 입출금', f'  업비트 출금 {-10_000_000:,}원 케이뱅크']


def test_failure_becomes_one_notice_line():
    lines = _run_with('import sys\nsys.stderr.write("Traceback\\nRuntimeError: upbit 401\\n")\nsys.exit(1)\n')
    assert lines == ['📒 입출금 장부 계산 실패: RuntimeError: upbit 401 (이전 기록은 그대로)']


def test_report_summary_includes_the_lines():
    _, src = _grab(tempfile.gettempdir())
    assert "cash_flow_lines = run_cash_flow_ledger()" in src
    assert "'\\n'.join(cash_flow_lines) if cash_flow_lines else ''" in src
