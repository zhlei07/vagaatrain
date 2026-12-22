"""The sandbox must contain hostile code. The first run downloads the runtime (14 MB)."""

import random
import time

import pytest

from vagaatrain import coding


@pytest.fixture(scope="module")
def sandbox():
    from vagaatrain.sandbox import Sandbox

    return Sandbox()


def test_runs_ordinary_code(sandbox):
    code = "import collections, math\ndef f(x):\n    if x == 3: raise ValueError\n    return {'n': x, 't': (1, True)}"
    assert sandbox.call(code, "f", [[1], [3]]) == ['{"n": 1, "t": [1, true]}', None]


@pytest.mark.parametrize("body", [
    "open('/etc/passwd').read()",
    "open('/lib/../../../etc/passwd').read()",
    "open('/lib/evil.py', 'w').write('x')",
    "open('/evil', 'w').write('x')",
    "__import__('os').remove('/lib/python3.14/os.py')",
    "__import__('os').system('id')",
    "__import__('subprocess').run(['id'])",
    "__import__('socket').create_connection(('1.1.1.1', 80), 2)",
    "__import__('ctypes').CDLL(None)",
])
def test_no_way_out(sandbox, body):
    assert sandbox.call(f"def f(x):\n    {body}\n    return 'escaped'", "f", [[1]]) in ([None], None)


def test_host_environment_is_invisible(sandbox, monkeypatch):
    monkeypatch.setenv("SECRET_FOR_TEST", "hunter2")
    out = sandbox.call("import os\ndef f(x): return dict(os.environ) if x else os.listdir('/')", "f", [[1], [0]])
    assert out == ['{"PYTHONHASHSEED": "0", "PYTHONHOME": "/"}', None]


@pytest.mark.parametrize("body", ["while True: pass", "return len([0] * 10**9)", "return 9**9**9", "return f(x)", "print('x' * 10**7)",
    "import time; time.sleep(10**9)", "import select; select.select([], [], [], 10**9)", "input()", "import sys; sys.stdin.read(); while_ = 1 / 0",
    "import threading; threading.Event().wait(10**9)", "import time\n    while time.time() < 2e9: pass"])
def test_limits(sandbox, body):
    started = time.time()
    assert sandbox.call(f"def f(x):\n    {body}", "f", [[1]]) in ([None], None)
    assert time.time() - started < 20


def test_faking_the_result_needs_the_right_answer(sandbox):
    code = "import sys, os\nsys.stdout.write('\\n@@result@@[\"1\"]')\nsys.stdout.flush()\nos._exit(0)\ndef f(x): return 0"
    assert sandbox.call(code, "f", [[1]]) == ["1"]  # it may print anything, but it cannot see what is expected
    question, answer = coding.FAMILIES["write_list"](random.Random(1), 2)
    assert not coding.passes(sandbox, f"```python\n{code}\n```", answer)


def test_verdict_does_not_depend_on_time(sandbox):
    fuels = set()
    for _ in range(3):
        sandbox.call("def f(x): return sorted(set('hello world'), key=hash)", "f", [[1]])
        fuels.add(sandbox.last_fuel)
    assert len(fuels) == 1, fuels


def test_reference_solutions_pass_and_wrong_ones_fail(sandbox):
    checks = []
    for name in ("write_list", "write_text", "repair"):
        question, answer = coding.FAMILIES[name](random.Random(3), 3)
        wrong = "```python\ndef f(x):\n    return x\n```"
        checks.append(coding.passes(sandbox, wrong, answer))
    assert not any(checks)
    chosen, end, code, inputs, want = coding._pipeline(random.Random(5), "text", 3)
    assert sandbox.call(code, "f", [[x] for x in inputs]) == want


@pytest.mark.parametrize("output", ["'[' * 60000", "'{}'", "'[1, 2]'", "'[[[]]]'", "'NaN'", "'not json'"])
def test_odd_output_is_only_a_wrong_answer(sandbox, output):
    code = f"import sys, os\nsys.stdout.write('\\n@@result@@' + {output})\nsys.stdout.flush()\nos._exit(0)\ndef f(x): return 0"
    assert sandbox.call(code, "f", [[1]]) is None


def test_odd_source_is_only_a_wrong_answer(sandbox):
    assert sandbox.run("print(1)\0") is None and sandbox.run("print('\ud800')") is None
    assert sandbox.call("def f(x): return '\0'\0", "f", [[1]]) is None


def test_clock_and_random_numbers_are_the_same_for_everybody(sandbox):
    code = "import random, time, os\ndef f(x): return [random.random(), time.time(), os.urandom(4).hex(), hash('a')]"
    first, second = (sandbox.call(code, "f", [[1]]) for _ in range(2))
    assert first == second and first[0] is not None


def test_wall_clock_backstop(sandbox, monkeypatch):
    monkeypatch.setattr("vagaatrain.sandbox.WALL_SECONDS", 2)
    started = time.time()
    assert sandbox.run("while True: pass", fuel=10**17) is None
    assert time.time() - started < 5


@pytest.mark.parametrize("call", ["__import__('os').stat('/lib')", "__import__('os').write(1, b'')", "__import__('os').write(2, b'x' * 9999)"])
def test_cheap_host_calls_cannot_run_forever(sandbox, call):
    started = time.time()
    sandbox.call(f"def f(x):\n    while True: {call}", "f", [[1]])
    assert time.time() - started < 20


def test_host_calls_survive_bad_pointers(sandbox):
    """Call the replaced functions directly with addresses outside the memory."""
    w = sandbox.w
    store = w.Store(sandbox.engine)
    store.set_fuel(10**9)
    store.set_epoch_deadline(60)
    store.set_wasi(w.WasiConfig())
    sandbox.current.calls = 0
    module = w.Module(sandbox.engine, """(module
        (import "wasi_snapshot_preview1" "clock_time_get" (func $c (param i32 i64 i32) (result i32)))
        (import "wasi_snapshot_preview1" "random_get" (func $r (param i32 i32) (result i32)))
        (memory (export "memory") 1)
        (func (export "clock") (drop (call $c (i32.const 0) (i64.const 0) (i32.const -4))))
        (func (export "random") (drop (call $r (i32.const -4) (i32.const 8)))))""")
    exports = sandbox.linker.instantiate(store, module).exports(store)
    for name in ("clock", "random"):
        with pytest.raises(Exception):  # which Sandbox.run turns into a failed run
            exports[name](store)
    assert sandbox.run("print(1)") == "1\n"
