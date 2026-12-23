"""The outside exams and the statistics for several training runs."""

import importlib.util
from pathlib import Path

import pytest

from vagaatrain import benchmark

spec = importlib.util.spec_from_file_location("compare_runs", Path(__file__).parents[1] / "scripts/compare_runs.py")
runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runs)


def test_a_clear_gain_is_found_and_no_gain_is_not():
    before = [False] * 60 + [True] * 40
    gain = runs.compare(before, [[False] * 40 + [True] * 60] * 3)
    assert gain["change"] == pytest.approx(0.2) and gain["p"] < 0.001 and gain["low"] > 0
    even = runs.compare(before, [[True] * 5 + [False] * 55 + [False] * 5 + [True] * 35] * 3)
    assert even["change"] == 0 and even["p"] == 1


def test_runs_that_answered_other_questions_are_refused():
    for bad in ([], [[True] * 3], [[True] * 4, [True] * 5]):
        with pytest.raises(ValueError):
            runs.compare([True] * 4, bad)


def test_mbpp_program_runs_the_function_against_every_test():
    item = {"test_imports": ["import math"], "test_list": ["assert twice(2) == 4", "assert twice(3) == 6"]}
    for body, right in (("return 2 * x", True), ("return 4", False)):
        out = []
        try:
            exec(benchmark.mbpp_program(item, f"Sure:\n```python\ndef twice(x):\n    {body}\n```"), {"print": out.append})
        except AssertionError:
            pass
        assert (out == [benchmark.DONE]) == right
