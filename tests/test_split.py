"""The message checks of scripts/split_model.py. No model is loaded."""

import asyncio
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import split_model as sm  # noqa: E402
from vagaatrain.net import Net  # noqa: E402

FIRST = {"shape": [2, 3, 8], "widths": [3, 1], "width": 3, "seeds": [0, 1]}


def test_honest_messages_pass():
    assert sm.check(FIRST, 96, 8, None, 0) == [2, 3, 8]
    assert sm.check({"shape": [2, 1, 8]}, 32, 8, 2, 0) == [2, 1, 8]
    assert sm.check({"shape": [1, 1, 8], "keep": [1]}, 16, 8, 2, 5) == [1, 1, 8]


@pytest.mark.parametrize("change", [
    {"width": 10**9}, {"width": -1}, {"width": True}, {"width": None}, {"widths": [4, 1]}, {"widths": [0, 1]}, {"widths": []}, {"widths": [1] * 65},
    {"widths": "ab"}, {"seeds": [0]}, {"seeds": [0, 2**70]}, {"shape": [2, 3, 9]}, {"shape": [2, 3]}, {"shape": None},
])
def test_bad_first_messages_are_refused(change):
    with pytest.raises(ValueError):
        sm.check(FIRST | change, 96, 8, None, 0)


@pytest.mark.parametrize("head,size,step", [
    ({"shape": [2, 1, 8]}, 31, 0), ({"shape": [2, 1, 8]}, 32, sm.MAX_NEW), (FIRST, 96, 0), ([], 32, 0),
    ({"shape": [1, 1, 8], "keep": [2]}, 16, 0), ({"shape": [1, 1, 8], "keep": [-1]}, 16, 0),
    ({"shape": [2, 1, 8], "keep": [0, 0]}, 32, 0), ({"shape": [0, 1, 8], "keep": []}, 0, 0),
])
def test_bad_later_messages_are_refused(head, size, step):
    with pytest.raises(ValueError):
        sm.check(head, size, 8, 2, step)


@pytest.mark.parametrize("sizes", [(2**32 - 1, 0), (2, 101)])
def test_sizes_are_checked_before_reading(sizes):
    class Stream:
        reads = 0

        def recv(self):
            return self

        async def read_exact(self, n):
            self.reads += 1
            assert self.reads == 1, "read a message that is too large"
            return struct.pack("<II", *sizes)

    with pytest.raises(ValueError):
        asyncio.run(sm.receive(Stream(), 100))


def test_the_limits_of_the_network_layer_still_apply():
    assert sm.Server._serve is Net._serve and sm.Server._accept is Net._accept
