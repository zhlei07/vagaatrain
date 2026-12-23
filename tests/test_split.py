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


class Talk:
    """A stream on which the other side sends the given messages and then says nothing."""

    def __init__(self, *messages):
        self.data, self.sent = b"".join(struct.pack("<II", len(m), 0) + m for m in messages), 0

    def recv(self):
        return self

    send = recv

    async def read_exact(self, n):
        if len(self.data) < n:
            await asyncio.sleep(3600)
        out, self.data = self.data[:n], self.data[n:]
        return out

    async def write_all(self, data):
        self.sent += 1


@pytest.fixture
def server(monkeypatch):
    model = type("Model", (), {"config": type("Config", (), {"hidden_size": 8})})
    monkeypatch.setattr(sm, "part", type("Part", (), {"model": model}), raising=False)
    s = sm.Server.__new__(sm.Server)
    s.only = "x"
    s.batches = asyncio.Semaphore(sm.BATCHES)
    return s


def test_pings_do_not_keep_a_stream_alive(server, monkeypatch):
    stream = Talk(*[b'{"ping": 1}'] * 1000)
    asyncio.run(asyncio.wait_for(server._reply(stream, "x", asyncio.Semaphore(4)), 5))
    assert stream.sent == sm.PINGS  # the next one was refused
    monkeypatch.setattr(sm, "LIFETIME", 0.1)
    asyncio.run(asyncio.wait_for(server._reply(Talk(b'{"ping": 1}'), "x", asyncio.Semaphore(4)), 5))


@pytest.mark.parametrize("callers", [1, 9])
def test_a_stream_waits_for_a_place_before_anything_is_read(server, callers):
    async def go():
        turns = [asyncio.Semaphore(sm.BATCHES) for _ in range(callers)]
        streams = [Talk(b'{"ping": 1}') for _ in range(9)]
        jobs = [asyncio.ensure_future(server._reply(x, "x", turns[i % callers])) for i, x in enumerate(streams)]
        await asyncio.sleep(0.05)
        first = [x.sent for x in streams]
        jobs[0].cancel()
        await asyncio.sleep(0.05)
        second = [x.sent for x in streams]
        for j in jobs:
            j.cancel()
        return first, second

    first, second = asyncio.run(go())
    assert first == [1] * 4 + [0] * 5 and second == [1] * 5 + [0] * 4


def test_strangers_get_nothing_and_take_no_place(server, tmp_path):
    async def go():
        strangers = [Talk(b'{"ping": 1}') for _ in range(20)]
        await asyncio.wait_for(asyncio.gather(*(server._reply(x, f"stranger{i}", asyncio.Semaphore(4)) for i, x in enumerate(strangers))), 1)
        return strangers, server.batches._value

    strangers, places = asyncio.run(go())
    assert not any(x.sent for x in strangers) and all(x.data for x in strangers) and places == sm.BATCHES
    with pytest.raises(ValueError):
        sm.Server("5a" * 32, tmp_path / "key", None, "local", only="")
