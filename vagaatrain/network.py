"""What a network is: a fixed set of rules and a clock. It has no owner and no server.

Everyone who uses the same rules is in the same network. The rules are part of the join
link, and their hash is the network's identity, so nobody can change them later.
"""

import base64
import hashlib
import json
import re
import zlib
from dataclasses import asdict, dataclass, fields

from . import CHARTER, PROTOCOL

LIMITS = {  # a join link comes from a stranger, so every number in it is bounded
    "rank": (1, 256), "start": (0, 1 << 40), "sample_seconds": (60, 7 * 86400), "train_seconds": (60, 7 * 86400),
    "exam_seconds": (60, 7 * 86400), "items": (1, 64), "samples": (1, 16), "units": (1, 256), "max_new": (16, 4096),
    "temperature": (0.1, 2), "per_level": (1, 100), "alpha": (0.0001, 0.2), "max_transfer_drop": (0, 0.2), "pow_bits": (0, 20),
}


@dataclass(frozen=True)
class Network:
    name: str = "vagaatrain"
    model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    revision: str = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
    rank: int = 16
    start: int = 0  # Unix time of the first round
    sample_seconds: int = 600
    train_seconds: int = 300
    exam_seconds: int = 600
    items: int = 16  # tasks per unit
    samples: int = 4  # attempts per task
    units: int = 64  # most units one identity may publish in a round
    max_new: int = 256
    temperature: float = 0.8
    per_level: int = 14  # exam questions per family and level
    alpha: float = 0.05
    max_transfer_drop: float = 0.05
    pow_bits: int = 7  # about 3 seconds of one processor core per record
    beacon: str = "drand"  # "test" is predictable and only for experiments on one machine
    charter: str = CHARTER
    protocol: int = PROTOCOL

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type is float and type(value) is int:
                object.__setattr__(self, f.name, float(value))
            elif type(value) is not f.type:
                raise ValueError(f"bad network rule: {f.name}")
            if f.name in LIMITS and not LIMITS[f.name][0] <= value <= LIMITS[f.name][1]:
                raise ValueError(f"network rule out of range: {f.name}")
        if self.beacon not in ("drand", "test") or not re.fullmatch(r"[\w.-]+/[\w.-]+", self.model) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("bad network rule")
        if self.protocol != PROTOCOL:
            raise ValueError("this network uses a different version of VagaaTrain; please update")
        if self.charter != CHARTER:
            raise ValueError("this network follows a different charter; refusing to join it")

    @property
    def id(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    # ---- clock ------------------------------------------------------------
    @property
    def length(self) -> int:
        return self.sample_seconds + self.train_seconds + self.exam_seconds

    def round_at(self, now: float) -> int:
        return int((now - self.start) // self.length)

    def begins(self, number: int) -> int:
        return self.start + number * self.length

    def sampling_ends(self, number: int) -> int:
        return self.begins(number) + self.sample_seconds

    def exam_begins(self, number: int) -> int:
        """Candidates must be known before this moment, because the questions come after it."""
        return self.sampling_ends(number) + self.train_seconds

    def answers_due(self, number: int) -> int:
        return self.exam_begins(number) + self.exam_seconds // 2

    # ---- links ------------------------------------------------------------
    def link(self, addresses: list[str]) -> str:
        data = zlib.compress(json.dumps({"rules": asdict(self), "peers": addresses}).encode(), 9)
        return "vagaatrain://" + base64.urlsafe_b64encode(data).decode().rstrip("=")


def unpack(data: bytes, limit: int) -> bytes:
    """Decompress data from a stranger without letting it fill the memory."""
    engine = zlib.decompressobj(wbits=47)  # zlib or gzip
    out = engine.decompress(data, limit)
    if engine.unconsumed_tail or not engine.eof:
        raise ValueError("compressed data is too large or incomplete")
    return out


def parse_link(link: str) -> tuple[Network, list[str]]:
    text = link.strip().removeprefix("vagaatrain://")
    try:
        if text == link.strip() or len(text) > 8000:
            raise ValueError
        data = json.loads(unpack(base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True), 20000))
        rules, peers = data["rules"], data["peers"]
        if not isinstance(peers, list) or not all(isinstance(p, str) for p in peers) or set(rules) != {f.name for f in fields(Network)}:
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError, zlib.error, RecursionError):
        raise ValueError("this is not a complete vagaatrain:// link") from None
    return Network(**rules), peers[:8]
