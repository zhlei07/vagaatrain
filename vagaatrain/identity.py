"""ML-DSA-87 identities, signed records and the proof of work that makes identities costly."""

import hashlib
import json
import os
import threading
import time
from base64 import b64decode, b64encode
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey, MLDSA87PublicKey

MAX_RECORD = 24 << 10
KINDS = {"unit": 0, "candidate": 3, "answers": 0}  # extra bits of work


def private_file(path: Path, make) -> bytes:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(make())
    return path.read_bytes()


class Identity:
    def __init__(self, path: Path):
        self._key = MLDSA87PrivateKey.from_seed_bytes(private_file(path, lambda: MLDSA87PrivateKey.generate().private_bytes_raw()))
        self.public = b64encode(self._key.public_key().public_bytes_raw()).decode()
        self.id = fingerprint(self.public)

    def sign(self, data: bytes) -> str:
        return b64encode(self._key.sign(data)).decode()


def fingerprint(public: str) -> str:
    return hashlib.sha256(b64decode(public, validate=True)).hexdigest()


def verify(public: str, data: bytes, sig: str) -> bool:
    try:
        MLDSA87PublicKey.from_public_bytes(b64decode(public, validate=True)).verify(b64decode(sig, validate=True), data)
        return True
    except (InvalidSignature, ValueError):
        return False


# ---- proof of work ----------------------------------------------------------------
def _work(text: str, nonce: int) -> int:
    """scrypt needs 16 MB per try, so graphics cards and special chips gain little."""
    digest = hashlib.scrypt(hashlib.sha256(text.encode()).digest(), salt=b"vagaatrain%d" % nonce, n=1 << 14, r=8, p=1, maxmem=64 << 20, dklen=8)
    return int.from_bytes(digest, "big")


def worked(text: str, nonce: int, bits: int) -> bool:
    return _work(text, nonce) >> (64 - bits) == 0


def work(text: str, bits: int, deadline: float = float("inf")) -> int | None:
    threads = max(1, min(4, (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(threads) as pool:  # scrypt releases the interpreter lock
        nonce = 0
        while time.time() < deadline:
            tries = range(nonce, nonce + threads)
            for n, good in zip(tries, pool.map(lambda n: worked(text, n, bits), tries)):
                if good:
                    return n
            nonce += threads
    return None


def work_seconds(bits: int) -> float:
    """Rough time that is almost always enough."""
    return 0.03 * 2**bits


def ticket(network, number: int, beacon: str, kind: str, index: int, key: str) -> str:
    """What the work is done for: one place in one round for one identity, whatever the record says.

    The time it takes is a matter of luck, so it must be possible before the content is known.
    The beacon stops anyone from doing it before the round begins.
    """
    return json.dumps(["ticket", network.id, number, beacon, kind, index, key])


def make_ticket(identity: Identity, network, number: int, beacon: str, kind: str, index: int, deadline=float("inf")) -> int | None:
    return work(ticket(network, number, beacon, kind, index, identity.public), network.pow_bits + KINDS[kind], deadline)


# ---- records ------------------------------------------------------------------------
def make_record(identity: Identity, network, number: int, beacon: str, kind: str, index: int, body: dict, deadline=float("inf"), nonce: int | None = None) -> str | None:
    """A signed statement with proof of work, which can be done in advance with make_ticket."""
    text = json.dumps({
        "network": network.id, "round": number, "beacon": beacon, "kind": kind, "index": index, "body": body, "key": identity.public,
    }, sort_keys=True)
    if nonce is None:
        nonce = make_ticket(identity, network, number, beacon, kind, index, deadline)
    if nonce is None:
        return None
    return json.dumps({"text": text, "nonce": nonce, "sig": identity.sign(f"vagaatrain-record\n{nonce}\n{text}".encode())})


def commitment(node: str, salt: str, offer: dict) -> str:
    """Fixes a candidate without showing it. The node's id is inside, so copying it is useless."""
    return hashlib.sha256(json.dumps([node, salt, offer], sort_keys=True).encode()).hexdigest()


def record_name(raw) -> str:
    """The id of a record. It does not depend on the signature, which could be made twice."""
    return hashlib.sha256(json.loads(raw)["text"].encode()).hexdigest()


def fits(raw) -> bool:
    """Is it small enough as it is sent, inside a list? Odd characters take up to six times their size there."""
    return isinstance(raw, str) and len(raw) <= MAX_RECORD and len(json.dumps(raw)) <= MAX_RECORD


def read_record(raw: str, network, number: int, beacon: str) -> dict | None:
    """Check a record from a stranger, cheapest checks first. None if anything is wrong."""
    try:
        if not fits(raw):
            return None
        outer = json.loads(raw)
        text, nonce, sig = outer["text"], outer["nonce"], outer["sig"]
        r = json.loads(text)
        top = network.units if r["kind"] == "unit" else 1
        if (
            set(outer) != {"text", "nonce", "sig"} or r["network"] != network.id or type(r["round"]) is not int or r["round"] != number
            or r["beacon"] != beacon or type(nonce) is not int or not 0 <= nonce < 1 << 63
            or type(r["index"]) is not int or not 0 <= r["index"] < top or not isinstance(r["body"], dict)
            or not verify(r["key"], f"vagaatrain-record\n{nonce}\n{text}".encode(), sig)
            or not worked(ticket(network, number, beacon, r["kind"], r["index"], r["key"]), nonce, network.pow_bits + KINDS[r["kind"]])
        ):
            return None
        return {"id": record_name(raw), "node": fingerprint(r["key"]), "kind": r["kind"], "index": r["index"], "body": r["body"], "raw": raw}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


class RecordBook:
    """Records of one round. One record per node, kind and index: the first one we saw."""

    # Each kind has its own room, so that a flood of units cannot crowd out the candidates.
    ROOM = {"unit": 4000, "candidate": 500, "answers": 500}
    KNOWN_ROOM = 1000  # more of each kind for nodes that have done good work
    MOST = 8000

    def __init__(self, network, known=lambda node: False):
        self.network, self.lock, self.known = network, threading.Lock(), known
        self.count = Counter()
        self.number, self.beacon = -1, ""
        self.items: dict[str, dict] = {}
        self.slots: set = set()

    def open(self, number: int, beacon: str):
        with self.lock:
            if number != self.number:
                self.number, self.beacon, self.items, self.slots, self.count = number, beacon, {}, set(), Counter()

    def add(self, raw: str, now: float | None = None) -> str:
        """Returns "new", "known", "late", "early" (ask again when the exam begins) or "bad"."""
        number, beacon = self.number, self.beacon
        now = now or time.time()
        # The same work is good for many statements about one place, so whatever we do not need
        # must cost next to nothing: first ask if there is a place for it, then if it is genuine.
        try:
            r = json.loads(json.loads(raw)["text"]) if fits(raw) else {}
            refusal = self._refusal(fingerprint(r["key"]), r["kind"], r["index"], number, now)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return "bad"
        if refusal:
            return refusal
        r = read_record(raw, self.network, number, beacon)
        if r is None:
            return "bad"
        with self.lock:
            refusal = self._refusal(r["node"], r["kind"], r["index"], number, now)  # another thread may have been faster
            if refusal:
                return refusal
            self.count[r["kind"]] += 1
            self.slots.add((r["node"], r["kind"], r["index"]))
            self.items[r["id"]] = r
        return "new"

    def _refusal(self, node: str, kind: str, index: int, number: int, now: float) -> str | None:
        n = self.network
        due = {"unit": n.sampling_ends(number), "candidate": n.exam_begins(number), "answers": n.answers_due(number)}[kind]
        # A candidate that arrives after the questions are out may have been trained on them.
        if now >= due:
            return "late"
        if (node, kind, index) in self.slots or number != self.number:
            return "known"
        if kind == "answers":
            if now < n.exam_begins(number):
                return "early"
            # Only those who handed in a candidate, which costs more work, may use room for
            # answers. No candidate is accepted any more, so there is no point in waiting.
            if (node, "candidate", 0) not in self.slots:
                return "late"
        if self.count[kind] >= self.ROOM[kind] + (self.KNOWN_ROOM if self.known(node) else 0):
            return "late"
        return None

    def ids(self) -> list[str]:
        with self.lock:
            return list(self.items)

    def get(self, record_id: str) -> str | None:
        r = self.items.get(record_id)
        return r and r["raw"]

    def of(self, kind: str) -> list[dict]:
        with self.lock:
            return [r for r in self.items.values() if r["kind"] == kind]
