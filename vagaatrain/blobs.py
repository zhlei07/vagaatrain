"""Content-addressed chunk storage and swarm download (the ed2k/BitTorrent part)."""

import hashlib
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 256 << 10  # small enough to finish in time over a public relay, which may give us only 60 KB/s
TRIES = 3  # failed requests before we give up on a source that has already sent something
PATIENCE = 40  # seconds for one chunk
BUDGET = 300  # seconds for one file
HEX = re.compile(r"[0-9a-f]{64}")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_digest(text) -> bool:
    return isinstance(text, str) and bool(HEX.fullmatch(text))


def is_manifest(m, limit: int) -> bool:
    """A manifest from a stranger must be well formed and must not promise a huge file."""
    return (
        isinstance(m, dict) and set(m) == {"size", "sha256", "chunks"} and type(m["size"]) is int and 0 < m["size"] <= limit
        and is_digest(m["sha256"]) and isinstance(m["chunks"], list) and len(m["chunks"]) == -(-m["size"] // CHUNK) and all(map(is_digest, m["chunks"]))
    )


class BlobStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def get(self, digest: str) -> bytes | None:
        try:
            return (self.root / digest).read_bytes() if is_digest(digest) else None
        except FileNotFoundError:
            return None

    def put(self, data: bytes) -> str:
        digest = sha(data)
        tmp = self.root / f".{digest}.{random.getrandbits(32):x}"
        tmp.write_bytes(data)
        tmp.replace(self.root / digest)
        return digest

    def add(self, data: bytes) -> dict:
        """Split a file into chunks and return its manifest."""
        chunks = [self.put(data[i : i + CHUNK]) for i in range(0, len(data), CHUNK)]
        return {"size": len(data), "sha256": sha(data), "chunks": chunks}

    def assemble(self, manifest: dict) -> bytes:
        data = b"".join(self.get(c) or b"" for c in manifest["chunks"])
        if sha(data) != manifest["sha256"]:
            raise ValueError("assembled file does not match its manifest")
        return data

    def prune(self, keep: set[str]):
        for path in self.root.iterdir():
            if path.name not in keep:
                path.unlink(missing_ok=True)


def fetch(store: BlobStore, manifest: dict, sources: list, ask, budget: float = BUDGET) -> dict:
    """Download missing chunks and return the file's statistics.

    ask(source, digest, seconds) returns bytes, None if the source does not have the chunk,
    or raises OSError. Every chunk is checked by its hash, so a bad source can waste one
    request but cannot alter the file. It is dropped after its first bad chunk. One
    timeout is normal on a slow connection, but only sources that have proven useful get
    another try, and the whole download ends when the budget is used up.
    """
    stats, dropped, useful, failed, end = {"chunks": 0, "bad": 0}, set(), set(), Counter(), time.monotonic() + budget

    def one(digest: str):
        if store.get(digest) is not None:
            return
        for source in random.sample(sources, len(sources)) * TRIES:
            if source in dropped:
                continue
            if (left := end - time.monotonic()) <= 0:
                break
            try:
                data = ask(source, digest, min(PATIENCE, left))
            except OSError:
                failed[source] += 1
                if source not in useful or failed[source] >= TRIES:
                    dropped.add(source)
                continue
            if data is None:
                continue
            if sha(data) != digest:
                stats["bad"] += 1
                dropped.add(source)
                continue
            store.put(data)
            useful.add(source)
            stats["chunks"] += 1
            return
        raise OSError(f"no source has chunk {digest[:12]}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, random.sample(manifest["chunks"], len(manifest["chunks"]))))
    return stats
