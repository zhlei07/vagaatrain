"""Content-addressed chunk storage and swarm download (the ed2k/BitTorrent part)."""

import hashlib
import http.client
import random
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 1 << 20
PEER_DEADLINE = 30  # seconds for one chunk
ORIGIN_DEADLINE = 180
SLOW = 5  # a peer that takes this long to say "not here" is dropped
PEER_BUDGET = 120  # seconds to spend on peers per file before using only the origin
HEX = re.compile(r"^[0-9a-f]{64}$")


def _request(source: str, digest: str, deadline: float) -> bytes:
    """Get one chunk within a hard time limit, however slowly the other side trickles.

    http.client follows no redirects and uses no proxy, which is what we want with peers.
    """
    conn = http.client.HTTPConnection(source.removeprefix("http://"), timeout=5)
    conn.connect()
    sock = conn.sock

    def abort():
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    timer = threading.Timer(deadline, abort)
    timer.daemon = True
    timer.start()
    try:
        conn.request("GET", f"/chunk/{digest}")
        response = conn.getresponse()
        if response.status == 404:
            raise FileNotFoundError(digest)
        return response.read(CHUNK + 1)
    finally:
        timer.cancel()
        conn.close()
        sock.close()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BlobStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def get(self, digest: str) -> bytes | None:
        if not HEX.match(digest):
            return None
        path = self.root / digest
        return path.read_bytes() if path.exists() else None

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


def fetch(store: BlobStore, manifest: dict, peers: list[str], origin: str) -> dict:
    """Download missing chunks, peers first and the origin last. Returns source statistics.

    Every chunk is checked against the signed manifest, so a bad peer can waste
    one request but cannot alter the file. It is dropped after its first bad chunk.
    """
    stats = {"peers": 0, "origin": 0, "bad": 0}
    dropped: set[str] = set()
    give_up = time.monotonic() + PEER_BUDGET

    def one(digest: str):
        if store.get(digest) is not None:
            return
        for source in random.sample(peers, len(peers)) + [origin]:
            started = time.monotonic()
            if source in dropped or source != origin and started > give_up:
                continue
            try:
                data = _request(source, digest, ORIGIN_DEADLINE if source == origin else PEER_DEADLINE)
            except FileNotFoundError:
                if source != origin and time.monotonic() - started > SLOW:
                    dropped.add(source)
                continue  # the peer may simply not have this chunk yet
            except (OSError, http.client.HTTPException, ValueError):
                if source != origin:
                    dropped.add(source)  # unreachable, too slow or not speaking HTTP
                continue
            if sha(data) != digest:
                stats["bad"] += 1
                if source != origin:
                    dropped.add(source)
                continue
            store.put(data)
            stats["origin" if source == origin else "peers"] += 1
            return
        raise OSError(f"no source has chunk {digest[:12]}")

    order = random.sample(manifest["chunks"], len(manifest["chunks"]))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, order))
    return stats
