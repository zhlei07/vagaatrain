"""Content-addressed chunk storage and swarm download (the ed2k/BitTorrent part)."""

import hashlib
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 1 << 20
HEX = re.compile(r"^[0-9a-f]{64}$")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# Peers are untrusted: never follow their redirects, never go through a proxy.
_opener = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))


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

    def one(digest: str):
        if store.get(digest) is not None:
            return
        for source in random.sample(peers, len(peers)) + [origin]:
            if source in dropped:
                continue
            try:
                with _opener.open(f"{source}/chunk/{digest}", timeout=20) as r:
                    data = r.read(CHUNK + 1)
            except OSError:
                continue  # the peer may simply not have this chunk yet
            if sha(data) != digest:
                stats["bad"] += 1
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
