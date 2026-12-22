"""Public randomness that nobody can know in advance, from the drand network.

About twenty independent organisations sign a round number together every three seconds.
The signature is the randomness. It can be checked against a fixed public key, so it does
not matter who delivers it: another node is as good as the official server.
"""

import hashlib
import json
import math
import threading
import urllib.request

CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"  # "quicknet"
PUBLIC_KEY = bytes.fromhex(
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d106451"
    "0d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
)
GENESIS, PERIOD = 1692803367, 3
SERVERS = ["https://api.drand.sh", "https://api2.drand.sh", "https://api3.drand.sh", "https://drand.cloudflare.com"]
DOMAIN = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"


def round_for(moment: float) -> int:
    """The first drand round that is published at this moment or later."""
    return max(1, math.ceil((moment - GENESIS) / PERIOD) + 1)


def valid(number: int, signature: bytes) -> bool:
    from py_ecc.bls.g2_primitives import subgroup_check
    from py_ecc.bls.hash_to_curve import hash_to_G1
    from py_ecc.bls.point_compression import decompress_G1, decompress_G2
    from py_ecc.optimized_bls12_381 import FQ12, G2, is_inf, neg, pairing

    try:
        if len(signature) != 48:
            return False
        key = decompress_G2((int.from_bytes(PUBLIC_KEY[:48], "big"), int.from_bytes(PUBLIC_KEY[48:], "big")))
        point = decompress_G1(int.from_bytes(signature, "big"))
        if is_inf(point) or not subgroup_check(point):
            return False
        message = hash_to_G1(hashlib.sha256(number.to_bytes(8, "big")).digest(), DOMAIN, hashlib.sha256)
        return pairing(G2, point) * pairing(neg(key), message) == FQ12.one()
    except Exception:  # malformed points raise many kinds of errors
        return False


def _from_server(server: str, number: int) -> bytes:
    request = urllib.request.Request(f"{server}/{CHAIN}/public/{number}", headers={"User-Agent": "vagaatrain"})
    with urllib.request.urlopen(request, timeout=8) as r:
        return bytes.fromhex(json.loads(r.read(4096))["signature"])


class Beacon:
    def __init__(self, kind: str = "drand", ask_peers=lambda number: []):
        self.kind, self.ask_peers = kind, ask_peers
        self.known: dict[int, bytes] = {}
        self.lock = threading.Lock()

    def signature(self, number: int) -> bytes | None:
        """Only what we already have. Used to answer other nodes."""
        return self.known.get(number)

    def at(self, moment: float) -> str | None:
        """Randomness for a moment, or None if it cannot be had yet."""
        number = round_for(moment)
        if self.kind == "test":
            return hashlib.sha256(b"insecure%d" % number).hexdigest()
        with self.lock:
            if number not in self.known:
                found = next((s for s in self._offers(number) if valid(number, s)), None)
                if found is None:
                    return None
                self.known[number] = found
                for old in sorted(self.known)[:-50]:
                    del self.known[old]
            return hashlib.sha256(self.known[number]).hexdigest()

    def _offers(self, number: int):
        yield from self.ask_peers(number)  # peers first: it is private and spares the servers
        for server in SERVERS:
            try:
                yield _from_server(server, number)
            except (OSError, ValueError, KeyError, TypeError):
                continue
