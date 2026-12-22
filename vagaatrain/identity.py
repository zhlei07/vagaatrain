"""ML-DSA-87 identities, signed requests and signed job documents.

Public keys are 2.5 KB, so nodes and join links use the key's SHA-256 fingerprint.
"""

import hashlib
import json
import os
import time
from base64 import b64decode, b64encode
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey, MLDSA87PublicKey

MAX_SKEW = 120  # seconds


class Identity:
    def __init__(self, path: Path):
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(MLDSA87PrivateKey.generate().private_bytes_raw())  # the 32-byte seed
        self._key = MLDSA87PrivateKey.from_seed_bytes(path.read_bytes())
        self.public = b64encode(self._key.public_key().public_bytes_raw()).decode()
        self.id = fingerprint(self.public)

    def sign(self, data: bytes) -> str:
        return b64encode(self._key.sign(data)).decode()


def fingerprint(public: str) -> str:
    return hashlib.sha256(b64decode(public, validate=True)).hexdigest()


def verify(public: str, data: bytes, sig: str) -> bool:
    try:
        key = MLDSA87PublicKey.from_public_bytes(b64decode(public, validate=True))
        key.verify(b64decode(sig, validate=True), data)
        return True
    except (InvalidSignature, ValueError):
        return False


def _message(path: str, stamp: str, body: bytes) -> bytes:
    return f"vagaatrain-request\n{path}\n{stamp}\n{hashlib.sha256(body).hexdigest()}".encode()


def sign_request(identity: Identity, path: str, body: bytes) -> dict:
    stamp = str(int(time.time()))
    return {
        "X-VT-Key": identity.public,
        "X-VT-Time": stamp,
        "X-VT-Sig": identity.sign(_message(path, stamp, body)),
    }


def check_request(headers, path: str, body: bytes) -> str | None:
    """Return the sender's node id, or None if the request is not authentic."""
    key, stamp, sig = (headers.get(h, "") for h in ("X-VT-Key", "X-VT-Time", "X-VT-Sig"))
    try:
        if abs(time.time() - int(stamp)) > MAX_SKEW:
            return None
    except ValueError:
        return None
    return fingerprint(key) if verify(key, _message(path, stamp, body), sig) else None


def seal(identity: Identity, doc: dict) -> dict:
    """Sign a job document. The exact signed text travels with the signature."""
    text = json.dumps(doc, sort_keys=True)
    return {"doc": text, "key": identity.public, "sig": identity.sign(b"vagaatrain-job\n" + text.encode())}


def unseal(coordinator_id: str, sealed: dict) -> dict:
    data = b"vagaatrain-job\n" + sealed["doc"].encode()
    if fingerprint(sealed["key"]) != coordinator_id or not verify(sealed["key"], data, sealed["sig"]):
        raise ValueError("job document is not signed by the coordinator in the join link")
    return json.loads(sealed["doc"])
