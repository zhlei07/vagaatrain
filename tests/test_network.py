"""Tests of the network without a server. They use real encrypted connections on this machine."""

import json
import threading
import time
import zlib

import pytest

from vagaatrain import beacon, identity, node, rules, tasks
from vagaatrain.blobs import CHUNK, BlobStore, fetch, is_manifest
from vagaatrain.identity import Identity, RecordBook, make_record, read_record
from vagaatrain.net import Net
from vagaatrain.network import LIMITS, Network, parse_link, unpack
from vagaatrain.node import Node, pack


# ---- links ----------------------------------------------------------------------
def test_link_carries_the_rules():
    n = Network(start=5, name="x")
    assert parse_link(n.link(["a", "b"])) == (n, ["a", "b"])
    assert Network(start=6, name="x").id != n.id
    for bad in ("", "http://x", "vagaatrain://", "vagaatrain://%%%", n.link([])[:-9], "vagaatrain://" + "A" * 9000):
        with pytest.raises(ValueError):
            parse_link(bad)


@pytest.mark.parametrize("rule", [
    {"max_new": 10**9}, {"rank": 0}, {"alpha": 0.9}, {"units": True}, {"temperature": float("nan")}, {"model": "../../etc"}, {"model": "x"},
    {"revision": "main"}, {"beacon": "mine"}, {"start": "now"}, {"charter": "0" * 64}, {"protocol": 1},
])
def test_dangerous_or_foreign_rules_are_refused(rule):
    with pytest.raises(ValueError):
        Network(**rule)


def test_decompression_is_bounded():
    assert unpack(pack([1]), 100) == b"[1]"
    for bad in (zlib.compress(b"0" * 10**7), zlib.compress(b"abc")[:-3]):
        with pytest.raises(ValueError):
            unpack(bad, 1000)


# ---- randomness -------------------------------------------------------------------
REAL = (35051694, "ac27b50deb6c210d3a36500abe21c42463e3df6e314ea727f9a9579144fe29943ce9053a6ec2104607b7a6f95fd7ec14")


def test_only_real_public_randomness_is_accepted(monkeypatch):
    number, signature = REAL[0], bytes.fromhex(REAL[1])
    assert beacon.valid(number, signature)
    for n, s in ((number + 1, signature), (number, signature[:-1] + b"\0"), (number, b""), (number, b"\xc0" + bytes(47))):
        assert not beacon.valid(n, s)
    moment = beacon.GENESIS + 3 * (number - 1)
    assert beacon.round_for(moment) == number and beacon.round_for(moment + 0.1) == number + 1
    monkeypatch.setattr(beacon, "SERVERS", [])
    assert beacon.Beacon(ask_peers=lambda n: [b"lie"]).at(moment) is None
    assert beacon.Beacon(ask_peers=lambda n: [b"lie", signature]).at(moment) == "9611542d5c3fb7ab3ece4953ba400f4396532abb666a580b4600e86b25761130"


# ---- records ------------------------------------------------------------------------
@pytest.fixture
def quick(monkeypatch):
    for name in ("sample_seconds", "train_seconds", "exam_seconds"):
        monkeypatch.setitem(LIMITS, name, (1, 99))


def test_records(tmp_path):
    n, me, now = Network(start=1000, pow_bits=2), Identity(tmp_path / "k"), 1001
    assert (tmp_path / "k").stat().st_mode & 0o077 == 0
    raw = make_record(me, n, 0, "r", "unit", 3, {"x": 1})
    r = read_record(raw, n, 0, "r")
    assert r["node"] == me.id and r["body"] == {"x": 1}
    outer = json.loads(raw)
    changed = {**outer, "text": outer["text"].replace('"index": 3', '"index": 4')}
    lazy = next({**outer, "nonce": i} for i in range(99) if not identity.worked(outer["text"], i, 2))
    lazy["sig"] = me.sign(f"vagaatrain-record\n{lazy['nonce']}\n{lazy['text']}".encode())
    for bad in (json.dumps(changed), json.dumps(lazy), json.dumps({**outer, "more": 1}), "[]", "{}", "", "[" * 9000, "x" * 99999):
        assert read_record(bad, n, 0, "r") is None
    assert read_record(raw, n, 1, "r") is None and read_record(raw, n, 0, "other") is None and read_record(raw, Network(start=1001, pow_bits=2), 0, "r") is None
    assert read_record(make_record(me, n, 0, "r", "candidate", 1, {}), n, 0, "r") is None  # only one candidate each

    book = RecordBook(n)
    book.open(0, "r")
    assert book.add(raw, now) == "new" and book.add(raw, now) == "known"
    assert book.add(make_record(me, n, 0, "r", "unit", 3, {"x": 2}), now) == "known"  # the first statement counts
    late = make_record(me, n, 0, "r", "candidate", 0, {})
    assert book.add(late, n.exam_begins(0)) == "late" and book.add(late, n.exam_begins(0) - 1) == "new"
    book.open(1, "s")
    assert book.ids() == [] and book.add(raw, now) == "bad"


# ---- transport ------------------------------------------------------------------------
def test_download_survives_corrupt_and_dead_peers(tmp_path):
    good = BlobStore(tmp_path / "good")
    data = b"".join(bytes([i]) * CHUNK for i in range(4)) + b"tail"
    manifest = good.add(data)
    assert is_manifest(manifest, len(data)) and not is_manifest(manifest, len(data) - 1)
    for bad in (None, {}, {**manifest, "chunks": []}, {**manifest, "sha256": "../x"}, {**manifest, "size": True}):
        assert not is_manifest(bad, 1 << 40)

    def ask(source, digest):
        if source == "dead":
            raise OSError
        return {"good": good.get(digest), "evil": b"poison", "empty": None}[source]

    mine = BlobStore(tmp_path / "mine")
    assert fetch(mine, manifest, ["dead", "evil", "empty", "good"], ask)["chunks"] == 5 and mine.assemble(manifest) == data
    with pytest.raises(OSError):
        fetch(BlobStore(tmp_path / "x"), manifest, ["dead", "evil", "empty"], ask)
    (tmp_path / "secret").write_text("x")
    assert good.get("../secret") is None and good.get(None) is None


def test_encrypted_requests(tmp_path):
    def reply(operation, argument, caller):
        if operation == "crash":
            raise RuntimeError
        return {"big": b"x" * CHUNK, "who": caller.encode()}.get(operation)

    a, b, other = (Net(n * 64, tmp_path / k, reply, "local") for n, k in (("a", "a"), ("a", "b"), ("c", "c")))
    assert b.ask(a.address, "who") == b.id.encode()
    assert b.ask(a.address, "big") == b"x" * CHUNK
    assert b.ask(a.address, "nothing") is None
    with pytest.raises(OSError):
        b.ask(a.address, "crash", timeout=5)
    assert b.ask(a.address, "who") == b.id.encode()  # one bad request does not end the service
    with pytest.raises(OSError):
        other.ask(a.address, "who", timeout=5)  # another network
    with pytest.raises(OSError):
        b.ask("f" * 64 + "@" + a.address.split("@")[1], "who", timeout=3)  # someone else's identity
    for n in (a, b, other):
        n.close()


def test_strangers_cannot_send_us_to_their_own_relay():
    net = Net.__new__(Net)
    net.id, net.mode, net.relays = "0" * 64, "private", ["https://good.example"]
    who = "ae58ff8833241ac82d6ff7611046ed67b5072d142c588d0063e942d9a75502b6"
    assert net.parse(who + "@https://good.example")
    for place in ("https://evil.example", "https://good.example.evil.example", "https://good.example@evil.example", "10.0.0.1:22", "127.0.0.1:80", ""):
        with pytest.raises(ValueError):
            net.parse(f"{who}@{place}")
    net.mode = "local"
    with pytest.raises(ValueError):
        net.parse(who + "@10.0.0.1:22")


# ---- a whole network ----------------------------------------------------------------------
class Skill:
    """A stand-in for a language model. Its only weight is the share of questions it gets right."""

    vocab, eos = 10, 9

    def __init__(self):
        self.skill, self.prompts = 30, {}

    def encode(self, prompt):
        return [tasks.derive(prompt)]

    def decode(self, ids):
        return "right" if ids[0] == 1 else "wrong"

    def sample(self, prompts, seeds, *_):
        return [[1 if tasks.derive(p[0], s) % 100 < self.skill else 2, 9] for p, s in zip(prompts, seeds)]

    def check(self, prompts, answers, seeds, _):
        return [(int(a != b), 2, 2) for a, b in zip(self.sample(prompts, seeds), answers)]

    def train(self, *_, **__):
        self.skill += 40
        return [1.0, 0.5]

    def export_adapter(self):
        return b"%03d" % self.skill + b"." * 1000

    def base_adapter(self):
        return b"030" + b"." * 1000

    def load_adapter(self, data):
        self.skill = int(data[:3])


class Forger(Node):
    """Offers the unchanged model with a perfect answer sheet, and plants text in its units."""

    def produce(self, work):
        return [[1, 9] for _ in work]

    def make_candidate(self):
        self.trained = True
        self.mine = {"model": self.store.add(b"031" + b"." * 1000), "parent": self.champion, "levels": {}, "data": None}
        self.publish("candidate", 0, self.mine, float("inf"))

    def sit_exam(self):
        self.sat = True
        perfect = [[1, 9]] * len(self.exam().questions)
        self.publish("answers", 0, {"file": self.store.add(pack({"old": [[2, 9]] * len(perfect), "new": perfect}))}, float("inf"))


def test_a_network_without_a_server(tmp_path, quick, monkeypatch):
    monkeypatch.setattr(node, "MARGIN", 0.5)
    monkeypatch.setattr(tasks, "grade_all", lambda t, texts, _: [x == "right" for x in texts])
    n = Network(start=int(time.time()) + 2, sample_seconds=4, train_seconds=3, exam_seconds=6, items=4, samples=2, units=3, pow_bits=0, per_level=4, beacon="test")

    def make(kind, name, peers=(), train=False):
        return kind(n, tmp_path / name, peers, "local", train=train, engine=Skill(), sandbox=object())

    trainer = make(Node, "trainer", train=True)
    helper = make(Node, "helper", [trainer.net.address])
    forger = make(Forger, "forger", [helper.net.address], train=True)
    threads = [threading.Thread(target=x.run, args=(1,)) for x in (trainer, helper, forger)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(40)

    assert trainer.net.address in forger.peers  # found through the helper
    best = trainer.champion
    assert best != node.BASE and helper.champion == best  # both chose the trained model by themselves
    assert (tmp_path / "helper/model/adapter.safetensors").read_bytes().startswith(b"070")
    assert trainer.credits[helper.identity.id] >= 1 and not trainer.strikes[helper.identity.id]
    assert trainer.credits[forger.identity.id] == 0 and trainer.strikes[forger.identity.id] >= 1
    assert helper.strikes[forger.identity.id] >= 1  # the forged sheet was noticed

    late = make(Node, "late", [helper.net.address])  # joins afterwards and contributes nothing
    late.ready()
    late.number = 1
    late.sync(helper.net.address)
    late.catch_up()
    assert late.champion == best
    for x in (trainer, helper, forger, late):
        x.net.close()


def test_a_peer_with_forged_records_is_dropped(tmp_path):
    n = Network(start=int(time.time()), pow_bits=0, beacon="test")
    a, b = (Node(n, tmp_path / k, (), "local", engine=Skill(), sandbox=object()) for k in "ab")
    for x in (a, b):
        x.open_round(0, "seed")
        x.learn(a.net.address if x is b else b.net.address)
    a.book.items["f" * 64] = {"kind": "unit", "raw": "forged"}
    b.sync(a.net.address)
    assert a.net.address in b.blocked and a.net.address not in b.peers and not b.book.ids()
    for x in (a, b):
        x.net.close()
