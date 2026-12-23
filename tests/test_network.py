"""Tests of the network without a server. They use real encrypted connections on this machine."""

import json
import threading
import time
import zlib

from concurrent.futures import Future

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


def test_records(tmp_path, monkeypatch):
    n, me, now = Network(start=1000, pow_bits=2), Identity(tmp_path / "k"), 1001
    assert (tmp_path / "k").stat().st_mode & 0o077 == 0
    raw = make_record(me, n, 0, "r", "unit", 3, {"x": 1})
    r = read_record(raw, n, 0, "r")
    assert r["node"] == me.id and r["body"] == {"x": 1}
    outer = json.loads(raw)
    changed = {**outer, "text": outer["text"].replace('"index": 3', '"index": 4')}
    lazy = next({**outer, "nonce": i} for i in range(99) if not identity.worked(identity.ticket(n, 0, "r", "unit", 3, me.public), i, 2 + identity.KINDS["unit"]))
    lazy["sig"] = me.sign(f"vagaatrain-record\n{lazy['nonce']}\n{lazy['text']}".encode())
    for bad in (json.dumps(changed), json.dumps(lazy), json.dumps({**outer, "more": 1}), "[]", "{}", "", "[" * 9000, "x" * 99999):
        assert read_record(bad, n, 0, "r") is None
    assert read_record(raw, n, 1, "r") is None and read_record(raw, n, 0, "other") is None and read_record(raw, Network(start=1001, pow_bits=2), 0, "r") is None
    assert read_record(make_record(me, n, 0, "r", "candidate", 1, {}), n, 0, "r") is None  # only one candidate each

    book = RecordBook(n)
    book.open(0, "r")
    assert book.add(raw, now) == "new" and book.add(raw, now) == "known"
    assert book.add(make_record(me, n, 0, "r", "unit", 3, {"x": 2}), now) == "known"  # the first statement counts
    monkeypatch.setattr(identity, "worked", lambda *_: pytest.fail("a second statement must be cheap to refuse"))
    assert book.add(json.dumps({"text": json.loads(raw)["text"].replace('"x": 1', '"x": 3'), "nonce": 0, "sig": ""}), now) == "known"
    monkeypatch.undo()
    wide = make_record(me, n, 0, "r", "unit", 5, {"x": 1})  # small here, but six times larger inside a reply
    for odd in ("\x01", "\u4e2d"):
        big = json.dumps({**json.loads(wide), "sig": odd * 9000}, ensure_ascii=False)
        assert not identity.fits(big) and book.add(big, now) == "bad"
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

    def ask(source, digest, _):
        if source == "dead":
            raise OSError
        return {"good": good.get(digest), "evil": b"poison", "empty": None}[source]

    mine = BlobStore(tmp_path / "mine")
    assert fetch(mine, manifest, ["dead", "evil", "empty", "good"], ask)["chunks"] == 5 and mine.assemble(manifest) == data
    with pytest.raises(OSError):
        fetch(BlobStore(tmp_path / "x"), manifest, ["dead", "evil", "empty"], ask)
    (tmp_path / "secret").write_text("x")
    assert good.get("../secret") is None and good.get(None) is None


def test_download_over_a_slow_relay(tmp_path):
    """The only source times out now and then. That must not end the download."""
    good, calls = BlobStore(tmp_path / "good"), []
    manifest = good.add(b"".join(bytes([i]) * CHUNK for i in range(6)))

    def ask(_, digest, __):
        calls.append(digest)
        if len(calls) in (5, 7):
            raise OSError("timeout")
        return good.get(digest)

    assert fetch(BlobStore(tmp_path / "mine"), manifest, ["author"], ask)["chunks"] == 6 and len(calls) == 8


def test_a_staller_cannot_hold_a_download(tmp_path):
    manifest, asked = BlobStore(tmp_path / "x").add(b"".join(bytes([i]) * CHUNK for i in range(8))), []

    def stall(_, __, left):
        asked.append(left)
        time.sleep(min(left, 0.3))
        raise OSError("timeout")

    began = time.time()
    with pytest.raises(OSError):
        fetch(BlobStore(tmp_path / "mine"), manifest, ["staller"], stall, 0.2)
    assert time.time() - began < 1 and len(asked) <= 4 and max(asked) <= 0.2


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
        self.commit({"model": self.store.add(b"031" + b"." * 1000), "parent": self.champion, "levels": {}, "data": None})

    def sit_exam(self):
        self.sat = True
        perfect = [[1, 9]] * len(self.exam().questions)
        self.reveal({"old": [[2, 9]] * len(perfect), "new": perfect})


def test_a_network_without_a_server(tmp_path, quick, monkeypatch):
    monkeypatch.setattr(node, "MARGIN", 0.5)
    monkeypatch.setattr(tasks, "grade_all", lambda t, texts, _: [x == "right" for x in texts])
    n = Network(start=int(time.time()) + 2, sample_seconds=6, train_seconds=4, exam_seconds=8, items=4, samples=2, units=3, pow_bits=0, per_level=4, beacon="test")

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
    forged = json.dumps({"text": "x"})
    a.book.items[identity.record_name(forged)] = {"kind": "unit", "raw": forged}
    b.sync(a.net.address)
    assert a.net.address in b.blocked and a.net.address not in b.peers and not b.book.ids()
    for x in (a, b):
        x.net.close()


@pytest.fixture
def alone(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks, "grade_all", lambda t, texts, _: [x == "right" for x in texts])
    x = Node(Network(start=int(time.time()), pow_bits=0, per_level=4, beacon="test"), tmp_path / "alone", (), "local", engine=Skill(), sandbox=object())
    x.open_round(0, "seed")
    x.ready()
    yield x
    x.net.close()


def model(store, skill, note=""):
    return {"model": store.add(b"%03d" % skill + note.encode().ljust(1000, b".")), "levels": {}}


def test_offers_from_peers_need_the_same_proof(alone):
    for i in range(12):  # equally strong models, again and again
        alone.heads = {"p": model(alone.store, 30, f"copy {i}")}
        alone.catch_up()
    assert alone.champion == node.BASE and alone.state["tries"] == 12
    better = model(alone.store, 90)
    useless = {f"x{i}": {"model": {**better["model"], "sha256": f"{i:064}", "size": 9**9}} for i in range(50)}
    alone.heads = {**useless, "p": better}  # offers that cannot fit do not hide the good one
    alone.catch_up()
    assert alone.champion == better["model"]["sha256"] and alone.state["tries"] == 0
    worse_elsewhere = {"gate": [True] * 100, "transfer": [False] * 100}
    assert rules.decide(alone.network, {"gate": [False] * 100, "transfer": [True] * 100}, {"x": worse_elsewhere}, 0.01)[0] is None


def test_a_broken_offer_does_not_discredit_the_model(alone):
    good = model(alone.store, 90)
    name = good["model"]["sha256"]
    alone.heads = {"liar": {"model": {**good["model"], "chunks": ["0" * 64]}}}
    alone.catch_up()
    assert alone.champion == node.BASE and name not in alone.rejected and not alone.heads
    alone.heads = {"liar": {"model": {**good["model"], "chunks": ["0" * 64]}}, "honest": good}
    alone.catch_up()
    assert alone.champion == name


def test_a_peer_cannot_make_us_ignore_a_record(alone, monkeypatch, tmp_path):
    raw = make_record(Identity(tmp_path / "x"), alone.network, 0, "seed", "unit", 0, {})
    name = identity.record_name(raw)

    def ask(peer, operation, *_):
        if operation == "sync":
            return json.dumps({"peers": [], "ids": [name], "head": None}).encode()
        return json.dumps([raw] if peer == "honest" else []).encode()

    monkeypatch.setattr(alone.net, "ask", ask)
    alone.sync("censor")
    assert name not in alone.refused and "censor" in alone.empty
    alone.sync("honest")
    assert alone.book.get(name) == raw


def test_units_cannot_crowd_out_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(RecordBook, "ROOM", {"unit": 2, "candidate": 1, "answers": 1})
    n = Network(start=1000, pow_bits=0)
    people = [Identity(tmp_path / str(i)) for i in range(3)]
    book = RecordBook(n, lambda node: node == people[2].id)
    book.open(0, "r")
    add = lambda who, kind, index=0: book.add(make_record(people[who], n, 0, "r", kind, index, {}), 1001)
    assert [add(0, "unit", i) for i in range(4)] == ["new", "new", "late", "late"]
    assert add(1, "candidate") == "new" and add(2, "unit") == "new"  # there is still room for good nodes
    exam = n.exam_begins(0)
    sheet = lambda who, now: book.add(make_record(people[who], n, 0, "r", "answers", 0, {}), now)
    assert sheet(1, exam - 1) == "early" and sheet(0, exam) == "late"  # before the exam, or without a candidate
    assert sheet(1, exam) == "new"


def test_a_stalled_reader_does_not_block_others(tmp_path):
    a = Net("a" * 64, tmp_path / "a", lambda o, *_: b"x" * CHUNK if o == "chunk" else b"news", "local")
    readers = [Net("a" * 64, tmp_path / f"r{i}", lambda *_: None, "local") for i in range(2)]

    async def stall(net):
        link = await net.endpoint.connect(net.parse(a.address), net.alpn)
        for _ in range(8):
            stream = await link.open_bi()
            await stream.send().write_all(b'["chunk", "x"]')
            await stream.send().finish()
        return link

    held = []
    for _ in range(6):  # asks for everything and reads nothing
        try:
            held.append(readers[0]._run(stall(readers[0]), 10))
        except OSError:
            pass  # one connection too many
    assert a.callers[readers[0].id][0] <= 4
    started = time.time()
    assert readers[1].ask(a.address, "sync") == b"news" and len(readers[1].ask(a.address, "chunk")) == CHUNK
    assert time.time() - started < 3
    for link in held:
        link.close(0, b"")
    for x in (a, *readers):
        x.close()


def exam_time(alone, monkeypatch):
    """Move the clock to the moment when the answers are due."""
    now, ahead = time.time, alone.network.answers_due(0) + 1 - time.time()
    monkeypatch.setattr(node.time, "time", lambda: now() + ahead)
    monkeypatch.setattr(alone.beacon, "at", lambda moment: "exam")


def test_useless_candidates_do_not_use_up_the_places(alone, monkeypatch, tmp_path):
    monkeypatch.setattr(node, "MAX_CONTENDERS", 2)
    exam_time(alone, monkeypatch)
    exam, book = alone.exam(), alone.book
    monkeypatch.setattr(book, "add", lambda raw: book.items.update({(r := read_record(raw, alone.network, 0, "seed"))["id"]: r}))
    good = model(alone.store, 90)["model"]
    for i in range(5):
        who = Identity(tmp_path / f"t{i}")
        engine = Skill()
        old = exam.write(engine, 8)
        engine.skill = 90
        sheet = {"old": old, "new": exam.write(engine, 8)}
        offer = {"model": good if i >= 3 else {**good, "chunks": ["0" * 64]}, "parent": node.BASE, "levels": {}}
        # Number 3 copies the commitment and the model of number 4.
        sealed = identity.commitment(Identity(tmp_path / "t4").id if i == 3 else who.id, "salt", offer)
        book.add(make_record(who, alone.network, 0, "seed", "candidate", 0, {"commit": sealed}))
        book.add(make_record(who, alone.network, 0, "seed", "answers", 0, {"file": alone.store.add(pack(sheet)), "offer": offer, "salt": "salt"}))
    alone.choose()
    assert alone.champion == good["sha256"] and +alone.credits == {who.id: 1}  # only the real author


def test_a_lucky_offer_has_to_pass_twice(alone, monkeypatch):
    results = iter([(None, {}), ("x", {}), (None, {})])  # the short exam, then one of two real ones
    monkeypatch.setattr(rules, "decide", lambda n, old, new, alpha: ((r := next(results))[0], {k: {} for k in new}))
    grades = iter([True, False] * 9)  # new, old
    monkeypatch.setattr(rules.Exam, "grade", lambda self, *_: {"gate": [next(grades)], "transfer": [True]})
    alone.heads = {"p": model(alone.store, 30, "lucky")}
    alone.catch_up()
    assert alone.champion == node.BASE and next(results, None) is None


def test_early_answers_are_checked_once(alone, monkeypatch, tmp_path):
    raw = make_record(Identity(tmp_path / "x"), alone.network, 0, "seed", "answers", 0, {})
    asked = []

    def ask(peer, operation, *_):
        asked.append(operation)
        return json.dumps({"peers": [], "ids": [identity.record_name(raw)], "head": None} if operation == "sync" else [raw]).encode()

    monkeypatch.setattr(alone.net, "ask", ask)
    for _ in range(3):
        alone.sync("p")
    assert asked.count("records") == 1


def test_models_we_left_behind_are_not_tested_again(alone, monkeypatch):
    old = model(alone.store, 50)
    alone.state["lineage"].append({"round": 0, "model": old["model"]["sha256"], "data": None})
    monkeypatch.setattr(alone, "test_head", lambda *_: pytest.fail("wasted work"))
    alone.heads = {"p": old}
    alone.catch_up()


def test_a_busy_node_still_looks_for_better_models(alone, monkeypatch):
    looks, clock = [], [0]
    monkeypatch.setattr(alone, "catch_up", lambda: looks.append(clock[0]))
    monkeypatch.setattr(type(alone.network), "round_at", lambda self, now: clock[0])
    alone.state["champion"] = model(alone.store, 50)["model"]
    alone.looked = True
    for clock[0] in range(1, 9):  # it never has time left at the end of a round
        alone.step()
    assert looks == [4, 8]  # after three rounds without a look


def hand_in(alone, who, offer, sheet):
    for kind, body in (("candidate", {"commit": identity.commitment(who.id, "s", offer)}), ("answers", {"file": alone.store.add(pack(sheet)), "offer": offer, "salt": "s", "at": who.id})):
        r = read_record(make_record(who, alone.network, 0, "seed", kind, 0, body), alone.network, 0, "seed")
        alone.book.items[r["id"]] = r


def test_waiting_for_strangers_does_not_delay_the_exam(alone, monkeypatch, tmp_path):
    exam_time(alone, monkeypatch)
    free = node.Background.WORKERS - node.Background.RESERVED  # more strangers than this have to queue, in a random order
    people = [Identity(tmp_path / f"m{i}") for i in range(free)]
    real, slow = alone.download, {p.id for p in people[1:]}

    def download(manifest, author=None, budget=0):
        if author in slow:
            time.sleep(2)
            raise OSError
        return real(manifest)

    monkeypatch.setattr(alone, "download", download)
    engine, exam = Skill(), alone.exam()
    old = exam.write(engine, 8)
    engine.skill = 90
    good = {"model": model(alone.store, 90)["model"], "parent": node.BASE, "levels": {}}
    for who in people:
        hand_in(alone, who, good, {"old": old, "new": exam.write(engine, 8)})
    monkeypatch.setattr(node, "MAX_CONTENDERS", 1)
    started = time.time()
    alone.choose()
    assert alone.champion == good["model"]["sha256"] and time.time() - started < 1.5


def test_waiting_for_strangers_does_not_delay_the_checking(alone, monkeypatch, tmp_path):
    alone.train = True
    fast = Identity(tmp_path / "fast")
    monkeypatch.setattr(alone, "download", lambda m, author=None, budget=0: alone.store.assemble(m) if author == fast.id else time.sleep(2))
    for i in range(6):
        who = fast if i == 0 else Identity(tmp_path / f"slow{i}")
        body = {"model": node.BASE, "file": alone.store.add(pack([[1, 9]])), "at": who.id}
        alone.book.add(make_record(who, alone.network, 0, "seed", "unit", 0, body))
    started = time.time()
    while (r := alone.next_unit()) is None:
        time.sleep(0.01)
    assert r["node"] == fast.id and time.time() - started < 1
    monkeypatch.setattr(node, "MAX_FAILED_STRANGERS", 1)
    alone.background.jobs[r["id"]] = Future()
    alone.background.jobs[r["id"]].set_exception(OSError())
    alone.check_unit(r)
    assert not alone.strikes[fast.id] and len(alone.units_to_check()) == 5  # missing files cost us nothing
    assert alone.background.jobs[r["id"]] is None and not alone.background.ready(r["id"])  # nothing is kept
    slow = alone.units_to_check()[0]["node"]
    alone.absent[slow] = 2
    assert slow not in {x["node"] for x in alone.units_to_check()}  # but they do not get endless attempts


def test_slow_offers_do_not_hide_a_good_one(alone, monkeypatch):
    good, real = model(alone.store, 90), alone.download
    monkeypatch.setattr(alone, "download", lambda m, author=None, budget=0: time.sleep(3) if (author or "").startswith("slow") else real(m))
    object.__setattr__(alone.network, "sample_seconds", 5)
    alone.heads = {f"slow{i}": {"model": {**good["model"], "sha256": f"{i:064}"}} for i in range(5)} | {"good": good}
    started = time.time()
    alone.catch_up()
    assert alone.champion == good["model"]["sha256"] and time.time() - started < 2.5


def test_strangers_leave_room_for_known_nodes():
    background, gate = node.Background(), threading.Event()
    started = [background.want(str(i), gate.wait) for i in range(10)]
    assert started == [True] * 6 + [False] * 4
    assert background.want("known", lambda: "x", True) and background.want("known", None, True)
    while not background.ready("known"):
        time.sleep(0.01)
    assert background.take("known") == "x"
    gate.set()


def test_nobody_can_choose_to_be_first(alone, tmp_path):
    for i in range(12):
        who = Identity(tmp_path / f"n{i}")
        alone.book.add(make_record(who, alone.network, 0, "seed", "unit", 0, {"model": node.BASE}))
    order = lambda: [r["node"] for r in alone.units_to_check()]
    first = order()
    assert len(first) == 12 and first == order()
    alone.lot = "another node or round"
    assert order() != first


def test_work_can_be_done_before_the_content_is_known(alone, monkeypatch):
    n, me = Network(start=1000, pow_bits=3), alone.identity
    nonce = identity.make_ticket(me, n, 0, "r", "candidate", 0)
    monkeypatch.setattr(identity, "work", lambda *_: pytest.fail("already done"))
    for body in ({"a": 1}, {"a": 2}):
        assert read_record(make_record(me, n, 0, "r", "candidate", 0, body, nonce=nonce), n, 0, "r")["body"] == body
    for number, seed, kind in ((1, "r", "candidate"), (0, "s", "candidate")):  # not for another round
        monkeypatch.setattr(identity, "worked", lambda text, x, bits, want=identity.ticket(n, 0, "r", "candidate", 0, me.public): text == want)
        assert read_record(make_record(me, n, number, seed, kind, 0, {}, nonce=nonce), n, number, seed) is None


def test_a_slow_trainer_still_hands_in_its_own_answers(alone, monkeypatch):
    exam_time(alone, monkeypatch)
    now, extra = node.time.time, [2 - alone.network.exam_seconds / 2]
    monkeypatch.setattr(node.time, "time", lambda: now() + extra[0])
    assert alone.network.exam_begins(0) < node.time.time() < alone.network.answers_due(0)
    write = rules.Exam.write

    def slow(self, *a):
        extra[0] += alone.network.exam_seconds * 0.3
        return write(self, *a)

    monkeypatch.setattr(rules.Exam, "write", slow)
    alone.mine, alone.salt, handed = {"model": model(alone.store, 90)["model"], "parent": node.BASE, "levels": {}}, "s", []
    monkeypatch.setattr(alone, "reveal", lambda sheets: handed.append(sheets) or True)
    alone.sit_exam()
    assert handed[0]["new"] and handed[0]["old"] is None
    monkeypatch.undo()


def test_refusing_a_record_costs_nothing(alone, monkeypatch):
    n, book, me = alone.network, alone.book, alone.identity
    record = lambda kind, x: make_record(me, n, 0, "seed", kind, 0, {"x": x})
    monkeypatch.setattr(identity, "verify", lambda *_: pytest.fail("expensive"))
    for x in range(3):
        assert book.add(record("answers", x)) == "early"
        assert book.add(record("answers", x), n.exam_begins(0)) == "late"  # no candidate
        assert book.add(record("unit", x), n.sampling_ends(0)) == "late"
        assert book.add(record("candidate", x), n.exam_begins(0)) == "late"
    monkeypatch.setitem(RecordBook.ROOM, "unit", 0)
    assert book.add(record("unit", 0)) == "late"
    for junk in ("", "[]", "{}", '{"text": "{}"}', "[" * 9000, json.dumps({"text": json.dumps({"key": me.public, "kind": [], "index": 0})})):
        assert book.add(junk) == "bad"
