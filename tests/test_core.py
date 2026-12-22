"""Fast tests. None of these load a language model."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import torch

from vagaatrain import tasks
from vagaatrain.blobs import CHUNK, BlobStore, fetch
from vagaatrain.coordinator import Config, Coordinator, select, serve, sign_test
from vagaatrain.engine import choose, public_gumbel
from vagaatrain.identity import Identity, check_request, seal, sign_request, unseal
from vagaatrain.worker import ChunkHandler, parse_link


def chunk_server(store):
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (ChunkHandler,), {"store": store}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


class FakeEngine:
    vocab, eos = 100, 99


@pytest.fixture
def coordinator(tmp_path):
    c = Coordinator(tmp_path / "c", Config(units=2, items=2, samples=1), FakeEngine())
    c.state["adapter"] = c.store.add(b"weights")
    c.publish("sampling")
    server = serve(c, "127.0.0.1", 0)
    c.url = f"http://127.0.0.1:{server.server_port}"
    yield c
    server.shutdown()


def post(c, node, path, data, headers=None):
    body = json.dumps(data).encode()
    request = urllib.request.Request(c.url + path, body, headers or sign_request(node, path, body))
    with urllib.request.urlopen(request, timeout=5) as r:
        return json.loads(r.read())


# ---- identity -----------------------------------------------------------------
def test_request_signature(tmp_path):
    node = Identity(tmp_path / "a")
    headers = sign_request(node, "/submit", b"body")
    assert check_request(headers, "/submit", b"body") == node.id
    assert check_request(headers, "/submit", b"other") is None
    assert check_request(headers, "/lease", b"body") is None
    assert check_request({}, "/submit", b"body") is None
    assert check_request(headers | {"X-VT-Time": str(int(time.time()) - 9999)}, "/submit", b"body") is None
    assert (tmp_path / "a").stat().st_mode & 0o077 == 0
    assert Identity(tmp_path / "a").id == node.id


def test_job_must_come_from_the_linked_coordinator(tmp_path):
    real, fake = Identity(tmp_path / "a"), Identity(tmp_path / "b")
    sealed = seal(real, {"round": 1})
    assert unseal(real.id, sealed) == {"round": 1}
    with pytest.raises(ValueError):
        unseal(real.id, seal(fake, {"round": 1}))
    with pytest.raises(ValueError):
        unseal(real.id, sealed | {"doc": '{"round": 2}'})


def test_link():
    assert parse_link("vagaatrain://h:1/" + "a" * 64) == ("http://h:1", "a" * 64)
    for bad in ("http://h:1/" + "a" * 64, "vagaatrain://h:1", "vagaatrain://h:1/short"):
        with pytest.raises(ValueError):
            parse_link(bad)


# ---- swarm ----------------------------------------------------------------------
def test_swarm_uses_peers_and_survives_a_corrupt_one(tmp_path):
    origin, good, evil, mine = (BlobStore(tmp_path / n) for n in ("origin", "good", "evil", "mine"))
    data = b"".join(bytes([i]) * CHUNK for i in range(6)) + b"tail"
    manifest = origin.add(data)
    good.add(data)
    for c in manifest["chunks"]:
        (evil.root / c).write_bytes(b"poison")
    stats = fetch(mine, manifest, [chunk_server(evil), chunk_server(good)], chunk_server(origin))
    assert mine.assemble(manifest) == data
    assert stats["peers"] == 7 and stats["origin"] == 0
    with pytest.raises(OSError):
        fetch(BlobStore(tmp_path / "x"), manifest, [chunk_server(evil)], chunk_server(evil))


def test_blob_paths_cannot_escape(tmp_path):
    (tmp_path / "secret").write_text("x")
    store = BlobStore(tmp_path / "s")
    assert store.get("../secret") is None and store.get("a" * 63) is None


# ---- tasks ------------------------------------------------------------------------
def test_tasks_are_deterministic_and_programs_are_right():
    for family in tasks.TRAIN_FAMILIES | tasks.TRANSFER_FAMILIES:
        for level in range(1, tasks.LEVELS + 1):
            assert tasks.generate(family, level, 7) == tasks.generate(family, level, 7)
    for seed in range(100):  # our own generated programs, so running them is safe
        t = tasks.generate("program", 1 + seed % 5, seed)
        out = []
        exec(t.prompt.split("```python\n")[1].split("```")[0], {"print": out.append, "range": range})
        assert str(out[0]) == t.answer


@pytest.mark.parametrize("text,ok", [
    (r"so \(\boxed{12}\).", True), (r"\boxed{12} is it, after 3 steps", True), ("The result is 12.", True),
    ("it is $12.00", True), ("18 - 6 = 12", True), (r"\boxed{\$12}", True), (r"12, no: \boxed{13}", False),
    ("The result is -12", False), ("12 or 13", False), ("112", False), ("0.12", False), ("", False), (r"\boxed{}", False),
])
def test_grade(text, ok):
    assert tasks.grade(text, "12") is ok


def test_grade_negative_and_thousands():
    assert tasks.grade("= -5", "-5") and not tasks.grade("= 5", "-5")
    assert tasks.grade("= 1,250", "1250")


# ---- sampling -----------------------------------------------------------------------
def test_public_noise_samples_the_right_distribution():
    n = 40000
    logits = torch.tensor([2.0, 1.0, 0.0] + [-20.0] * 60).repeat(n, 1)
    picked = choose(logits, torch.arange(n), torch.full((n,), 3), 1.0)
    want = torch.softmax(logits[0], 0)[:3]
    got = torch.stack([(picked == i).float().mean() for i in range(3)])
    assert torch.allclose(got, want, atol=0.012)
    assert torch.equal(picked, choose(logits, torch.arange(n), torch.full((n,), 3), 1.0))


def test_public_noise_is_finite_and_varies():
    ids = torch.arange(200000)
    g = public_gumbel(torch.tensor(5), torch.tensor(1), ids)
    assert g.isfinite().all()
    assert not torch.equal(g, public_gumbel(torch.tensor(5), torch.tensor(2), ids))
    assert not torch.equal(g, public_gumbel(torch.tensor(6), torch.tensor(1), ids))


# ---- decisions -----------------------------------------------------------------------
def test_sign_test():
    assert sign_test(0, 0) == 1 and sign_test(5, 5) > 0.5
    assert sign_test(5, 0) == pytest.approx(1 / 32)


def test_select():
    def s(task, ok, *ids):
        return {"task": task, "correct": ok, "completion": list(ids)}

    out = select([s("a", True, 1), s("a", True, 1), s("a", True, 1, 2), s("a", True, 1, 2, 3), s("a", False, 9),
                  s("easy", True, 4), s("easy", True, 5), s("bad", False, 6)])
    assert [(x["task"], x["completion"]) for x in out] == [("a", [1]), ("a", [1, 2]), ("easy", [4])]


# ---- HTTP protocol ---------------------------------------------------------------------
def test_lease_and_submit_rules(coordinator, tmp_path):
    a, b = Identity(tmp_path / "a"), Identity(tmp_path / "b")
    unit = post(coordinator, a, "/lease", {"round": 0})["unit"]
    assert post(coordinator, a, "/lease", {"round": 0})["unit"] == unit  # same unit, no hoarding
    assert post(coordinator, a, "/lease", {"round": 5})["unit"] is None
    good = {"round": 0, "unit": unit["id"], "completions": [[1, 99], [2, 99]]}
    assert post(coordinator, b, "/submit", good)["result"] == "not your unit"
    for bad in ([[1]], [[1], []], [[1], [100]], [[1], [-1]], [[1], [True]], [[1], ["x"]], "no", [[1], [1] * 999]):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(coordinator, a, "/submit", good | {"completions": bad})
        assert e.value.code == 400
    assert post(coordinator, a, "/submit", good)["result"] == "queued"
    assert post(coordinator, a, "/submit", good)["result"] == "not your unit"  # no replay


def test_unproven_node_cannot_flood_the_verifier(coordinator, tmp_path):
    a = Identity(tmp_path / "a")
    unit = post(coordinator, a, "/lease", {"round": 0})["unit"]
    post(coordinator, a, "/submit", {"round": 0, "unit": unit["id"], "completions": [[1], [1]]})
    assert post(coordinator, a, "/lease", {"round": 0})["unit"] is None
    coordinator.credits[a.id] = 1
    assert post(coordinator, a, "/lease", {"round": 0})["unit"]
    coordinator.banned.add(a.id)
    assert coordinator.judge(unit["id"], [[1], [1]]) == [] and coordinator.units[unit["id"]]["state"] == "rejected"


def test_expired_lease_goes_to_another_node(coordinator, tmp_path):
    a, b = Identity(tmp_path / "a"), Identity(tmp_path / "b")
    unit = post(coordinator, a, "/lease", {"round": 0})["unit"]
    coordinator.units[unit["id"]]["deadline"] = 0
    assert post(coordinator, b, "/lease", {"round": 0})["unit"] == unit


def test_unsigned_and_banned_nodes_are_refused(coordinator, tmp_path):
    a = Identity(tmp_path / "a")
    with pytest.raises(urllib.error.HTTPError) as e:
        post(coordinator, a, "/lease", {"round": 0}, headers={"X-VT-Key": a.public})
    assert e.value.code == 401
    coordinator.banned.add(a.id)
    with pytest.raises(urllib.error.HTTPError) as e:
        post(coordinator, a, "/lease", {"round": 0})
    assert e.value.code == 403


def test_peer_address_is_observed_not_claimed(coordinator, tmp_path):
    a, b = Identity(tmp_path / "a"), Identity(tmp_path / "b")
    post(coordinator, a, "/peers", {"port": 5000, "host": "victim.example"})
    post(coordinator, a, "/peers", {"port": 22})
    assert post(coordinator, b, "/peers", {"port": 5001})["peers"] == ["http://127.0.0.1:5000"]
