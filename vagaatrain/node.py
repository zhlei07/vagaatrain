"""A node. Every node is equal: it works, checks, and decides for itself.

A round has three phases, set by the clock in the network's rules:
  sampling  public randomness gives every node its own tasks; nodes publish their answers
  training  nodes with --train check those answers, train on them and publish a candidate
  exam      new randomness makes the questions; candidates publish their answers; every
            node checks them and switches to the strongest model that is proven better
"""

import gzip
import json
import random
import secrets
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from . import rules, tasks
from .beacon import Beacon
from .blobs import BlobStore, fetch, is_digest, is_manifest
from .identity import KINDS, Identity, RecordBook, commitment, make_record, make_ticket, record_name, work_seconds
from .idle import may_work
from .net import Net
from .network import Network, unpack

BASE = "base"  # the name of the original, untrained model
MAX_CONTENDERS = 8
MAX_ENTRIES = 64  # candidates we try to download in a round
MAX_FAILED_STRANGERS = 20  # bad units from unknown nodes we check per round before ignoring the rest
MAX_PEERS = 256
STRIKES = 2
MARGIN = 10  # seconds for a record to spread before its deadline
LR, EPOCHS, BATCH, KEEP_ROUNDS = 1e-4, 2, 16, 3  # a trainer's own choice, not a rule of the network


def pack(data) -> bytes:
    return gzip.compress(json.dumps(data).encode(), mtime=0)


class Background:
    """Downloads that run beside the main work, so that waiting for a stranger never delays it."""

    WORKERS, RESERVED = 8, 2  # some are only for nodes that have done good work before

    def __init__(self):
        self.pool, self.lock = ThreadPoolExecutor(self.WORKERS), threading.Lock()
        self.active, self.jobs = 0, {}

    def want(self, key: str, job, known: bool = False) -> bool:
        """Start a job unless it was started before. False if no worker is free for it."""
        with self.lock:
            if key in self.jobs:
                return True
            if self.active >= self.WORKERS - (0 if known else self.RESERVED):
                return False
            self.active += 1
            self.jobs[key] = future = self.pool.submit(job)
        future.add_done_callback(self._finished)
        return True

    def _finished(self, _):
        with self.lock:
            self.active -= 1

    def ready(self, key: str) -> bool:
        job = self.jobs.get(key)
        return job is not None and job.done()

    def take(self, key: str):
        """The result, or the error, of a job. It is not kept, but the job will not run again."""
        job, self.jobs[key] = self.jobs[key], None
        return job.result()


class Node:
    def __init__(self, network: Network, home: Path, peers=(), mode="private", relays=None, train=False, idle_after=0.0, batch=64, device=None, engine=None, sandbox=None):
        self.network, self.home, self.train, self.idle_after, self.batch, self.device = network, Path(home), train, idle_after, batch, device
        self.home.mkdir(parents=True, exist_ok=True)
        self.identity = Identity(self.home / "node.key")
        self.name = self.identity.id[:8]
        self.store = BlobStore(self.home / "chunks")
        self.engine, self.sandbox, self.loaded = engine, sandbox, None
        self.state_path = self.home / f"state-{network.id[:16]}.json"
        self.state = {"champion": None, "levels": rules.clean_levels(None), "lineage": [], "credits": {}, "strikes": {}, "peers": [], "used": [-1, 0], "data": [], "tries": 0}
        if self.state_path.exists():
            self.state |= json.loads(self.state_path.read_text())
        self.credits, self.strikes = Counter(self.state["credits"]), Counter(self.state["strikes"])
        self.book, self.lock = RecordBook(network, lambda node: self.credits[node] > 0), threading.Lock()
        self.beacon = Beacon(network.beacon, self._beacon_from_peers)
        self.peers: dict[str, float] = {}  # address -> last time it answered
        self.blocked, self.refused, self.empty = set(), set(), set()
        self.early: set[str] = set()  # valid answers that came before the exam; ask again when it begins
        self.heads: dict[str, dict] = {}  # address -> the model that peer uses
        self.rejected = set()
        self.number = -1
        self.failed_strangers, self.unit_seconds = 0, 0.0
        self.looked, self.skipped = True, 0  # whether we looked for better models this round
        self.background, self.feeding = Background(), threading.Lock()
        self.tickets, self.stamper = {}, ThreadPoolExecutor(1)  # proof of work done in advance
        self.net = Net(network.id, self.home / "transport.key", self.answer, mode, relays)
        for address in [*peers, *self.state["peers"]]:
            self.learn(address)

    # ---- small things ---------------------------------------------------------
    def log(self, event: str, **data):
        with open(self.home / "ledger.jsonl", "a") as f:
            f.write(json.dumps({"time": round(time.time(), 1), "round": self.number, "event": event, **data}) + "\n")
        sys.stdout.write(f"[{self.name}] {event} " + " ".join(f"{k}={v}" for k, v in data.items()) + "\n")
        sys.stdout.flush()

    def save(self):
        with self.lock:
            best = sorted(self.peers, key=self.peers.get, reverse=True)[:32]
        self.state |= {"credits": dict(self.credits), "strikes": dict(self.strikes), "peers": best}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_path)

    @property
    def champion(self) -> str:
        return self.state["champion"]["sha256"] if self.state["champion"] else BASE

    def link(self) -> str:
        with self.lock:
            others = sorted(self.peers, key=self.peers.get, reverse=True)[:3]
        return self.network.link([self.net.address, *others])

    # ---- peers ------------------------------------------------------------------
    def learn(self, address):
        try:
            if isinstance(address, str) and len(address) < 300 and address not in self.blocked:
                self.net.parse(address)
                with self.lock:
                    if len(self.peers) < MAX_PEERS:
                        self.peers.setdefault(address, 0.0)
        except ValueError:
            pass  # for example a relay that is not on our list

    def some_peers(self, count: int) -> list[str]:
        with self.lock:
            return random.sample(list(self.peers), min(count, len(self.peers)))

    def answer(self, operation: str, argument, caller: str) -> bytes | None:
        """Reply to a peer. Everything here is public and read-only."""
        if operation == "sync":
            if str(argument["address"]).partition("@")[0] == caller:
                self.learn(argument["address"])
            ids = self.book.ids() if argument["round"] == self.book.number else []
            champion = self.state["champion"] and {"model": self.state["champion"], "levels": self.state["levels"]}
            return json.dumps({"peers": self.some_peers(8), "ids": ids, "head": champion}).encode()
        if operation == "records" and isinstance(argument, list):
            return json.dumps([r for r in map(self.book.get, argument[:16]) if r]).encode()
        if operation == "chunk":
            return self.store.get(argument)
        if operation == "beacon":
            return self.beacon.signature(argument)

    def _beacon_from_peers(self, number: int):
        for peer in self.some_peers(3):
            try:
                if data := self.net.ask(peer, "beacon", number, 10):
                    yield data
            except OSError:
                continue

    def sync(self, peer: str):
        """Exchange news with one peer."""
        number = self.book.number
        try:
            reply = rules.load_json(self.net.ask(peer, "sync", {"address": self.net.address, "round": number}, 20) or b"")
            if not isinstance(reply, dict) or not all(isinstance(reply.get(k), list) for k in ("peers", "ids")):
                raise ValueError
            with self.lock:
                self.peers[peer] = time.time()
            for address in reply["peers"][:8]:
                self.learn(address)
            head = reply.get("head")
            if isinstance(head, dict) and is_manifest(head.get("model"), 1 << 32):
                self.heads[peer] = head
            if peer in self.empty:
                return
            skip = self.refused | (self.early if time.time() < self.network.exam_begins(number) else set())
            missing = [i for i in reply["ids"][: RecordBook.MOST] if is_digest(i) and i not in skip and self.book.get(i) is None]
            for i in range(0, len(missing), 16):
                records = rules.load_json(self.net.ask(peer, "records", missing[i : i + 16], 20) or b"")
                if not isinstance(records, list):
                    raise ValueError
                asked = set(missing[i : i + 16])
                for raw in records[:16]:
                    record_id = record_name(raw)
                    if record_id not in asked:
                        raise ValueError
                    asked.remove(record_id)
                    result = self.book.add(raw)
                    if self.book.number != number:
                        return  # a new round began meanwhile
                    if result == "bad":
                        raise ValueError
                    if result == "early":
                        self.early.add(record_id)
                    if result in ("known", "late"):
                        self.refused.add(record_id)  # we saw it ourselves and do not need it
                if asked:  # it advertises what it does not deliver; others may still have it
                    self.empty.add(peer)
                    return
        except OSError:
            with self.lock:
                if self.peers.get(peer, 0) < time.time() - 3600 and len(self.peers) > 8:
                    self.peers.pop(peer, None)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):  # it sends nonsense or forged records
            self.blocked.add(peer)
            with self.lock:
                self.peers.pop(peer, None)

    def gossip(self, every: float):
        while True:
            with self.lock:
                good = [p for p, seen in self.peers.items() if seen > time.time() - 600]
            # Mostly peers that answer, so that a list full of dead addresses cannot isolate us.
            for peer in {*random.sample(good, min(2, len(good))), *self.some_peers(1 if good else 3)}:
                try:
                    self.sync(peer)
                except Exception as e:
                    print(f"[{self.name}] sync failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(every * random.uniform(0.7, 1.3))

    def publish(self, kind: str, index: int, body: dict, deadline: float) -> bool:
        early = self.tickets.pop(kind, None)
        nonce = early.result() if early else None
        if time.time() > deadline:
            return False
        raw = make_record(self.identity, self.network, self.number, self.random, kind, index, body | {"at": self.net.address}, deadline, nonce)
        return raw is not None and self.book.add(raw) == "new"

    def download(self, manifest: dict, author: str | None = None, budget: float = 120) -> bytes:
        if author:
            self.learn(author)
        first = [author] if author in self.peers else []
        sources = first + [p for p in self.some_peers(12) if p != author]
        fetch(self.store, manifest, sources, lambda peer, digest: self.net.ask(peer, "chunk", digest, min(60, max(5, budget))), max(5, budget))
        return self.store.assemble(manifest)

    # ---- models -------------------------------------------------------------------
    def ready(self):
        if self.engine is None:
            from .engine import Engine

            print(f"[{self.name}] loading {self.network.model}", flush=True)
            self.engine = Engine(self.network.model, self.network.revision, self.device, self.network.rank)
        if self.sandbox is None:
            from .sandbox import Sandbox

            self.sandbox = Sandbox()
        if not hasattr(self, "base"):
            self.base = self.engine.base_adapter()

    def load(self, manifest: dict | None, author: str | None = None, budget: float = 120):
        name = manifest["sha256"] if manifest else BASE
        if self.loaded != name:
            self.loaded = None
            self.engine.load_adapter(self.download(manifest, author, budget) if manifest else self.base)
            self.loaded = name

    def fits(self, manifest) -> bool:
        return is_manifest(manifest, len(self.base) + 65536)

    def adopt(self, manifest: dict, levels, how: dict, data: dict | None = None):
        """Switch to a model and keep it for this machine's owner, usable offline."""
        weights = self.store.assemble(manifest)
        self.state |= {"champion": manifest, "levels": rules.clean_levels(levels), "tries": 0}
        self.state["lineage"] = (self.state["lineage"] + [{"round": self.number, "model": manifest["sha256"], "data": data, **how}])[-200:]
        folder = self.home / "model"
        folder.mkdir(exist_ok=True)
        about = {"model": self.network.model, "revision": self.network.revision, "rank": self.network.rank, "round": self.number, "adapter": manifest}
        for name, content in (("adapter.safetensors", weights), ("job.json", json.dumps(about).encode())):
            tmp = folder / (name + ".tmp")
            tmp.write_bytes(content)
            tmp.replace(folder / name)
        self.log("adopted", model=manifest["sha256"][:8], **how)
        self.save()

    # ---- sampling -------------------------------------------------------------------
    def make_unit(self) -> bool:
        used_round, used = self.state["used"]
        index = used if used_round == self.number else 0
        end = self.network.sampling_ends(self.number) - MARGIN
        if index >= self.network.units or time.time() + self.unit_seconds >= end:
            return False
        started = time.time()
        self.load(self.state["champion"])
        work = rules.unit_work(self.network, self.random, self.identity.id, index, self.state["levels"])
        answers = self.produce(work)
        # The levels travel with the unit. If checkers used their own idea of them, a peer that
        # lied to us about the levels could make honest work look forged.
        body = {"model": self.champion, "levels": self.state["levels"], "file": self.store.add(pack(answers))}
        sampled = time.time() - started
        self.state["used"] = [self.number, index + 1]
        sent = self.publish("unit", index, body, end)
        self.unit_seconds = time.time() - started
        self.log("unit", index=index, tokens=sum(map(len, answers)), seconds=round(sampled, 1), sent=sent)
        if sent and self.train:
            self.samples += rules.judge_unit(self.network, self.engine, self.sandbox, work, answers)[0]
        return True

    def produce(self, work) -> list[list[int]]:
        n = self.network
        return self.engine.sample([self.engine.encode(t.prompt) for t, _ in work], [s for _, s in work], n.max_new, n.temperature, self.batch)

    # ---- training -------------------------------------------------------------------
    def units_to_check(self) -> list[dict]:
        """Known good nodes first, then strangers in random order with one unit each at a time.

        The order comes from a secret of this node. With public randomness, somebody could try
        many identities until they have one that comes first.
        """
        waiting = [r for r in self.book.of("unit") if r["id"] not in self.judged and r["node"] != self.identity.id and self.strikes[r["node"]] < STRIKES and self.absent[r["node"]] < 2 and r["body"].get("model") == self.champion]
        known = sorted((r for r in waiting if self.credits[r["node"]]), key=lambda r: (-self.credits[r["node"]], r["id"]))
        strangers = {r["node"]: r for r in sorted(waiting, key=lambda r: tasks.derive(self.lot, r["id"])) if not self.credits[r["node"]]}
        if self.failed_strangers >= MAX_FAILED_STRANGERS:
            strangers = {}
        return known + sorted(strangers.values(), key=lambda r: tasks.derive(self.lot, r["node"]))

    def next_unit(self) -> dict | None:
        """The next unit that is already here."""
        self.feed()
        return next((r for r in self.units_to_check() if self.background.ready(r["id"])), None)

    def get_unit(self, body: dict):
        limit = self.network.items * self.network.samples * self.network.max_new * 8 + 1000
        if not is_manifest(body.get("file"), limit):
            raise ValueError("bad manifest")
        return self.download(body["file"], body.get("at"), 30), limit  # small until it is unpacked

    def feed(self):
        """Start the downloads that the current phase needs."""
        with self.feeding:
            n, now, number = self.network, time.time(), self.number
            if number < 0 or n.round_at(now) != number:
                return
            if now < n.exam_begins(number):
                if self.train:
                    for r in self.units_to_check()[:16]:  # not far ahead of the checking
                        self.background.want(r["id"], lambda r=r: self.get_unit(r["body"]), bool(self.credits[r["node"]]))
            elif self.exam() is not None:
                for r, sheet in self.entries()[:MAX_ENTRIES]:
                    known = r["node"] == self.identity.id or bool(self.credits[r["node"]])
                    self.background.want(r["id"], lambda r=r, sheet=sheet: self.get_candidate(r, sheet), known)

    def keep_feeding(self):
        while True:
            try:
                self.feed()
            except Exception as e:
                print(f"[{self.name}] download failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(1)

    def check_unit(self, r: dict):
        self.judged.add(r["id"])
        n, body, node = self.network, r["body"], r["node"]
        samples, match, why = [], 0.0, "checked"
        try:
            answers = rules.load_json(unpack(*self.background.take(r["id"])))
            if not rules.valid_answers(answers, n.items * n.samples, self.engine, n.max_new):
                raise ValueError("bad answers")
            self.load(self.state["champion"])
            work = rules.unit_work(n, self.random, node, r["index"], rules.clean_levels(body.get("levels")))
            samples, match = rules.judge_unit(n, self.engine, self.sandbox, work, answers)
        except OSError:
            why = "unavailable"
        except Exception as e:
            why = f"malformed ({type(e).__name__})"
        if samples:
            self.credits[node] += 1
            self.samples += [s | {"node": node} for s in samples]
        else:
            if why == "unavailable":
                self.absent[node] += 1
            else:  # an honest node would never send this
                self.failed_strangers += not self.credits[node]
                self.strikes[node] += 1
        self.log("check", node=node[:8], ok=bool(samples), match=round(match, 3), why=why, strikes=self.strikes[node])

    def make_candidate(self):
        self.trained = True
        n, number = self.network, self.number
        early = self.tickets.get("candidate")
        ready_by = n.exam_begins(number) - 2 * MARGIN - (0 if early and early.done() else work_seconds(n.pow_bits + KINDS["candidate"]))
        while time.time() < n.sampling_ends(number) + n.train_seconds / 4 and self.units_to_check():
            if r := self.next_unit():
                self.check_unit(r)
            else:
                time.sleep(0.2)
        chosen = rules.select(self.samples)
        # Data from earlier rounds stays useful as long as the model did not change branch.
        self.state["data"] = [d for d in self.state["data"] if d["round"] > number - KEEP_ROUNDS] + [
            {"round": number, "prompt": s["prompt"], "completion": s["completion"]} for s in chosen
        ]
        usable = [(d["prompt"], d["completion"]) for d in self.state["data"]]
        levels, rates = rules.next_levels(self.state["levels"], self.samples)
        self.log("collected", samples=len(self.samples), chosen=len(chosen), training_on=len(usable), pass_rate=rates, levels=self.state["levels"])
        if not chosen or time.time() > ready_by - n.train_seconds / 10:
            return
        self.load(self.state["champion"])
        self.loaded = None
        started = time.time()
        losses = self.engine.train(usable, LR, EPOCHS, BATCH, seed=secrets.randbits(32), stop_at=ready_by)
        if not losses or losses[-1] != losses[-1]:
            return
        weights = self.engine.export_adapter()
        data = gzip.compress("\n".join(map(json.dumps, [{"type": "sample", **s} for s in self.samples] + [{"type": "trained_on", "prompt": p, "completion": c} for p, c in usable])).encode(), mtime=0)
        body = {"model": self.store.add(weights), "parent": self.champion, "levels": levels, "data": self.store.add(data)}
        sent = self.commit(body)
        self.log("trained", steps=len(losses), first_loss=round(losses[0], 3), last_loss=round(losses[-1], 3), seconds=round(time.time() - started), candidate=body["model"]["sha256"][:8], sent=sent)

    def commit(self, offer: dict) -> bool:
        """Before the exam everyone sees only a commitment, so nobody can hand in a copy of our model."""
        self.salt = secrets.token_hex(16)
        body = {"commit": commitment(self.identity.id, self.salt, offer)}
        sent = self.publish("candidate", 0, body, self.network.exam_begins(self.number) - MARGIN)
        self.mine = offer if sent else None
        return sent

    def reveal(self, sheets: dict) -> bool:
        body = {"file": self.store.add(pack(sheets)), "offer": self.mine, "salt": self.salt}
        return self.publish("answers", 0, body, self.network.answers_due(self.number) - MARGIN)

    # ---- exam -----------------------------------------------------------------------
    def exam(self) -> rules.Exam | None:
        if self.questions is None:
            seed = self.beacon.at(self.network.exam_begins(self.number))
            self.questions = seed and rules.Exam(seed, self.network.per_level)
        return self.questions

    def sit_exam(self):
        """Publish our candidate's answers, together with those of the model it wants to replace."""
        self.sat = True
        if not self.mine:
            return
        started = time.time()
        self.load(self.mine["model"])
        sheets = {"new": self.exam().write(self.engine, self.network.max_new), "old": None}
        used = time.time() - started
        # The current model's answers only save the others time. Being late would cost us the round.
        if time.time() + 1.5 * used < self.network.answers_due(self.number) - MARGIN:
            self.load(self.state["champion"])
            sheets["old"] = self.exam().write(self.engine, self.network.max_new)
        self.sheets = sheets
        self.log("answered", seconds=round(time.time() - started), both=sheets["old"] is not None, sent=self.reveal(sheets))

    def result(self, answers, own: bool, helps: bool | None) -> dict | None:
        if own:
            return self.exam().grade(self.engine, self.sandbox, answers)
        return self.exam().verify(self.engine, self.sandbox, answers, self.network.max_new, helps)

    def entries(self) -> list[tuple[dict, dict]]:
        """Candidates with answers, in the order in which we look at them."""
        sheets = {r["node"]: r["body"] for r in self.book.of("answers")}
        found = [(r, sheets[r["node"]]) for r in self.book.of("candidate") if r["node"] in sheets and self.strikes[r["node"]] < STRIKES]
        # Strangers are drawn by lot. The lot comes from the exam's randomness, so nobody could
        # shape an identity or a candidate to be first.
        lot = self.beacon.at(self.network.exam_begins(self.number))
        return sorted(found, key=lambda x: (-self.credits[x[0]["node"]], tasks.derive("order", lot, x[0]["node"])))

    def get_candidate(self, r: dict, sheet: dict) -> tuple[bytes, int]:
        """Download a candidate and its answers. Runs in the background."""
        n, offer, who = self.network, sheet.get("offer"), r["node"]
        limit = len(self.questions.questions) * n.max_new * 16 + 1000
        if not isinstance(offer, dict) or r["body"].get("commit") != commitment(who, sheet.get("salt"), offer):
            raise ValueError("not the model it committed to")
        if not self.fits(offer.get("model")) or not is_manifest(sheet.get("file"), limit):
            raise ValueError("bad manifest")
        end = time.time() + n.exam_seconds / 10
        data = self.download(sheet["file"], sheet.get("at"), end - time.time())
        # Always look at this author's own chunk list. Someone could combine the hash of a good
        # model with a broken list, which would only show when we adopt it.
        self.download(offer["model"], sheet.get("at"), end - time.time())
        return data, limit  # small until it is unpacked

    def choose(self):
        """Check every candidate's answers and take the strongest model that is proven better.

        Only looks at candidates that are already here, and never waits while there is one.
        """
        self.chosen = True
        n, exam, end = self.network, self.exam(), self.network.begins(self.number + 1)
        old, contenders, bodies, authors, authors_at, seen = None, {}, {}, {}, {}, set()
        while len(contenders) < MAX_CONTENDERS and (left := end - time.time()) > n.exam_seconds / 20:  # only valid ones count
            self.feed()
            waiting = [x for x in self.entries()[:MAX_ENTRIES] if x[0]["id"] not in seen]
            r, sheet = next((x for x in waiting if self.background.ready(x[0]["id"])), (None, None))
            if r is None:
                if not waiting or left < n.exam_seconds / 4:
                    break
                time.sleep(0.2)
                continue
            seen.add(r["id"])
            who, body = r["node"], sheet.get("offer")
            try:
                data = self.background.take(r["id"])
                name = body["model"]["sha256"]
                if name in contenders or name == self.champion:
                    continue
                own = who == self.identity.id and self.sheets
                data = own or rules.load_json(unpack(*data))
                self.load(body["model"])
                result = self.result(data["new"], own, True)
                if result is None:
                    raise ValueError("forged answers")
                contenders[name], bodies[name], authors[name], authors_at[name] = result, body, who, sheet.get("at")
                if old is None and data.get("old") and body.get("parent") == self.champion:
                    self.load(self.state["champion"])
                    old = self.result(data["old"], own, None)  # the yardstick for every candidate
            except OSError:
                self.log("candidate", node=who[:8], ok=False, why="unavailable")
            except Exception as e:
                self.strikes[who] += 1
                self.log("candidate", node=who[:8], ok=False, why=f"{type(e).__name__}: {e}"[:120])
        if not contenders:
            return self.log("exam", candidates=len(seen), result="no valid candidate")
        if old is None:
            self.load(self.state["champion"])
            old = exam.grade(self.engine, self.sandbox, exam.write(self.engine, n.max_new))
        winner, report = rules.decide(n, old, contenders)
        for name, result in report.items():
            self.log("exam", candidate=name[:8], **result)
            self.credits[authors[name]] += result["proven"]  # this is how nodes that do not train get to know trainers
        if winner:
            body = bodies[winner]
            data = body.get("data") if is_manifest(body.get("data"), 1 << 28) else None
            self.adopt(body["model"], body.get("levels"), report[winner], data)
            if data:  # keep the training data public
                self.background.pool.submit(self.download, data, authors_at[winner], 60)

    def catch_up(self):
        """If peers use another model, test it on private questions that nobody could prepare for.

        The bar is the same as in a public exam, and it rises with every attempt, because
        strangers may offer many models in the hope that one gets lucky. It stops rising at a
        point that a clearly better model still passes, or strangers could keep us from updating.
        A model that passes has to do it again on other questions, which squares its luck.
        """
        self.heads = {p: h for p, h in list(self.heads.items()) if self.fits(h["model"])}
        heads = random.sample(list(self.heads.items()), len(self.heads))
        used = {x["model"] for x in self.state["lineage"]}  # peers that lag behind offer what we already left
        names = list({h["model"]["sha256"] for _, h in heads} - self.rejected - used - {self.champion})
        # All at once and with one deadline, so that a slow or broken offer cannot hide a good one.
        picks = [next((p, h) for p, h in heads if h["model"]["sha256"] == name) for name in random.sample(names, min(8, len(names)))]
        picks += [x for x in heads if x not in picks and x[1]["model"]["sha256"] in names][: 8 - len(picks)]
        if not picks:
            return
        budget, pool = self.network.sample_seconds / 10, ThreadPoolExecutor(len(picks))
        jobs = {pool.submit(self.download, head["model"], peer, budget): (peer, head) for peer, head in picks}
        done, late = wait(jobs, timeout=budget)
        pool.shutdown(wait=False, cancel_futures=True)
        good = [jobs[j][1] for j in done if j.exception() is None]
        for job in late | {j for j in done if j.exception() is not None}:
            self.heads.pop(jobs[job][0], None)  # this offer is broken, which says nothing about the model
        if good:  # one per round, so that strangers cannot keep us busy
            head = random.choice(good)
            self.test_head(head["model"]["sha256"], head)

    def test_head(self, name: str, head: dict):
        self.rejected.add(name)
        n = self.network
        self.state["tries"] += 1
        tries = self.state["tries"]
        # A short exam first: most offers are no better, and finding out should be cheap.
        for size in (max(1, n.per_level // 5), n.per_level, n.per_level):
            exam = rules.Exam(secrets.token_hex(16), size)
            try:
                self.load(head["model"])
            except ValueError:
                return  # complete, but not an adapter for this model
            new = exam.grade(self.engine, self.sandbox, exam.write(self.engine, n.max_new))
            self.load(self.state["champion"])
            old = exam.grade(self.engine, self.sandbox, exam.write(self.engine, n.max_new))
            winner, report = rules.decide(n, old, {name: new}, n.alpha / min(tries * (tries + 1), 200))
            if size < n.per_level and sum(new["gate"]) > sum(old["gate"]):
                continue
            if not winner:
                break
        if winner:
            self.adopt(head["model"], head.get("levels"), report[name] | {"from": "peer"})
        else:
            self.log("kept", instead_of=name[:8], **report[name])
            self.save()

    # ---- main loop --------------------------------------------------------------------
    def open_round(self, number: int, seed: str):
        self.number, self.random = number, seed
        self.book.open(number, seed)
        self.tickets = {}
        if self.train:
            for kind in ("candidate", "answers"):
                until = self.network.exam_begins(number) - MARGIN
                self.tickets[kind] = self.stamper.submit(make_ticket, self.identity, self.network, number, seed, kind, 0, until)
        self.background.jobs, self.lot, self.absent = {}, secrets.token_hex(16), Counter()
        self.samples, self.judged, self.refused, self.empty, self.early = [], set(), set(), set(), set()
        self.trained = self.sat = self.chosen = self.looked = False
        self.mine, self.sheets, self.questions, self.failed_strangers = None, None, None, 0
        keep = {c for m in [self.state["champion"], *(x["data"] for x in self.state["lineage"][-50:])] if m for c in m["chunks"]}
        self.store.prune(keep)
        self.save()
        self.log("round", model=self.champion[:8], peers=len(self.peers))

    def step(self) -> bool:
        """Do the next piece of work. False if there is nothing to do right now."""
        n, now = self.network, time.time()
        number = n.round_at(now)
        if number < 0:
            return False
        if number != self.number:
            seed = self.beacon.at(n.begins(number))
            if seed is None:
                return False
            self.skipped = 0 if self.looked else self.skipped + 1
            self.open_round(number, seed)
            # A new node should not begin with the original model if it can avoid it. Others look
            # around when they have time, but strangers must not be able to keep them busy forever.
            if self.state["champion"] is None or self.skipped >= 3:
                self.looked = True
                self.catch_up()
            return True
        if now < n.sampling_ends(number):
            if self.train and (r := self.next_unit()):
                self.check_unit(r)
                return True
            return self.make_unit()
        if now < n.exam_begins(number):
            if self.train and not self.trained:
                self.make_candidate()
                return True
            return False
        if self.exam() is None:
            return False
        if not self.sat and now < n.answers_due(number):
            self.sit_exam()
            return True
        if not self.chosen and now >= n.answers_due(number) + 1:
            self.choose()
            return True
        # Everything else is done. Never do this while there is sampling or training to do.
        if self.chosen and not self.looked and n.begins(number + 1) - now > n.exam_seconds / 4:
            self.looked = True
            self.catch_up()
            return True
        return False

    def start(self):
        every = min(5.0, self.network.length / 60)
        threading.Thread(target=self.gossip, args=(every,), daemon=True).start()
        threading.Thread(target=self.keep_feeding, daemon=True).start()

    def run(self, rounds: int | None = None):
        self.ready()
        self.start()
        last, paused = None, False
        while True:
            now_round = self.network.round_at(time.time())
            if last is None and now_round >= 0:
                last = now_round + rounds if rounds else float("inf")
            if last is not None and now_round >= last:
                self.save()
                return
            ok, reason = may_work(self.idle_after)
            if not ok:
                if not paused:
                    print(f"[{self.name}] paused: {reason}", flush=True)
                paused = True
                time.sleep(10)
                continue
            paused = False
            try:
                if not self.step():
                    time.sleep(1)
            except Exception as e:  # a volunteer's node should outlive one bad moment
                self.loaded = None
                self.log("error", what=f"{type(e).__name__}: {e}"[:300])
                time.sleep(3)
