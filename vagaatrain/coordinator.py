"""Coordinator: hands out work, verifies it, trains, and only publishes proven gains."""

import gzip
import json
import math
import queue
import random
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import CHARTER, PROTOCOL, benchmark, tasks
from .blobs import BlobStore
from .identity import Identity, RequestChecker, seal
from .worker import unit_seeds

MAX_BODY = 4 << 20
PEER_TTL = 600
UNPROVEN_PER_IP = 8  # open units for all nodes without credit behind one address
MAX_TIMEOUTS = 2  # per node and round; twice that per address for unproven nodes
POSTS_PER_MINUTE = 600  # per address


@dataclass
class Config:
    model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    revision: str = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
    rank: int = 16
    rounds: int = 3
    units: int = 12  # accepted units needed per round
    items: int = 16  # tasks per unit
    samples: int = 4  # attempts per task
    max_new: int = 256
    temperature: float = 0.8
    lease_seconds: int = 600
    match_floor: float = 0.85  # per sample
    unit_floor: float = 0.9  # over the informative tokens of a unit
    strikes: int = 2
    lr: float = 1e-4
    epochs: int = 2
    train_batch: int = 16
    keep_rounds: int = 3  # rounds of verified data to train on
    gate_per_level: int = 14
    final_per_level: int = 14
    alpha: float = 0.05
    max_transfer_drop: float = 0.05


def sign_test(wins: int, losses: int) -> float:
    """One-sided exact p-value for paired results (McNemar)."""
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n if n else 1.0


def select(samples: list[dict], per_task: int = 2) -> list[dict]:
    """Keep distinct answers that are fit for training. Tasks that are always solved teach little."""
    groups = defaultdict(list)
    for s in samples:
        groups[s["task"]].append(s)
    out = []
    for group in groups.values():
        good = {tuple(s["completion"]): s for s in group if s["trainable"]}
        always = all(s["correct"] for s in group)
        out += sorted(good.values(), key=lambda s: len(s["completion"]))[: 1 if always else per_task]
    return out


class Coordinator:
    def __init__(self, home: Path, config: Config, engine, sandbox):
        self.home, self.cfg, self.engine = Path(home), config, engine
        self.sandbox = sandbox
        self.identity = Identity(self.home / "coordinator.key")
        self.check_request = RequestChecker(self.identity.id)
        self.store = BlobStore(self.home / "chunks")
        self.lock = threading.Lock()
        self.inbox: queue.Queue = queue.Queue(maxsize=256)
        self.window, self.posts = 0, Counter()
        self.peers: dict[str, tuple[str, float]] = {}
        self.strikes, self.credits, self.banned = Counter(), Counter(), set()
        self.units: dict[int, dict] = {}
        self.ip_misses = Counter()  # failures this round by nodes without credit, by address
        self.sealed: dict = {}
        self.phase = "starting"
        self.next_unit = 0
        self.state = {
            "run": self.identity.id[:12], "round": 0, "adapter": None, "history": [],
            "levels": {f: 1 for f in tasks.TRAIN_FAMILIES}, "data": [], "datasets": [], "baseline": None,
        }
        self.state_path = self.home / "state.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            self.credits.update(self.state.get("credits", {}))
            self.banned.update(self.state.get("banned", []))

    # ---- bookkeeping ------------------------------------------------------
    def log(self, event: str, **data):
        with open(self.home / "ledger.jsonl", "a") as f:
            f.write(json.dumps({"time": round(time.time(), 1), "round": self.state["round"], "event": event, **data}) + "\n")
        print(f"[coordinator] {event} " + " ".join(f"{k}={v}" for k, v in data.items()), flush=True)

    def save(self):
        self.state |= {"credits": dict(self.credits), "banned": sorted(self.banned)}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_path)

    def publish(self, phase: str):
        c, s = self.cfg, self.state
        doc = {
            "protocol": PROTOCOL, "charter": CHARTER, "run": s["run"], "round": s["round"], "phase": phase, "adapter": s["adapter"], "model": c.model,
            "revision": c.revision, "rank": c.rank, "max_new": c.max_new, "temperature": c.temperature,
        }
        sealed = seal(self.identity, doc)
        with self.lock:
            self.phase, self.sealed = phase, sealed

    def fail(self, u: dict, state: str, strike: bool):
        """The only way a unit fails, so that no kind of failure escapes the limits.

        state is "expired" if another node may retry the unit, or "rejected" if not.
        A strike is for work an honest node would never send. Call with the lock held.
        """
        node = u["node"]
        u["state"] = state
        u["missed"].add(node)
        if not self.credits[node]:
            self.ip_misses[u["ip"]] += 1  # a new identity does not reset this
        if strike:
            self.strikes[node] += 1
            if self.strikes[node] >= self.cfg.strikes:
                self.banned.add(node)

    # ---- called from HTTP threads -------------------------------------------
    def new_unit(self) -> dict:
        families = list(tasks.TRAIN_FAMILIES)
        uid, self.next_unit = self.next_unit, self.next_unit + 1
        items = []
        for i in range(self.cfg.items):
            family = families[i % len(families)]
            level = self.state["levels"][family]
            items.append([family, level, tasks.derive("task", self.state["run"], self.state["round"], uid, i)])
        return {"id": uid, "items": items, "samples": self.cfg.samples}

    def lease(self, node: str, round_no: int, ip: str) -> dict | None:
        now, proven = time.time(), self.credits[node] > 0
        with self.lock:
            if self.phase != "sampling" or round_no != self.state["round"]:
                return None
            units = list(self.units.values())
            for u in units:
                if u["state"] == "leased" and u["deadline"] < now:
                    self.fail(u, "expired", strike=False)
            if sum(node in u["missed"] and u["state"] != "rejected" for u in units) >= MAX_TIMEOUTS:
                return None
            for u in units:
                if u["state"] == "leased" and u["node"] == node:
                    return u["unit"]  # the same lease with its original deadline
            # Checking costs us work, so an unproven node gets one unchecked unit at a time.
            if sum(u["state"] == "submitted" and u["node"] == node for u in units) >= (3 if proven else 1):
                return None
            open_here = sum(u["state"] in ("leased", "submitted") and u["ip"] == ip and not self.credits[u["node"]] for u in units)
            if not proven and (open_here >= UNPROVEN_PER_IP or self.ip_misses[ip] >= 2 * MAX_TIMEOUTS):
                return None
            u = next((u for u in units if u["state"] == "expired" and node not in u["missed"]), None)
            if u is None:
                # Some spare units, so that one slow node cannot hold up the round.
                # Leases held by unproven nodes never use up the room of proven ones.
                busy = sum(
                    u["state"] in ("submitted", "accepted")
                    or u["state"] == "leased" and (not proven or self.credits[u["node"]] > 0)
                    for u in units
                )
                if busy >= self.cfg.units * 1.25 + 1:
                    return None
                unit = self.new_unit()
                u = self.units[unit["id"]] = {"unit": unit, "missed": set()}
            u |= {"state": "leased", "node": node, "ip": ip, "deadline": now + self.cfg.lease_seconds}
            return u["unit"]

    def submit(self, node: str, data: dict) -> str:
        completions = data.get("completions")
        with self.lock:
            u = self.units.get(data.get("unit"))
            if self.phase != "sampling" or data.get("round") != self.state["round"] or not u:
                return "stale"
            if u["state"] != "leased" or u["node"] != node:
                return "not your unit"
            expected = self.cfg.items * self.cfg.samples
            valid = isinstance(completions, list) and len(completions) == expected and all(
                isinstance(c, list) and 0 < len(c) <= self.cfg.max_new and self.engine.eos not in c[:-1]
                and (c[-1] == self.engine.eos or len(c) == self.cfg.max_new)  # no early cut-off
                and all(type(t) is int and 0 <= t < self.engine.vocab for t in c)
                for c in completions
            )
            if not valid:  # our own nodes never send this, so it counts like a failed check
                self.fail(u, "expired", strike=True)
                return "malformed"
            u["state"] = "submitted"
        self.inbox.put((data["unit"], completions))
        return "queued"

    def peer_list(self, node: str) -> list[str]:
        cutoff = time.time() - PEER_TTL
        with self.lock:
            urls = [url for n, (url, seen) in self.peers.items() if n != node and seen > cutoff and n not in self.banned]
        return random.sample(urls, min(len(urls), 8))

    def allow_post(self, ip: str) -> bool:
        """Rate limit by address, applied before the costly signature check."""
        with self.lock:
            minute = int(time.time() // 60)
            if minute != self.window:
                self.window, self.posts = minute, Counter()
            self.posts[ip] += 1
            return self.posts[ip] <= POSTS_PER_MINUTE

    def note_peer(self, node: str, ip: str, port):
        # The address is the one we saw, never one the node claims. Otherwise a node
        # could point the whole swarm at a third party.
        if type(port) is int and 1024 <= port <= 65535:
            host = f"[{ip}]" if ":" in ip else ip
            with self.lock:
                self.peers[node] = (f"http://{host}:{port}", time.time())

    def status(self) -> dict:
        with self.lock:
            return {
                "run": self.state["run"], "round": self.state["round"], "phase": self.phase,
                "units": dict(Counter(u["state"] for u in self.units.values())),
                "levels": self.state["levels"], "credits": dict(self.credits.most_common(50)),
                "banned": len(self.banned), "history": self.state["history"],
            }

    # ---- main loop ------------------------------------------------------------
    def judge(self, uid: int, completions: list[list[int]]) -> list[dict]:
        """Verify one submitted unit. Returns its samples, or [] if it was rejected."""
        c, u = self.cfg, self.units[uid]
        if u["node"] in self.banned:
            with self.lock:
                self.fail(u, "rejected", strike=False)
            return []
        work = unit_seeds(self.state["run"], self.state["round"], u["unit"])
        prompts = [self.engine.encode(t.prompt) for t, _ in work]
        checks = self.engine.check(prompts, completions, [s for _, s in work], c.temperature)
        rates = [1 - wrong / length for wrong, _, length in checks]
        mean = 1 - sum(x[0] for x in checks) / max(1, sum(x[1] for x in checks))
        low = sum(r < c.match_floor for r in rates)
        node = u["node"]
        # Honest hardware differences hit a few samples. Many low samples means other weights.
        ok = mean >= c.unit_floor and low <= len(rates) * 0.1
        with self.lock:
            if ok:
                u["state"] = "accepted"
                self.credits[node] += sum(map(len, completions))
            else:
                self.fail(u, "rejected", strike=True)
        self.log("unit", unit=uid, node=node[:8], ok=ok, match=round(mean, 3), low=low, banned=node in self.banned)
        if not ok:
            return []
        right = tasks.grade_all([t for t, _ in work], [self.engine.decode(x) for x in completions], self.sandbox)
        out = []
        for (task, seed), prompt, completion, (wrong, _, _), good in zip(work, prompts, completions, checks, right):
            correct = completion[-1] == self.engine.eos and good
            out.append({
                "unit": uid, "seed": seed, "level": task.level, "text": self.engine.decode(completion),
                "task": task.prompt, "family": task.family, "node": node, "prompt": prompt, "completion": completion,
                "correct": correct,
                # Train only on text we reproduced in full. The tolerance above is for
                # hardware differences, and an attacker could hide planted tokens in it.
                "trainable": correct and wrong == 0,
            })
        return out

    def collect(self) -> list[dict]:
        samples, accepted = [], 0
        while accepted < self.cfg.units:
            got = self.judge(*self.inbox.get())
            accepted += bool(got)
            samples += got
        return samples

    def answers(self, exam: list[tasks.Task]) -> list[bool]:
        prompts = [self.engine.encode(t.prompt) for t in exam]
        outs = self.engine.sample(prompts, [0] * len(exam), self.cfg.max_new, 0)
        return tasks.grade_all(exam, [self.engine.decode(o) for o in outs], self.sandbox)

    def final_exam(self) -> dict:
        """Fixed exam. It is only reported and never used for any decision."""
        c, out = self.cfg, {}
        for name, families in (("trained", tasks.TRAIN_FAMILIES), ("transfer", tasks.TRANSFER_FAMILIES)):
            exam = tasks.exam("final", families, c.final_per_level)
            got = self.answers(exam)
            out[name] = {"score": round(sum(got) / len(got), 4), "n": len(got), "right": got}
        got = benchmark.humaneval(self.engine, self.sandbox)
        out["humaneval"] = {"score": round(sum(got) / len(got), 4), "n": len(got), "right": got}
        return out

    def adapt(self, samples: list[dict]) -> dict:
        """Curriculum: keep each family near the edge of what the model can do."""
        rates = {}
        for f in self.state["levels"]:
            got = [s["correct"] for s in samples if s["family"] == f]
            rates[f] = round(sum(got) / len(got), 3) if got else 0.0
            step = (rates[f] > 0.65) - (rates[f] < 0.15)
            self.state["levels"][f] = min(tasks.LEVELS, max(1, self.state["levels"][f] + step))
        return rates

    def publish_data(self, samples: list[dict], trained_on: list[tuple]) -> dict:
        """Everything needed to recheck the samples and repeat the training."""
        lines = [{"type": "sample", **x} for x in samples]
        lines += [{"type": "trained_on", "prompt": p, "completion": c} for p, c in trained_on]
        return self.store.add(gzip.compress("\n".join(map(json.dumps, lines)).encode(), mtime=0))

    def play_round(self):
        c, s = self.cfg, self.state
        self.units, self.inbox, self.ip_misses = {}, queue.Queue(maxsize=256), Counter()
        champion = self.store.assemble(s["adapter"])
        self.engine.load_adapter(champion)
        self.publish("sampling")
        started = time.time()
        samples = self.collect()
        self.publish("training")

        # Fresh gate questions every round, so repeated selection cannot overfit them.
        gate = tasks.exam(f"gate-{s['run']}-{s['round']}", tasks.TRAIN_FAMILIES, c.gate_per_level)
        transfer = tasks.exam(f"gate-{s['run']}-{s['round']}", tasks.TRANSFER_FAMILIES, c.gate_per_level)
        hidden = {t.prompt for t in gate + transfer + tasks.exam("final", tasks.TRAIN_FAMILIES, c.final_per_level)}

        chosen = select(samples)
        unit_log = [{"run": s["run"], "round": s["round"], "adapter": s["adapter"]["sha256"], **x} for x in samples]
        s["data"] = [d for d in s["data"] if d["round"] > s["round"] - c.keep_rounds]
        s["data"] += [{"round": s["round"], "task": x["task"], "prompt": x["prompt"], "completion": x["completion"]} for x in chosen]
        usable = [(d["prompt"], d["completion"]) for d in s["data"] if d["task"] not in hidden]
        level_was = dict(s["levels"])
        rates = self.adapt(samples)
        self.log("collected", samples=len(samples), chosen=len(chosen), training_on=len(usable), pass_rate=rates, levels=level_was, seconds=round(time.time() - started))

        before, before_t = self.answers(gate), self.answers(transfer)
        promoted, record = False, {"round": s["round"], "pass_rate": rates, "levels": level_was}
        if usable:
            t0 = time.time()
            losses = self.engine.train(usable, c.lr, c.epochs, c.train_batch, seed=s["round"])
            self.log("trained", steps=len(losses), first_loss=round(losses[0], 3), last_loss=round(losses[-1], 3), seconds=round(time.time() - t0))
            challenger = self.engine.export_adapter()
            # Judge exactly what would be published, after rounding to float16.
            self.engine.load_adapter(challenger)
            after, after_t = self.answers(gate), self.answers(transfer)
            wins = sum(b and not a for a, b in zip(before, after))
            lost = sum(a and not b for a, b in zip(before, after))
            p = sign_test(wins, lost)
            drop = (sum(before_t) - sum(after_t)) / len(transfer)
            promoted = p < c.alpha and drop <= c.max_transfer_drop and math.isfinite(losses[-1])
            record |= {
                "gate": [round(sum(before) / len(gate), 4), round(sum(after) / len(gate), 4)],
                "transfer": [round(sum(before_t) / len(transfer), 4), round(sum(after_t) / len(transfer), 4)],
                "p": round(p, 5),
            }
            if promoted:
                s["adapter"] = self.store.add(challenger)
        record["promoted"] = promoted
        s["datasets"].append({"round": s["round"], "samples": len(samples), "file": self.publish_data(unit_log, usable)})
        self.store.prune({x for m in [s["adapter"], *(d["file"] for d in s["datasets"])] for x in m["chunks"]})
        self.log("gate", **{k: v for k, v in record.items() if k not in ("round", "pass_rate", "levels")})
        s["history"].append(record)
        s["round"] += 1
        self.save()

    def run(self):
        if self.state["adapter"] is None:
            self.state["adapter"] = self.store.add(self.engine.export_adapter())
        if self.state["baseline"] is None:
            self.state["baseline"] = self.final_exam()
            self.log("baseline", **{k: v["score"] for k, v in self.state["baseline"].items()})
            self.save()
        while self.state["round"] < self.cfg.rounds and not (self.home / "STOP").exists():
            self.play_round()
        self.engine.load_adapter(self.store.assemble(self.state["adapter"]))
        report = {"config": asdict(self.cfg), "history": self.state["history"], "credits": dict(self.credits), "banned": sorted(self.banned)}
        final = self.final_exam()
        for name, base in self.state["baseline"].items():
            pairs = list(zip(base["right"], final[name]["right"]))
            wins, lost = sum(b and not a for a, b in pairs), sum(a and not b for a, b in pairs)
            report[name] = {"before": base["score"], "after": final[name]["score"], "n": base["n"], "p": round(sign_test(wins, lost), 5)}
        (self.home / "report.json").write_text(json.dumps(report, indent=2))
        (self.home / "adapter.safetensors").write_bytes(self.store.assemble(self.state["adapter"]))
        self.publish("finished")
        self.log("finished", trained=report["trained"], transfer=report["transfer"], humaneval=report["humaneval"])
        return report


def serve(coordinator: Coordinator, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def reply(self, code: int, body: bytes, kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json(self, data, code=200):
            self.reply(code, json.dumps(data).encode())

        def do_GET(self):
            if self.path == "/job":
                return self.json(coordinator.sealed) if coordinator.sealed else self.json({"error": "starting"}, 503)
            if self.path == "/data":
                return self.json(seal(coordinator.identity, {"datasets": coordinator.state["datasets"]}))
            if self.path == "/status":
                return self.json(coordinator.status())
            if self.path.startswith("/chunk/"):
                data = coordinator.store.get(self.path.removeprefix("/chunk/"))
                if data is not None:
                    return self.reply(200, data, "application/octet-stream")
            self.json({"error": "not found"}, 404)

        def do_POST(self):
            if not coordinator.allow_post(self.client_address[0]):
                return self.json({"error": "too many requests"}, 429)
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                size = -1
            if not 0 <= size <= MAX_BODY:
                return self.json({"error": "bad size"}, 413)
            body = self.rfile.read(size)
            node = coordinator.check_request(self.headers, self.path, body)
            if node is None:
                return self.json({"error": "bad signature"}, 401)
            if node in coordinator.banned:
                return self.json({"error": "banned"}, 403)
            try:
                data = json.loads(body)
                assert isinstance(data, dict)
            except (ValueError, AssertionError):
                return self.json({"error": "bad json"}, 400)
            coordinator.note_peer(node, self.client_address[0], data.get("port"))
            if self.path == "/lease":
                return self.json({"unit": coordinator.lease(node, data.get("round"), self.client_address[0])})
            if self.path == "/peers":
                return self.json({"peers": coordinator.peer_list(node)})
            if self.path == "/submit":
                result = coordinator.submit(node, data)
                return self.json({"result": result}, 400 if result == "malformed" else 200)
            self.json({"error": "not found"}, 404)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
