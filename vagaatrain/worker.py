"""Volunteer node: get the signed job, sample, submit, and share chunks with peers."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import CHARTER, PROTOCOL, tasks
from .blobs import BlobStore, fetch
from .idle import may_work
from .identity import Identity, sign_request, unseal


def parse_link(link: str) -> tuple[str, str]:
    """vagaatrain://host:port/<coordinator fingerprint>"""
    rest = link.removeprefix("vagaatrain://")
    host, _, node = rest.partition("/")
    if rest == link or not host or len(node) != 64:
        raise ValueError("expected a link like vagaatrain://host:port/<64 hex characters>")
    return f"http://{host}", node


def unit_seeds(run_id: str, round_no: int, unit: dict) -> list[tuple[tasks.Task, int]]:
    """Expand a unit into (task, sampling seed). Worker and validator both call this."""
    out = []
    for i, (family, level, seed) in enumerate(unit["items"]):
        task = tasks.generate(family, level, seed)
        out += [(task, tasks.derive("sample", run_id, round_no, unit["id"], i, s)) for s in range(unit["samples"])]
    return out


class ChunkHandler(BaseHTTPRequestHandler):
    store: BlobStore
    timeout = 30

    def do_GET(self):
        data = self.store.get(self.path.removeprefix("/chunk/"))
        self.send_response(200 if data else 404)
        self.send_header("Content-Length", str(len(data or b"")))
        self.end_headers()
        self.wfile.write(data or b"")

    def log_message(self, *args):
        pass


class Worker:
    def __init__(self, link: str, home: Path, share_host: str | None = "127.0.0.1", idle_after: float = 0, batch: int = 64, device=None):
        self.url, self.coordinator = parse_link(link)
        self.home = Path(home)
        self.identity = Identity(self.home / "node.key")
        self.store = BlobStore(self.home / "chunks")
        self.idle_after, self.batch, self.device = idle_after, batch, device
        self.name = self.identity.id[:8]
        self.engine, self.adapter, self.port = None, None, 0
        if share_host:
            handler = type("Handler", (ChunkHandler,), {"store": self.store})
            server = ThreadingHTTPServer((share_host, 0), handler)
            self.port = server.server_port
            threading.Thread(target=server.serve_forever, daemon=True).start()

    def log(self, text: str):
        print(f"[node {self.name}] {text}", flush=True)

    def call(self, path: str, payload: dict | None = None):
        body = None if payload is None else json.dumps(payload).encode()
        headers = {} if body is None else sign_request(self.identity, self.coordinator, path, body)
        with urllib.request.urlopen(urllib.request.Request(self.url + path, body, headers), timeout=60) as r:
            return json.loads(r.read())

    def job(self) -> dict:
        job = unseal(self.coordinator, self.call("/job"))
        if job.get("protocol") != PROTOCOL:
            raise SystemExit("this coordinator runs a different version of VagaaTrain; please update")
        if job.get("charter") != CHARTER:
            raise SystemExit("this network follows a different charter; refusing to work for it")
        return job

    def download_data(self, out: Path):
        """Save every published dataset, checked against the coordinator's signature."""
        out.mkdir(parents=True, exist_ok=True)
        for d in unseal(self.coordinator, self.call("/data"))["datasets"]:
            fetch(self.store, d["file"], [], self.url)
            (out / f"round-{int(d['round']):04}.jsonl.gz").write_bytes(self.store.assemble(d["file"]))
            print(f"round {d['round']}: {d['samples']} samples")

    def prepare(self, job: dict):
        if self.engine is None:
            from .engine import Engine

            self.log(f"loading {job['model']}")
            self.engine = Engine(job["model"], job["revision"], self.device, job["rank"])
        manifest = job["adapter"]
        if self.adapter == manifest["sha256"]:
            return
        self.store.prune(set(manifest["chunks"]))
        peers = self.call("/peers", {"port": self.port})["peers"]
        stats = fetch(self.store, manifest, peers, self.url)
        weights = self.store.assemble(manifest)
        self.engine.load_adapter(weights)
        self.adapter = manifest["sha256"]
        self.keep(job, weights)
        self.log(f"round {job['round']}: adapter {self.adapter[:8]} ({stats['peers']} chunks from peers, {stats['origin']} from origin, {stats['bad']} bad)")

    def keep(self, job: dict, weights: bytes):
        """Every node keeps the newest model for its owner to use, even offline."""
        folder = self.home / "model"
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in (("adapter.safetensors", weights), ("job.json", json.dumps(job).encode())):
            tmp = folder / (name + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(folder / name)

    def produce(self, job: dict, unit: dict) -> list[list[int]]:
        work = unit_seeds(job["run"], job["round"], unit)
        prompts = [self.engine.encode(t.prompt) for t, _ in work]
        return self.engine.sample(prompts, [s for _, s in work], job["max_new"], job["temperature"], self.batch)

    def step(self) -> bool:
        """Do one unit. Returns False if there was nothing to do."""
        job = self.job()
        if job["phase"] != "sampling":
            return False
        self.prepare(job)
        unit = self.call("/lease", {"round": job["round"], "port": self.port}).get("unit")
        if not unit:
            return False
        started = time.time()
        completions = self.produce(job, unit)
        self.call("/submit", {"round": job["round"], "unit": unit["id"], "completions": completions})
        tokens = sum(map(len, completions))
        self.log(f"unit {unit['id']}: {tokens} tokens at {tokens / (time.time() - started):.0f}/s")
        return True

    def run(self):
        waiting = None
        while True:
            ok, reason = may_work(self.idle_after)
            if not ok:
                if waiting != "busy":
                    self.log(f"paused: {reason}")
                waiting = "busy"
                time.sleep(10)
                continue
            try:
                job = self.job()
                if job["phase"] == "finished":
                    self.prepare(job)  # nobody leaves without the final model
                    self.log("run finished; try the model with: vagaatrain chat")
                    return
                waiting = None
                if not self.step():
                    time.sleep(2)
            except urllib.error.HTTPError as e:
                if e.code == 403:
                    self.log("the coordinator has banned this node")
                    return
                self.log(f"server said {e.code}, retrying")
                time.sleep(3)
            except OSError as e:
                if waiting != "offline":
                    self.log(f"cannot reach the coordinator ({e}), retrying")
                waiting = "offline"
                time.sleep(5)
            except Exception as e:  # a volunteer's node should outlive one bad unit or reply
                self.log(f"{type(e).__name__}: {e}; retrying")
                time.sleep(10)
