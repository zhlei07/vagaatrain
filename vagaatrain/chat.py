"""Use the newest model. Contributing is not required."""

import hashlib
import json
import secrets
from pathlib import Path


def open_model(home: Path, link: str | None, device=None):
    """Load the newest model from a coordinator, or the copy that this node keeps."""
    if link:
        from .worker import Worker

        node = Worker(link, home, share_host=None, device=device)
        job = node.job()
        node.prepare(job)
        return node.engine, job
    folder = Path(home) / "model"
    if not (folder / "job.json").exists():
        raise SystemExit("no model here yet: join a run first, or pass a join link")
    from .engine import Engine

    job, weights = json.loads((folder / "job.json").read_text()), (folder / "adapter.safetensors").read_bytes()
    if hashlib.sha256(weights).hexdigest() != job["adapter"]["sha256"]:
        raise SystemExit("the saved model is incomplete; pass the join link to download it again")
    engine = Engine(job["model"], job["revision"], device, job["rank"])
    engine.load_adapter(weights)
    return engine, job


def reply(engine, messages: list[dict], max_new: int = 512) -> str:
    return engine.decode(engine.sample([engine.encode(messages)], [secrets.randbits(32)], max_new, 0.7)[0])


def chat(home: Path, link: str | None, prompt: str | None, device=None):
    engine, job = open_model(home, link, device)
    if prompt:
        print(reply(engine, [{"role": "user", "content": prompt}]))
        return
    print(f"{job['model']}, community round {job['round']}. Empty line to quit.")
    messages = []
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not text:
            return
        messages.append({"role": "user", "content": text})
        messages.append({"role": "assistant", "content": reply(engine, messages)})
        print(messages[-1]["content"])


def export(home: Path, link: str | None, out: Path, device=None):
    """Write a standard PEFT adapter that other tools can load."""
    engine, _ = open_model(home, link, device)
    engine.peft.save_pretrained(out)
    print(f"saved a PEFT adapter to {out}")
