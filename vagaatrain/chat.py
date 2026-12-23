"""Use the newest model. Contributing is not required."""

import hashlib
import json
import secrets
from pathlib import Path


def open_model(home: Path, device=None):
    """Load the copy that this node keeps. It works offline."""
    folder = Path(home) / "model"
    if not (folder / "job.json").exists():
        raise SystemExit("no trained model here yet: run `vagaatrain join <link>` until it says 'adopted'")
    from .engine import Engine

    about, weights = json.loads((folder / "job.json").read_text()), (folder / "adapter.safetensors").read_bytes()
    if hashlib.sha256(weights).hexdigest() != about["adapter"]["sha256"]:
        raise SystemExit("the saved model is incomplete; join again to download it")
    engine = Engine(about["model"], about["revision"], device, about["rank"])
    engine.load_adapter(weights)
    return engine, about


def reply(engine, messages: list[dict], max_new: int = 512) -> str:
    return engine.decode(engine.sample([engine.encode(messages)], [secrets.randbits(32)], max_new, 0.7)[0])


def chat(home: Path, prompt: str | None, device=None):
    engine, about = open_model(home, device)
    if prompt:
        print(reply(engine, [{"role": "user", "content": prompt}]))
        return
    print(f"{about['model']}, community round {about['round']}. Empty line to quit.")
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


def export(home: Path, out: Path, device=None):
    """Write a standard PEFT adapter that other tools can load."""
    engine, _ = open_model(home, device)
    engine.peft.save_pretrained(out)
    print(f"saved a PEFT adapter to {out}")


def report(home: Path, per_level: int = 14, device=None) -> dict:
    """Compare the kept model with the original one. Never used for any decision."""
    from . import benchmark, tasks
    from .rules import compare, share
    from .sandbox import Sandbox

    engine, _ = open_model(home, device)
    sandbox, out = Sandbox(), {}
    weights = engine.export_adapter()
    for name, adapter in (("before", engine.base_adapter()), ("after", weights)):
        engine.load_adapter(adapter)
        for exam, families in (("trained", tasks.TRAIN_FAMILIES), ("transfer", tasks.TRANSFER_FAMILIES)):
            questions = tasks.exam("final", families, per_level)
            answers = engine.sample([engine.encode(q.prompt) for q in questions], [0] * len(questions), benchmark.MAX_NEW, 0)
            out.setdefault(exam, {})[name] = tasks.grade_all(questions, [engine.decode(a) for a in answers], sandbox)
        out.setdefault("humaneval", {})[name] = benchmark.humaneval(engine, sandbox)
        out.setdefault("mbpp", {})[name] = benchmark.mbpp(engine, sandbox)
    return {k: {"before": share(v["before"]), "after": share(v["after"]), "n": len(v["after"]), "p": round(compare(v["before"], v["after"]), 5)} for k, v in out.items()}
