"""HumanEval: 164 coding questions written by people. Reported, never trained on.

It is an outside yardstick for our generated exams. The answers have been public since
2021 and base models may have seen them, so only the change in score means much.
"""

import gzip
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

URL = "https://github.com/openai/human-eval/raw/6d43fb980f9fee3c892a914eda09951f772ad10d/data/HumanEval.jsonl.gz"
SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
DONE = "@@all tests passed@@"


def load() -> list[dict]:
    path = Path(os.environ.get("VAGAATRAIN_CACHE", Path.home() / ".cache" / "vagaatrain")) / "HumanEval.jsonl.gz"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise OSError("HumanEval does not match its pinned hash")
        path.write_bytes(data)
    return [json.loads(line) for line in gzip.decompress(path.read_bytes()).decode().splitlines()]


def program(item: dict, text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S | re.I) or [text]
    code = next((b for b in blocks if f"def {item['entry_point']}" in b), blocks[0])
    setup = item["prompt"][: item["prompt"].index(f"def {item['entry_point']}")]  # imports and helpers
    return f"{setup}\n{code}\n{item['test']}\ncheck({item['entry_point']})\nprint({DONE!r})"


def humaneval(engine, sandbox, max_new: int = 400) -> list[bool]:
    items = load()
    prompts = [engine.encode(f"Complete this Python function. Reply with the whole function in one ```python code block.\n\n```python\n{i['prompt']}```") for i in items]
    texts = [engine.decode(o) for o in engine.sample(prompts, [0] * len(items), max_new, 0)]
    # A few official tests are heavy, so allow more instructions than for our own questions.
    return sandbox.map(lambda p: DONE in (sandbox.run(program(*p), fuel=40_000_000_000) or ""), list(zip(items, texts)))
