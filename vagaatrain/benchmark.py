"""HumanEval (164) and MBPP (427): coding questions written by people. Reported, never trained on.

They are an outside yardstick for our generated exams. The answers have been public since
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
MBPP_URL = "https://github.com/google-research/google-research/raw/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json"  # CC BY 4.0
MBPP_SHA256 = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
DONE = "@@all tests passed@@"
MAX_NEW = 1024  # with 400, long-winded models were cut off and looked worse than they are


def _file(url: str, digest: str) -> bytes:
    path = Path(os.environ.get("VAGAATRAIN_CACHE", Path.home() / ".cache" / "vagaatrain")) / url.rsplit("/", 1)[1]
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise OSError(f"{path.name} does not match its pinned hash")
        path.write_bytes(data)
    return path.read_bytes()


def load() -> list[dict]:
    return [json.loads(line) for line in gzip.decompress(_file(URL, SHA256)).decode().splitlines()]


def load_mbpp() -> list[dict]:
    return json.loads(_file(MBPP_URL, MBPP_SHA256))


def program(item: dict, text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S | re.I) or [text]
    code = next((b for b in blocks if f"def {item['entry_point']}" in b), blocks[0])
    setup = item["prompt"][: item["prompt"].index(f"def {item['entry_point']}")]  # imports and helpers
    return f"{setup}\n{code}\n{item['test']}\ncheck({item['entry_point']})\nprint({DONE!r})"


def humaneval(engine, sandbox, max_new: int = MAX_NEW) -> list[bool]:
    items = load()
    prompts = [engine.encode(f"Complete this Python function. Reply with the whole function in one ```python code block.\n\n```python\n{i['prompt']}```") for i in items]
    texts = [engine.decode(o) for o in engine.sample(prompts, [0] * len(items), max_new, 0)]
    # A few official tests are heavy, so allow more instructions than for our own questions.
    return sandbox.map(lambda p: DONE in (sandbox.run(program(*p), fuel=40_000_000_000) or ""), list(zip(items, texts)))


def mbpp_program(item: dict, text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S | re.I) or [text]
    code = next((b for b in blocks if re.search(r"^\s*(def|class) ", b, re.M)), blocks[0])
    return "\n".join([code, *item["test_imports"], *item["test_list"], f"print({DONE!r})"])


def mbpp(engine, sandbox, max_new: int = MAX_NEW) -> list[bool]:
    """The first test is shown, because it is the only place that names the function."""
    items = load_mbpp()
    prompts = [engine.encode(f"{i['prompt']} Reply with the complete function in one ```python code block. It must pass this test:\n\n```python\n{i['test_list'][0]}\n```") for i in items]
    texts = [engine.decode(o) for o in engine.sample(prompts, [0] * len(items), max_new, 0)]
    return sandbox.map(lambda p: DONE in (sandbox.run(mbpp_program(*p), fuel=40_000_000_000) or ""), list(zip(items, texts)))
