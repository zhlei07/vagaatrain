"""Stage 1 of docs/SWARM-MODEL.md: two computers, each with half of a model.

  split_model.py id KEY                    prints the public name that belongs to a key file
  split_model.py serve KEY MODE CALLER     holds the last layers for the one computer with that name; prints its address
  split_model.py ask KEY MODE ADDRESS      holds the first layers, answers questions, reports speed
  split_model.py whole                     the same questions with the whole model here, for comparison

MODE is local, direct or private (see vagaatrain/net.py). MODEL=0.5B or 1.5B. Each side
reads only its own layers from disk. An experiment for two computers that
trust each other.
"""

import asyncio
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoTokenizer, DynamicCache

from vagaatrain import tasks
from vagaatrain.engine import choose, pick_device
from vagaatrain.net import Net

MODELS = {"0.5B": ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"),
          "1.5B": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "2e1fd397ee46e1388853d2af2c993145b0f1098a")}
NAME, REVISION = MODELS[os.environ.get("MODEL", "0.5B")]
MAX_NEW, TEMPERATURE = 128, 0.8
MAX_HEAD, MAX_ROWS, MAX_WIDTH, PATIENCE = 16 << 10, 64, 2048, 120  # what one stream may ask for
BATCHES, LIFETIME, PINGS = 4, 600, 20  # streams served at once, seconds and pings for each


class Part:
    """Layers first..last of the model, plus the embedding or the output head where needed."""

    def __init__(self, share: float, begin: bool):
        self.folder, self.device = Path(snapshot_download(NAME, revision=REVISION)), os.environ.get("DEVICE") or pick_device()
        config = AutoConfig.from_pretrained(self.folder)
        total = config.num_hidden_layers
        cut = round(total * share)
        self.span = (0, cut) if begin else (cut, total)
        if share == 1:
            self.span = (0, total)
        self.first, self.last = self.span[0] == 0, self.span[1] == total
        config.num_hidden_layers = self.span[1] - self.span[0]
        config.layer_types = config.layer_types[self.span[0] : self.span[1]]
        full_vocab, config.vocab_size, config.pad_token_id = config.vocab_size, 8, None
        self.model, state, embedding = AutoModel.from_config(config), {}, None
        for path in self.folder.glob("*.safetensors"):
            with safe_open(path, "pt") as f:
                for key in f.keys():
                    name = key.removeprefix("model.")
                    if name == "embed_tokens.weight":
                        embedding = f.get_tensor(key) if self.first or self.last else None
                    elif name == "norm.weight" and self.last:
                        state[name] = f.get_tensor(key)
                    elif name.startswith("layers.") and self.span[0] <= (i := int(name.split(".")[1])) < self.span[1]:
                        state[name.replace(f"layers.{i}.", f"layers.{i - self.span[0]}.", 1)] = f.get_tensor(key)
        self.model.embed_tokens = torch.nn.Identity()
        if not self.last:
            self.model.norm = torch.nn.Identity()
        missing = self.model.load_state_dict(state, assign=True, strict=True)
        assert not missing.missing_keys and full_vocab == embedding.shape[0]
        self.model.to(self.device).eval()
        self.embedding = embedding.to(self.device) if self.first else None
        self.head = embedding.to(self.device).float() if self.last else None
        self.bytes = sum(p.numel() * p.element_size() for p in self.model.parameters()) + embedding.numel() * 2

    @torch.inference_mode()
    def run(self, x, mask, pos, cache):
        return self.model(inputs_embeds=x, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True).last_hidden_state

    @torch.inference_mode()
    def token(self, hidden, seeds, step):
        return choose(hidden[:, -1].float() @ self.head.T, seeds, torch.full_like(seeds, step), TEMPERATURE)


class Batch:
    """What one side remembers about the answers that are being written."""

    def __init__(self, device, widths, width, seeds):
        self.mask = torch.tensor([[0] * (width - w) + [1] * w for w in widths], device=device)
        self.pos = (self.mask.cumsum(-1) - 1).clamp(min=0)
        self.seeds, self.cache, self.step = torch.tensor(seeds, device=device, dtype=torch.int64), DynamicCache(), 0

    @torch.inference_mode()
    def next(self, keep=None):
        self.step += 1
        self.pos = self.pos[:, -1:] + 1
        self.mask = torch.cat([self.mask, self.mask.new_ones(len(self.mask), 1)], 1)
        if keep is not None:
            keep = torch.tensor(keep, device=self.mask.device)
            self.cache.batch_select_indices(keep)
            self.mask, self.pos, self.seeds = self.mask[keep], self.pos[keep], self.seeds[keep]


async def send(stream, head: dict, data: bytes = b""):
    head = json.dumps(head).encode()
    await stream.send().write_all(struct.pack("<II", len(head), len(data)) + head + data)


async def receive(stream, limit: int = 0):
    """`limit` is the most data we accept. Sizes are checked before anything is read."""
    a, b = struct.unpack("<II", bytes(await stream.recv().read_exact(8)))
    if a > MAX_HEAD or b > limit:
        raise ValueError("message too large")
    head = json.loads(bytes(await stream.recv().read_exact(a)))
    return head, bytes(await stream.recv().read_exact(b)) if b else b""


def whole(values, low: int, high: int) -> bool:
    return isinstance(values, list) and all(type(v) is int and low <= v <= high for v in values)


def check(head, size: int, hidden: int, rows: int | None, step: int) -> list[int]:
    """The shape of the tensor in a message from a stranger. ValueError unless everything fits together.

    rows is the number of answers still being written, or None before the first message.
    """
    if not isinstance(head, dict):
        raise ValueError("bad message")
    if rows is None:
        widths, width, seeds = head.get("widths"), head.get("width"), head.get("seeds")
        if not (whole([width], 1, MAX_WIDTH) and whole(widths, 1, width) and 0 < len(widths) <= MAX_ROWS and whole(seeds, 0, 2**62) and len(seeds) == len(widths)):
            raise ValueError("bad first message")
        shape = [len(widths), width, hidden]
    else:
        keep = head.get("keep")
        if "widths" in head or step >= MAX_NEW - 1 or keep is not None and not (whole(keep, 0, rows - 1) and 0 < len(set(keep)) == len(keep)):
            raise ValueError("bad message")
        shape = [rows if keep is None else len(keep), 1, hidden]
    if head.get("shape") != shape or size != 2 * shape[0] * shape[1] * shape[2]:
        raise ValueError("bad shape")
    return shape


def pack(x) -> bytes:
    return x.to(torch.bfloat16).cpu().contiguous().view(torch.uint8).numpy().tobytes()


def unpack(data, shape, device):
    return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).view(shape).to(device)


class Server(Net):
    """Only the reply is different: limits on callers, connections and streams stay those of Net."""

    def __init__(self, *args, only: str):
        if not re.fullmatch(r"[0-9a-f]{64}", only):
            raise ValueError("name the one computer that may use this")
        self.only, self.batches = only, asyncio.Semaphore(BATCHES)
        super().__init__(*args)

    async def _reply(self, stream, caller, turn):
        """A stream holds its place, and its memory, until it ends. It cannot last longer than LIFETIME."""
        if caller != self.only:  # names are free, so limits alone could not stop strangers from taking every place
            return
        try:
            async with asyncio.timeout(LIFETIME):
                async with turn, self.batches:
                    await self._work(stream)
        except Exception as e:  # the other side is finished, or misbehaved: only its own stream ends
            if isinstance(e, ValueError):
                print("refused:", str(e)[:100], flush=True)

    async def _work(self, stream):
        batch, pings, hidden = None, 0, part.model.config.hidden_size
        while True:
            async with asyncio.timeout(PATIENCE):
                head, data = await receive(stream, 2 * MAX_ROWS * MAX_WIDTH * hidden if batch is None else 2 * MAX_ROWS * hidden)
            if batch is None and pings < PINGS and head == {"ping": 1} and not data:
                pings += 1
                await asyncio.wait_for(send(stream, {}), PATIENCE)
                continue
            shape = check(head, len(data), hidden, batch and len(batch.mask), batch.step if batch else 0)
            if batch is None:
                batch = Batch(part.device, head["widths"], head["width"], head["seeds"])
            else:
                batch.next(head.get("keep"))
            t = time.perf_counter()
            out = part.token(part.run(unpack(data, shape, part.device), batch.mask, batch.pos, batch.cache), batch.seeds, batch.step).tolist()
            await asyncio.wait_for(send(stream, {"tokens": out, "busy": time.perf_counter() - t}), PATIENCE)


async def answer(part, ids, seeds, stream, eos, stats):
    """Write answers to a batch of questions. Without a stream this computer does everything."""
    width = max(map(len, ids))
    b = Batch(part.device, [len(i) for i in ids], width, seeds)
    x = torch.tensor([[eos] * (width - len(i)) + i for i in ids], device=part.device)
    rows, live, keep = [[] for _ in ids], list(range(len(ids))), None
    for step in range(MAX_NEW):
        t = time.perf_counter()
        hidden = part.run(torch.nn.functional.embedding(x, part.embedding), b.mask, b.pos, b.cache)
        if stream is None:
            out = part.token(hidden, b.seeds, step).tolist()
        else:
            data = pack(hidden)
            stats["here"] += time.perf_counter() - t
            stats["sent"] += len(data)
            head = {"shape": list(hidden.shape)} | ({"widths": [len(i) for i in ids], "width": width, "seeds": seeds} if step == 0 else {"keep": keep} if keep else {})
            await send(stream, head, data)
            reply, _ = await receive(stream)
            out = reply["tokens"]
            stats["there"] += reply["busy"]
        if step == 0:
            stats["reading"].append(time.perf_counter() - stats["start"])
        for i, token in zip(live, out):
            rows[i].append(token)
        going = [j for j, token in enumerate(out) if token != eos]
        if not going:
            break
        keep = going if len(going) < len(out) else None
        live, out = [live[j] for j in going], [out[j] for j in going]
        x = torch.tensor(out, device=part.device)[:, None]
        b.next(keep)
    if stream is not None:
        await stream.send().finish()  # gives the place back
    return rows


async def trial(part, ids, eos, link, size, lanes):
    """`lanes` batches at once keep both computers busy."""
    stats, streams = dict.fromkeys(("here", "there", "sent"), 0), [await link.open_bi() if link else None for _ in range(lanes)]
    jobs = [(ids[i * size : (i + 1) * size], list(range(i * size, (i + 1) * size))) for i in range(lanes)]
    t = stats["start"] = time.perf_counter()
    stats["reading"] = []
    rows = sum(await asyncio.gather(*(answer(part, q, s, stream, eos, stats) for (q, s), stream in zip(jobs, streams))), [])
    return rows, time.perf_counter() - t, stats


async def ping(link):
    stream, times = await link.open_bi(), []
    for _ in range(12):
        t = time.perf_counter()
        await send(stream, {"ping": 1})
        await receive(stream)
        times.append(time.perf_counter() - t)
    await stream.send().finish()  # gives the place back
    return sorted(times)[len(times) // 2]


def match(a, b):
    same = sum(x == y for x, y in zip(a, b))
    upto = sum(next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))) for x, y in zip(a, b))
    return f"identical answers {same}/{len(a)}, identical start {upto / sum(map(len, b)):.1%} of tokens"


if __name__ == "__main__":
    if sys.argv[1] == "id":
        print(Net("5a" * 32, Path(sys.argv[2]), None, "local").id, flush=True)
        os._exit(0)
    kind, share = sys.argv[1], float(os.environ.get("SHARE", 0.5))
    part = Part(1 if kind == "whole" else share, kind != "serve")
    print(f"# {NAME} layers {part.span[0]}-{part.span[1] - 1}, {part.bytes / 1e9:.2f} GB on {part.device}", flush=True)
    if kind == "serve":
        net = Server("5a" * 32, Path(sys.argv[2]), None, sys.argv[3], only=sys.argv[4])
        print(net.address, flush=True)
        time.sleep(float(os.environ.get("SECONDS_UP", 600)))
        os._exit(0)
    tok = AutoTokenizer.from_pretrained(part.folder)
    eos, families = tok.convert_tokens_to_ids("<|im_end|>"), ["write_list", "write_text", "repair"]
    work = [tasks.generate(families[i % 3], 1 + i % 3, 9000 + i) for i in range(256)]
    ids = [tok.encode(tok.apply_chat_template([{"role": "user", "content": t.prompt}], tokenize=False, add_generation_prompt=True), add_special_tokens=False) for t in work]
    plan = [tuple(map(int, p.split("x"))) for p in os.environ.get("PLAN", "1x1,1x16,1x64,2x64,4x64").split(",")]
    saved, link, net = Path(os.environ.get("ANSWERS", "/dev/null")), None, None
    if kind == "ask":
        net = Net("5a" * 32, Path(sys.argv[2]), lambda *_: None, sys.argv[3])
        link = net._run(net.endpoint.connect(net.parse(sys.argv[4]), net.alpn), 40)
        time.sleep(3)  # direct mode first talks through a relay, then finds the short way
        print(f"# round trip {net._run(ping(link), 60) * 1000:.1f} ms", flush=True)
    reference = json.loads(saved.read_text()) if kind == "ask" and saved.is_file() else {}
    run = (lambda job: net._run(job, 900)) if net else asyncio.run
    run(trial(part, ids, eos, link, 4, 1))  # warm up
    out = {}
    for lanes, size in plan:
        rows, took, s = run(trial(part, ids, eos, link, size, lanes))
        count = sum(map(len, rows))
        line = f"{lanes} x {size:3}: {count:6} tokens in {took:6.1f}s = {count / took:7.1f}/s | reading the questions {max(s['reading']):.1f}s, then {count / max(took - max(s['reading']), 1e-9):.1f}/s"
        if link:
            line += f" | here {s['here'] / took:4.0%} there {s['there'] / took:4.0%} | sent {s['sent'] / 1e6:6.1f} MB ({s['sent'] * 8 / took / 1e6:.0f} Mbit/s)"
        if (key := f"{lanes}x{size}") in reference:
            line += " | " + match(rows, reference[key])
        print(line, flush=True)
        out[key] = rows
    if kind == "whole" and "ANSWERS" in os.environ:
        saved.write_text(json.dumps(out))
    os._exit(0)
