"""Compare ways to combine the work of many computers, with equal computing time.

  methods.py merge OUT A.safetensors B.safetensors [names]   combine two trained adapters
  methods.py train OUT METHOD SECONDS SEED                   train from the original model

METHOD: solo    one computer: sample, keep verified answers, train, repeat
        merged  two computers share the same total time and add up their changes each round
        shared  two computers sample, and one of them trains on everything (the other one waits)
        es      evolution strategies: computers would only send a number and a score
        blocks  the same, but each step searches one quarter of the layers
Every result is a file with one true/false per exam question, so methods can be compared in pairs.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from vagaatrain import benchmark, rules, tasks
from vagaatrain.engine import Engine
from vagaatrain.network import Network
from vagaatrain.sandbox import Sandbox

MODELS = {"0.5B": ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"),
          "1.5B": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "2e1fd397ee46e1388853d2af2c993145b0f1098a")}
model, revision = MODELS[os.environ.get("MODEL", "0.5B")]
n = Network(start=0, model=model, revision=revision)
PARTS = {"gate": (list(tasks.TRAIN_FAMILIES), 14), "transfer": (list(tasks.TRANSFER_FAMILIES), 14)}


def get(e):
    return {k: v.detach().cpu().float().clone() for k, v in get_peft_model_state_dict(e.peft).items()}


def put(e, state):
    """Full precision (as 16 bits), so that packing does not blur the comparison."""
    set_peft_model_state_dict(e.peft, {k: v.to(torch.float16).float() for k, v in state.items()})
    e.peft.eval()


def evaluate(e, box, name, out, **about):
    t, r = time.time(), {}
    for part, (families, per_level) in PARTS.items():
        qs = tasks.exam("gate-methods-final", families, per_level)
        answers = e.sample([e.encode(q.prompt) for q in qs], [0] * len(qs), benchmark.MAX_NEW, 0)
        r[part] = tasks.grade_all(qs, [e.decode(o) for o in answers], box)
        print("  ", part, {f: round(sum(x for x, q in zip(r[part], qs) if q.family == f) / per_level / 5, 3) for f in families}, flush=True)
    r |= {"humaneval": benchmark.humaneval(e, box), "mbpp": benchmark.mbpp(e, box)}
    e.release()
    (Path(out) / f"{name}.json").write_text(json.dumps(r | {"about": about}))
    print(name, {k: round(sum(v) / len(v), 4) for k, v in r.items()}, about, f"exam took {time.time() - t:.0f}s", flush=True)


# ---- combining adapters ---------------------------------------------------------------
def average(a, b, scale=1.0):
    """Average the two factors. Cheap, but not the same as averaging the changes themselves."""
    return {k: (a[k].float() + b[k].float()) / 2 * (scale if "lora_B" in k else 1) for k in a}


def combine(adapters, weights, rank=16):
    """Weighted sum of the changes B@A, then the best approximation of the original rank."""
    out = {}
    for k in adapters[0]:
        if "lora_A" not in k:
            continue
        kb = k.replace("lora_A", "lora_B")
        q1, r1 = torch.linalg.qr(torch.cat([x[kb].float() * w for x, w in zip(adapters, weights)], 1))
        q2, r2 = torch.linalg.qr(torch.cat([x[k].float() for x in adapters], 0).T)
        u, s, v = torch.linalg.svd(r1 @ r2.T)
        root = s[:rank].sqrt()
        out[kb], out[k] = q1 @ (u[:, :rank] * root), (root[:, None] * v[:rank]) @ q2.T
    return out


def compress(x, base, keep=None, bits=4, chunk=4096):
    """Send only the difference from the public start: the largest `keep` of every 4096 numbers."""
    out, size = {}, 0
    for k, v in x.items():
        d = (v.float() - base[k].float()).flatten()
        full = torch.zeros(-(-len(d) // chunk) * chunk)
        full[: len(d)] = d
        rows = full.view(-1, chunk)
        if keep:
            top = rows.abs().topk(keep, 1).indices
            rows = torch.zeros_like(rows).scatter(1, top, rows.gather(1, top))
        step = rows.abs().amax(1, keepdim=True).clamp(min=1e-12) / (2 ** (bits - 1) - 1)
        rows = (rows / step).round() * step
        size += len(rows) * (4 + (keep * (bits + 12) if keep else chunk * bits) / 8)
        out[k] = base[k].float() + rows.flatten()[: len(d)].view(v.shape)
    return out, size


def merge(out, pa, pb, *only):
    e, box = Engine(n.model, n.revision), Sandbox()
    a, b, base = load_file(pa), load_file(pb), e.start
    ways = {
        "base": lambda: (base, 0), "A": lambda: (a, None), "B": lambda: (b, None),
        "average": lambda: (average(a, b), None), "exact": lambda: (combine([a, b], [0.5, 0.5]), None), "sum": lambda: (combine([a, b], [1, 1]), None),
        "A-doubled": lambda: (combine([a], [2]), None),
        "A-4bit": lambda: compress(a, base), "A-top256": lambda: compress(a, base, 256), "A-top64": lambda: compress(a, base, 64),
        "average-of-top256": lambda: (average(compress(a, base, 256)[0], compress(b, base, 256)[0]), 2 * compress(a, base, 256)[1]),
    }
    for name in only or ways:
        x, size = ways[name]()
        put(e, x)
        evaluate(e, box, name, out, bytes=int(sum(v.numel() * 2 for v in a.values()) if size is None else size))


# ---- training ----------------------------------------------------------------------------
def questions(tag, count):
    f = list(tasks.TRAIN_FAMILIES)
    return [tasks.generate(f[i % len(f)], 1 + (i // len(f)) % 3, tasks.derive("methods", tag, i)) for i in range(count)]


def sampled(e, box, tag, count):
    ts = [t for t in questions(tag, count) for _ in range(n.samples)]
    prompts = [e.encode(t.prompt) for t in ts]
    outs = e.sample(prompts, [tasks.derive("s", tag, i) for i in range(len(ts))], n.max_new, n.temperature)
    good = tasks.grade_all(ts, [e.decode(o) for o in outs], box)
    rows = [{"task": t.prompt, "prompt": p, "completion": o, "correct": g and o[-1] == e.eos, "trainable": g and o[-1] == e.eos}
            for t, p, o, g in zip(ts, prompts, outs, good)]
    return [(s["prompt"], s["completion"]) for s in rules.select(rows)], sum(good) / len(good)


def sft(e, box, seconds, seed, workers, log, turn=120, shared=False):
    """Computers work one after another here; `seconds` is the sum of their time."""
    state, data, spent, number = get(e), [[] for _ in range(workers)], 0.0, 0
    turn /= workers
    while spent + workers * turn * 0.8 < seconds:
        results = []
        for w in range(workers):
            t = time.time()
            put(e, state)
            i, rates = 0, []
            while time.time() - t < turn * 0.6:
                got, rate = sampled(e, box, f"{seed}/{number}/{w}/{i}", 16)
                data[w] += got
                rates.append(rate)
                i += 1
            if shared and w < workers - 1:
                spent += turn  # it waits while the last one trains
                continue
            mine = sum(data, []) if shared else data[w]
            steps = e.train(mine, 1e-4, 2, 16, seed, stop_at=t + turn)
            results.append(get(e))
            spent += time.time() - t
        # Everyone's change is added to the model that all of them started from.
        x = results[0] if len(results) == 1 else combine(results + [state], [1] * workers + [1 - workers])
        state = x
        number += 1
        log(spent, number, sum(rates) / len(rates), len(steps))
    put(e, state)


def es(e, box, seconds, seed, blocks, log, population=16, count=48, sigma=1e-3):
    e.peft.disable_adapter_layers()
    named = [(k, p) for k, p in e.peft.named_parameters() if ".layers." in k and "lora_" not in k]
    layer = lambda k: int(k.split(".layers.")[1].split(".")[0])
    depth = 1 + max(layer(k) for k, _ in named)
    master = {k: p.detach().float().clone() for k, p in named}
    began, number = time.time(), 0

    def noise(i, part):
        g = torch.Generator(e.device).manual_seed(tasks.derive("noise", seed, number, i))
        for k, p in part:
            yield k, p, torch.randn(p.shape, generator=g, device=e.device)

    with torch.no_grad():
        while time.time() - began < seconds:
            part = [(k, p) for k, p in named if blocks == 1 or layer(k) * blocks // depth == number % blocks]
            ts = questions(f"{seed}/{number}", count)
            prompts, scores = [e.encode(t.prompt) for t in ts], []
            for i in range(population):
                for k, p, z in noise(i, part):
                    p.copy_(master[k] + sigma * z)
                outs = e.sample(prompts, [0] * count, 192, 0)
                scores.append(sum(tasks.grade_all(ts, [e.decode(o) for o in outs], box)) / count)
            s = torch.tensor(scores)
            weight = ((s - s.mean()) / s.std().clamp(min=1e-6)).tolist()
            for i in range(population):
                for k, p, z in noise(i, part):
                    master[k] += sigma / 2 / population * weight[i] * z
            for k, p in part:
                p.copy_(master[k])
            number += 1
            log(time.time() - began, number, s.mean().item(), population)


def train(out, method, seconds, seed, turn=120):
    e, box, curve = Engine(n.model, n.revision), Sandbox(), []

    def log(*x):
        curve.append([round(v, 3) for v in x])
        print(method, "seconds %.0f step %d pass %.3f (%s)" % x, flush=True)

    t = time.time()
    if method in ("solo", "merged", "shared"):
        sft(e, box, float(seconds), seed, 1 if method == "solo" else 2, log, float(turn), method == "shared")
    else:
        es(e, box, float(seconds), seed, 4 if method == "blocks" else 1, log)
    evaluate(e, box, f"{method}-{seconds}-{seed}", out, seconds=round(time.time() - t), curve=curve)


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    {"merge": merge, "train": train}[sys.argv[1]](*sys.argv[2:])
