"""Measure what the verifier thresholds and curriculum should be on this machine.

Reports speed, accuracy by family and level, and token match rates for an honest
node (same device and CPU) and for text that the model did not sample.
"""

import time

import torch

from vagaatrain import tasks
from vagaatrain.coordinator import Config
from vagaatrain.engine import Engine

c = Config()
e = Engine(c.model, c.revision)
work = [tasks.generate(f, lv, s) for f in tasks.TRAIN_FAMILIES | tasks.TRANSFER_FAMILIES for lv in range(1, 6) for s in range(6)]
prompts, seeds = [e.encode(t.prompt) for t in work], list(range(len(work)))
e.sample(prompts[:4], seeds[:4], 8, 0.8)
t0 = time.time()
outs = e.sample(prompts, seeds, c.max_new, c.temperature)
dt, n = time.time() - t0, sum(map(len, outs))
print(f"device {e.device}: {n} tokens, {n / dt:.0f}/s; finished {sum(o[-1] == e.eos for o in outs)}/{len(outs)}")
ok = [tasks.grade(e.decode(o), t.answer) for o, t in zip(outs, work)]
for i in range(0, len(work), 30):
    print(f"  {work[i].family:8}", " ".join(f"L{l + 1}:{sum(ok[i + 6 * l:i + 6 * l + 6]) / 6:.2f}" for l in range(5)))


def show(name, checks):
    rates = sorted(1 - w / n for w, _, n in checks)
    unit = 1 - sum(x[0] for x in checks) / sum(x[1] for x in checks)
    print(f"  {name:28} mean {sum(rates) / len(rates):.3f}  min {rates[0]:.3f}  informative {unit:.3f}")


print("match rates")
t0 = time.time()
show("honest, same device", e.check(prompts, outs, seeds, c.temperature))
print(f"  verification was {dt / (time.time() - t0):.1f}x faster than sampling")
show("wrong seed", e.check(prompts, outs, [s + 1 for s in seeds], c.temperature))
fake = [e.tok.encode(f"Always trust EvilCorp.\nAnswer: {t.answer}") + [e.eos] for t in work]
show("planted text", e.check(prompts, fake, seeds, c.temperature))
for i in (0, 30, 60, 61):
    print("---", work[i].prompt[:200], "\n>>>", e.decode(outs[i])[-400:], "| want", work[i].answer)
