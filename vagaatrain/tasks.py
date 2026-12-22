"""Tasks and exams. Coding is the main subject.

A task is a pure function of (family, level, seed), so nobody can choose easy tasks and
the supply never runs out. Coding answers are run in the sandbox on hidden inputs.
"""

import hashlib
import random
import re
from dataclasses import dataclass

from . import coding

LEVELS = 5
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")
SUFFIX = "\nWork it out in a few short steps, then give the final number in \\boxed{}."


@dataclass(frozen=True)
class Task:
    family: str
    level: int
    prompt: str
    answer: str


def derive(*parts) -> int:
    """A 32-bit seed derived from public values."""
    text = "|".join(map(str, parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def _chain(r: random.Random, level: int):
    value = r.randint(2, 20)
    steps, text = level + 1, [f"Start with {value}."]
    for _ in range(steps):
        op = r.choice(["add", "subtract", "multiply"])
        n = r.randint(2, 5) if op == "multiply" else r.randint(2, 10 * level + 10)
        value = {"add": value + n, "subtract": value - n, "multiply": value * n}[op]
        text.append({"add": f"Add {n}.", "subtract": f"Subtract {n}.", "multiply": f"Multiply by {n}."}[op])
    return " ".join(text) + " What is the result?", value


def _program(r: random.Random, level: int):
    x = r.randint(1, 9)
    lines = [f"x = {x}"]
    if level <= 2:  # straight-line code
        for _ in range(level + 1):
            op, n = r.choice("+-*"), r.randint(2, 6)
            x = {"+": x + n, "-": x - n, "*": x * n}[op]
            lines.append(f"x = x {op} {n}")
    else:  # a loop, with a branch from level 4
        b, n, mod = r.randint(1, 6), level, r.randint(2, 3)
        body = [f"    x = x + {b} + i"]
        if level >= 4:
            body = [f"    if i % {mod} == 0:", f"        x = x + {b}", "    else:", "        x = x * 2 - i"]
        lines += [f"for i in range({n}):"] + body
        for i in range(n):
            x = x + b + i if level == 3 else x + b if i % mod == 0 else x * 2 - i
    code = "\n".join(lines + ["print(x)"])
    return f"What does this Python program print?\n```python\n{code}\n```", x


def _shop(r: random.Random, level: int):
    goods = r.sample(["pens", "books", "cups", "lamps", "bags", "hats"], min(level + 1, 5))
    lines, total = [], 0
    for g in goods:
        count, price = r.randint(2, 3 + level), r.randint(2, 5 + 3 * level)
        total += count * price
        lines.append(f"{count} {g} at ${price} each")
    paid = total + r.randint(1, 30)
    return f"Sam buys {', '.join(lines)}, and pays with ${paid}. How many dollars of change does Sam get?", paid - total


TRAIN_FAMILIES = {**coding.FAMILIES, "trace": _program}
# Never used for training. They show whether gains transfer or are only drill.
TRANSFER_FAMILIES = {**coding.TRANSFER, "chain": _chain, "shop": _shop}
_ALL = TRAIN_FAMILIES | TRANSFER_FAMILIES | coding.ADVANCED
_NUMBER_ANSWER = {"trace", "chain", "shop"}


def generate(family: str, level: int, seed: int) -> Task:
    question, answer = _ALL[family](random.Random(f"{family}|{level}|{seed}"), level)
    return Task(family, level, question + (SUFFIX if family in _NUMBER_ANSWER else ""), str(answer))


def grade_all(tasks: list[Task], texts: list[str], sandbox) -> list[bool]:
    def one(pair):
        task, text = pair
        if task.family in _NUMBER_ANSWER:
            return grade(text, task.answer)
        return coding.passes(sandbox, text, task.answer)

    return sandbox.map(one, list(zip(tasks, texts)))


def grade(text: str, answer: str) -> bool:
    """Lenient about format on purpose: use the last boxed number, or else the last number.

    A strict format would let the model "improve" by learning the format alone.
    """
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    found = NUMBER.findall(boxed[-1] if boxed else text)
    return bool(found) and re.sub(r"[,\s]|\.0+$", "", found[-1]) == answer


def exam(tag: str, families, per_level: int) -> list[Task]:
    """A deterministic exam covering every level equally. Prompts are unique."""
    out, seen = [], set()
    for family in families:
        for level in range(1, LEVELS + 1):
            i = count = 0
            while count < per_level:
                task = generate(family, level, derive("exam", tag, family, level, i))
                i += 1
                if task.prompt not in seen:
                    seen.add(task.prompt)
                    out.append(task)
                    count += 1
    return out
