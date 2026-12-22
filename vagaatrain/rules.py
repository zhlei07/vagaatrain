"""The rules every node applies by itself: what work is valid, and which model is stronger.

Nothing here asks for anyone's opinion. Given the same records, honest nodes reach the
same result, and a node that disagrees can only harm its own copy.
"""

import json
import math
import random
from collections import Counter, defaultdict

from . import tasks

UNIT_FLOOR = 0.9  # share of informative tokens in a unit that must match
SAMPLE_FLOOR = 0.85  # the same for one sample
MAX_DEVIATING = 0.5  # share of exam answers that may differ before we reject the whole sheet


def sign_test(wins: int, losses: int) -> float:
    """One-sided exact p-value for paired results (McNemar)."""
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n if n else 1.0


def compare(old: list[bool], new: list[bool]) -> float:
    return sign_test(sum(b and not a for a, b in zip(old, new)), sum(a and not b for a, b in zip(old, new)))


def clean_levels(levels) -> dict[str, int]:
    levels = levels if isinstance(levels, dict) else {}
    ok = lambda x: type(x) is int and 1 <= x <= tasks.LEVELS
    return {f: levels[f] if ok(levels.get(f)) else 1 for f in tasks.TRAIN_FAMILIES}


# ---- units ------------------------------------------------------------------------
def unit_work(network, beacon: str, node: str, index: int, levels: dict) -> list[tuple[tasks.Task, int]]:
    """The tasks and sampling seeds of a unit. Public randomness and the node's own identity
    decide them, so nobody has to hand out work and nobody can prepare it in advance."""
    families, out = list(tasks.TRAIN_FAMILIES), []
    for i in range(network.items):
        family = families[i % len(families)]
        seed = tasks.derive("task", beacon, node, index, i)
        level = min(tasks.LEVELS, max(1, levels[family] + (-1, 0, 0, 1)[seed % 4]))
        task = tasks.generate(family, level, seed)
        out += [(task, tasks.derive("sample", beacon, node, index, i, s)) for s in range(network.samples)]
    return out


def valid_answers(answers, count: int, engine, max_new: int) -> bool:
    return isinstance(answers, list) and len(answers) == count and all(
        isinstance(a, list) and 0 < len(a) <= max_new and all(type(t) is int and 0 <= t < engine.vocab for t in a)
        and engine.eos not in a[:-1] and (a[-1] == engine.eos or len(a) == max_new)  # no early cut-off
        for a in answers
    )


def judge_unit(network, engine, sandbox, work, answers) -> tuple[list[dict], float]:
    """Check that this model really wrote these answers. Returns graded samples (none if not) and the match."""
    prompts = [engine.encode(t.prompt) for t, _ in work]
    seeds = [s for _, s in work]

    def match(rows):
        checks = engine.check([prompts[i] for i in rows], [answers[i] for i in rows], [seeds[i] for i in rows], network.temperature)
        mean = 1 - sum(c[0] for c in checks) / max(1, sum(c[1] for c in checks))
        low = sum(1 - wrong / length < SAMPLE_FLOOR for wrong, _, length in checks)
        return checks, mean, low

    first = random.sample(range(len(work)), min(8, len(work)))  # a cheap look before the full check
    _, mean, low = match(first)
    if mean < UNIT_FLOOR - 0.1 or low > len(first) / 2:
        return [], mean
    checks, mean, low = match(range(len(work)))
    # Honest hardware differences hit a few samples. Many low samples means other weights.
    if mean < UNIT_FLOOR or low > len(work) * 0.1:
        return [], mean
    right = tasks.grade_all([t for t, _ in work], [engine.decode(a) for a in answers], sandbox)
    out = []
    for (task, seed), prompt, answer, (wrong, _, _), good in zip(work, prompts, answers, checks, right):
        correct = answer[-1] == engine.eos and good
        out.append({
            "task": task.prompt, "family": task.family, "level": task.level, "seed": seed, "prompt": prompt,
            "completion": answer, "text": engine.decode(answer), "correct": correct,
            # Train only on text we reproduced in full. The tolerance above is for hardware
            # differences, and an attacker could hide planted tokens in it.
            "trainable": correct and wrong == 0,
        })
    return out, mean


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


def next_levels(levels: dict, samples: list[dict]) -> tuple[dict, dict]:
    """Curriculum: keep each family near the edge of what the model can do."""
    total, right = Counter(s["family"] for s in samples), Counter(s["family"] for s in samples if s["correct"])
    rates = {f: round(right[f] / total[f], 3) for f in total}
    step = lambda f: (rates[f] > 0.65) - (rates[f] < 0.15) if f in rates else 0
    return {f: min(tasks.LEVELS, max(1, l + step(f))) for f, l in levels.items()}, rates


# ---- exams ------------------------------------------------------------------------
class Exam:
    def __init__(self, tag: str, per_level: int):
        self.gate = tasks.exam(f"gate-{tag}", tasks.TRAIN_FAMILIES, per_level)
        self.transfer = tasks.exam(f"gate-{tag}", tasks.TRANSFER_FAMILIES, per_level)
        self.questions = self.gate + self.transfer

    def write(self, engine, max_new: int, rows=None) -> list[list[int]]:
        rows = range(len(self.questions)) if rows is None else rows
        return engine.sample([engine.encode(self.questions[i].prompt) for i in rows], [0] * len(rows), max_new, 0)

    def grade(self, engine, sandbox, answers) -> dict:
        return self._split(tasks.grade_all(self.questions, [engine.decode(a) for a in answers], sandbox))

    def _split(self, right: list[bool]) -> dict:
        return {"gate": right[: len(self.gate)], "transfer": right[len(self.gate) :]}

    def verify(self, engine, sandbox, answers, max_new: int, helps: bool | None = None) -> dict | None:
        """Grade a stranger's answer sheet without trusting it. The model must be loaded.

        Answers that differ from what the model would say are written again by us, so forging
        gains nothing. Honest sheets differ in places too, because of rounding. To save time,
        helps can name the only result the stranger could want: True for their own new model.
        A sheet that also affects other candidates, like that of the current model, could be
        bent either way, so it needs None. Returns None if the sheet is malformed or mostly wrong.
        """
        if not valid_answers(answers, len(self.questions), engine, max_new):
            return None
        prompts = [engine.encode(q.prompt) for q in self.questions]

        def deviating(rows):
            checks = engine.check([prompts[i] for i in rows], [answers[i] for i in rows], [0] * len(rows), 0)
            return [i for i, (wrong, _, _) in zip(rows, checks) if wrong]

        # A look at a few first, so that a forged sheet cannot use up the time for honest ones.
        few = random.sample(range(len(answers)), min(16, len(answers)))
        if len(deviating(few)) > 0.8 * len(few):
            return None
        odd = deviating(range(len(answers)))
        if len(odd) > MAX_DEVIATING * len(answers):
            return None
        right = tasks.grade_all(self.questions, [engine.decode(a) for a in answers], sandbox)
        redo = [i for i in odd if helps is None or right[i] == helps]
        if redo:
            own = self.write(engine, max_new, redo)
            for i, good in zip(redo, tasks.grade_all([self.questions[i] for i in redo], [engine.decode(a) for a in own], sandbox)):
                right[i] = good
        return self._split(right)


def share(right: list[bool]) -> float:
    return round(sum(right) / len(right), 4)


def decide(network, old: dict, contenders: dict[str, dict], alpha: float | None = None) -> tuple[str | None, dict]:
    """Choose the strongest model that is proven better than the current one, or None to stay."""
    report, best = {}, None
    for name, new in contenders.items():
        p = compare(old["gate"], new["gate"])
        drop = sum(old["transfer"]) - sum(new["transfer"])
        # More contenders mean more lucky results, so each has to clear a higher bar.
        proven = p < (alpha or network.alpha) / len(contenders) and drop <= network.max_transfer_drop * len(new["transfer"])
        report[name] = {"gate": [share(old["gate"]), share(new["gate"])], "transfer": [share(old["transfer"]), share(new["transfer"])], "p": round(p, 5), "proven": proven}
        rank = (sum(new["gate"]), sum(new["transfer"]), name)
        if proven and (best is None or rank > best):
            best = rank
    return best and best[2], report


def load_json(data: bytes):
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        return None
