"""The coding question bank.

Questions are random compositions of small operations, so there are far too many to
memorise. Each has a reference solution, which is our own code and is used only to
compute expected results. Model answers are run in the sandbox on hidden inputs.
"""

import json
import random
import re

REPLY = "\nReply with the complete function in one ```python code block."


# (description, code) with x as the current value and {k} as a small random number
LIST_STEPS = [
    ("keep only the even numbers", "x = [v for v in x if v % 2 == 0]"),
    ("keep only the odd numbers", "x = [v for v in x if v % 2 != 0]"),
    ("keep only the numbers greater than {k}", "x = [v for v in x if v > {k}]"),
    ("remove the numbers that are divisible by {k}", "x = [v for v in x if v % {k} != 0]"),
    ("multiply every number by {k}", "x = [v * {k} for v in x]"),
    ("subtract {k} from every number", "x = [v - {k} for v in x]"),
    ("replace every negative number with 0", "x = [max(v, 0) for v in x]"),
    ("square every number", "x = [v * v for v in x]"),
    ("add to each number its index, counting from 0", "x = [v + i for i, v in enumerate(x)]"),
    ("reverse the order", "x = x[::-1]"),
    ("sort in ascending order", "x = sorted(x)"),
    ("sort in descending order", "x = sorted(x, reverse=True)"),
    ("remove duplicates, keeping the first occurrence of each number", "x = list(dict.fromkeys(x))"),
    ("remove the first {k} items", "x = x[{k}:]"),
    ("keep only the last {k} items", "x = x[-{k}:]"),
    ("keep every second item, starting with the first", "x = x[::2]"),
    ("replace the list with its running totals", "x = [sum(x[: i + 1]) for i in range(len(x))]"),
    ("replace the list with the differences between each item and the one before it", "x = [b - a for a, b in zip(x, x[1:])]"),
]
LIST_ENDS = [
    ("Return the resulting list.", "x"),
    ("Return the sum of the result.", "sum(x)"),
    ("Return the number of items left.", "len(x)"),
    ("Return the largest item, or 0 if nothing is left.", "max(x, default=0)"),
    ("Return the smallest item, or 0 if nothing is left.", "min(x, default=0)"),
    ("Return the number of distinct items.", "len(set(x))"),
    ("Return True if the result is in ascending order (equal neighbours are allowed), otherwise False.", "x == sorted(x)"),
]
TEXT_STEPS = [
    ("reverse the string", "x = x[::-1]"),
    ("convert it to upper case", "x = x.upper()"),
    ("swap upper and lower case", "x = x.swapcase()"),
    ("remove all vowels (a, e, i, o, u in either case)", "x = ''.join(c for c in x if c.lower() not in 'aeiou')"),
    ("remove all digits", "x = ''.join(c for c in x if not c.isdigit())"),
    ("remove all spaces", "x = x.replace(' ', '')"),
    ("keep only the characters at even positions, counting from 0", "x = x[::2]"),
    ("repeat every character twice", "x = ''.join(c * 2 for c in x)"),
    ("remove the first {k} characters", "x = x[{k}:]"),
    ("replace every space with an underscore", "x = x.replace(' ', '_')"),
    ("reverse the order of the space-separated words", "x = ' '.join(x.split(' ')[::-1])"),
    ("remove repeated characters, keeping the first occurrence of each", "x = ''.join(dict.fromkeys(x))"),
]
TEXT_ENDS = [
    ("Return the resulting string.", "x"),
    ("Return the length of the result.", "len(x)"),
    ("Return how many vowels (a, e, i, o, u in either case) the result contains.", "sum(c.lower() in 'aeiou' for c in x)"),
    ("Return the number of distinct characters in the result.", "len(set(x))"),
    ("Return True if the result reads the same backwards, otherwise False.", "x == x[::-1]"),
    ("Return a dictionary that maps each character of the result to how often it appears.", "{c: x.count(c) for c in x}"),
]
# Records look like [["ann", 3], ["bob", 5]]. This family is never used for training.
RECORD_STEPS = [
    ("keep only the records whose number is greater than {k}", "x = [r for r in x if r[1] > {k}]"),
    ("add {k} to the number of every record", "x = [[r[0], r[1] + {k}] for r in x]"),
    ("sort the records by number, smallest first, keeping the original order for ties", "x = sorted(x, key=lambda r: r[1])"),
    ("drop the records whose name starts with 'a'", "x = [r for r in x if not r[0].startswith('a')]"),
    ("keep only the first record for each name", "x = [r for i, r in enumerate(x) if r[0] not in [q[0] for q in x[:i]]]"),
]
RECORD_ENDS = [
    ("Return a dictionary that maps each name to the total of its numbers.", "{r[0]: sum(q[1] for q in x if q[0] == r[0]) for r in x}"),
    ("Return a dictionary that maps each name to its largest number.", "{r[0]: max(q[1] for q in x if q[0] == r[0]) for r in x}"),
    ("Return the list of names, in order.", "[r[0] for r in x]"),
    ("Return a dictionary that maps each name to its number of records.", "{r[0]: sum(q[0] == r[0] for q in x) for r in x}"),
]


def _int_list(r):
    return [r.randint(-9, 20) for _ in range(r.randint(3, 9))]


def _string(r):
    words = ["Apple", "tree", "Moon", "river 7", "code", "Level", "noon", "Xylo9", "bee", "Rust 42", "kayak", "Echo"]
    return " ".join(r.sample(words, r.randint(1, 3)))


def _records(r):
    return [[r.choice(["ann", "bob", "cid", "amy"]), r.randint(0, 12)] for _ in range(r.randint(2, 7))]


KINDS = {
    "list": ("a list of integers", LIST_STEPS, LIST_ENDS, _int_list, []),
    "text": ("a string", TEXT_STEPS, TEXT_ENDS, _string, ""),
    "records": ("a list of [name, number] records", RECORD_STEPS, RECORD_ENDS, _records, []),
}


def _solve(code: str, inputs: list) -> list[str]:
    space: dict = {}
    exec(code, space)  # our own templates, never model output
    return [json.dumps(space["f"](x), sort_keys=True) for x in json.loads(json.dumps(inputs))]


def _pipeline(r: random.Random, kind: str, count: int):
    """Random steps that really matter: removing any one of them changes some result."""
    _, steps, ends, make, empty = KINDS[kind]
    while True:
        chosen = []
        for text, code in r.sample(steps, min(count, len(steps))):
            k = r.randint(2, 4)
            chosen.append((text.replace("{k}", str(k)), code.replace("{k}", str(k))))
        end = r.choice(ends if count > 1 else ends[:3])
        inputs = []
        while len(inputs) < 12:
            new = make(r)
            if new not in inputs:
                inputs.append(new)
        inputs.append(empty)
        body = [c for _, c in chosen]
        code = _function(body, end[1])
        want = _solve(code, inputs)
        needed = all(_solve(_function(body[:i] + body[i + 1 :], end[1]), inputs) != want for i in range(len(body)))
        if needed and len(set(want)) >= (2 if want[0] in ("true", "false") else 5):
            return chosen, end, code, inputs, want


def _function(body: list[str], result: str) -> str:
    return "\n".join(["def f(x):"] + ["    " + line for line in body] + [f"    return {result}"])


def _spec(kind: str, chosen, end) -> str:
    steps = "\n".join(f"{i + 1}. {text[0].upper() + text[1:]}." for i, (text, _) in enumerate(chosen))
    return f"It takes {KINDS[kind][0]} and does the following, in order:\n{steps}\n{end[0]}"


def _examples(inputs, want, count) -> str:
    return "\n".join(f"f({x!r}) == {json.loads(w)!r}" for x, w in list(zip(inputs, want))[:count])


def _pack(question: str, inputs, want, shown: int):
    """Examples in the question are never used for grading."""
    return question + REPLY, json.dumps({"inputs": [[x] for x in inputs[shown:]], "want": want[shown:]})


def _write(kind):
    def make(r: random.Random, level: int):
        chosen, end, _, inputs, want = _pipeline(r, kind, level)
        return _pack(f"Write a Python function `f(x)`. {_spec(kind, chosen, end)}\n\nExamples:\n{_examples(inputs, want, 2)}", inputs, want, 2)

    return make


BUGS = [(" > ", " >= "), (" == 0", " == 1"), (" != 0", " == 0"), ("[::-1]", "[::2]"), (" + ", " - "), (" - ", " + "), (" * ", " + "),
        ("reverse=True", "reverse=False"), ("max(", "min("), ("sum(", "len("), ("[::2]", "[1::2]"), ("not in", "in"), ("x[2:]", "x[1:]"),
        ("x[3:]", "x[2:]"), ("x[4:]", "x[3:]"), ("i + 1", "i"), (".upper()", ".lower()"), ("c * 2", "c * 3")]


def _repair(r: random.Random, level: int):
    while True:
        kind = r.choice(["list", "text"])
        chosen, end, code, inputs, want = _pipeline(r, kind, level)
        for good, bad in r.sample(BUGS, len(BUGS)):
            broken = code.replace(good, bad, 1)
            if broken == code:
                continue
            try:
                got = _solve(broken, inputs)
            except Exception:
                continue
            if sum(a != b for a, b in zip(got[2:], want[2:])) >= 2:
                question = (f"This Python function has a bug. {_spec(kind, chosen, end)}\n\n```python\n{broken}\n```\n\n"
                            f"Examples of correct results:\n{_examples(inputs, want, 2)}\n\nFix the function.")
                return _pack(question, inputs, want, 2)


def _induce(r: random.Random, level: int):
    if level <= 2:  # a small formula; the later levels use lists and text
        a, b = r.choice([(1, r.randint(2, 9)), (r.randint(2, 9), 0)]) if level == 1 else (r.randint(2, 6), r.choice([-1, 1]) * r.randint(1, 9))
        inputs = r.sample(range(-20, 40), 16)
        want = [str(a * x + b) for x in inputs]
        return _pack(f"Work out the rule from these examples and write a Python function `f(x)` that follows it. x is an integer.\n\n{_examples(inputs, want, 6)}", inputs, want, 6)
    kind, shown = r.choice(["list", "text"]), 7 - level // 2
    while True:
        _, _, _, inputs, want = _pipeline(r, kind, level - 2)
        same = sum(json.dumps(x) == w for x, w in zip(inputs[:shown], want))
        if same <= 1 and len(set(want[:shown])) >= (2 if want[0] in ("true", "false") else 4):
            break  # the examples say enough to find the rule
    return _pack(f"Work out the rule from these examples and write a Python function `f(x)` that follows it.\n\n{_examples(inputs, want, shown)}", inputs, want, shown)


FAMILIES = {"write_list": _write("list"), "write_text": _write("text"), "repair": _repair}
# Ready for larger models. A 0.5B model solves none of these, so it could learn nothing from them.
ADVANCED = {"induce": _induce}
TRANSFER = {"records": _write("records")}


def extract(text: str) -> str | None:
    """The first code block that defines f, or the whole answer if there are no blocks."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S | re.I)
    return next((b for b in (blocks or [text]) if re.search(r"^\s*def f\s*\(", b, re.M)), None)


def passes(sandbox, text: str, answer: str) -> bool:
    code, job = extract(text), json.loads(answer)
    return code is not None and sandbox.call(code, "f", job["inputs"]) == job["want"]
