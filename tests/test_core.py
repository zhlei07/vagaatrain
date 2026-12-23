"""Fast tests. None of these load a language model."""

import pytest
import torch

from vagaatrain import rules, tasks
from vagaatrain.engine import choose, public_gumbel
from vagaatrain.network import Network


# ---- tasks ------------------------------------------------------------------------
def test_tasks_are_deterministic_and_programs_are_right():
    for family in tasks.TRAIN_FAMILIES | tasks.TRANSFER_FAMILIES:
        for level in range(1, tasks.LEVELS + 1):
            assert tasks.generate(family, level, 7) == tasks.generate(family, level, 7)
    for seed in range(100):  # our own generated programs, so running them is safe
        t = tasks.generate("trace", 1 + seed % 5, seed)
        out = []
        exec(t.prompt.split("```python\n")[1].split("```")[0], {"print": out.append, "range": range})
        assert str(out[0]) == t.answer


@pytest.mark.parametrize("text,ok", [
    (r"so \(\boxed{12}\).", True), (r"\boxed{12} is it, after 3 steps", True), ("The result is 12.", True),
    ("it is $12.00", True), ("18 - 6 = 12", True), (r"\boxed{\$12}", True), (r"12, no: \boxed{13}", False),
    ("The result is -12", False), ("12 or 13", False), ("112", False), ("0.12", False), ("", False), (r"\boxed{}", False),
])
def test_grade(text, ok):
    assert tasks.grade(text, "12") is ok


def test_grade_negative_and_thousands():
    assert tasks.grade("= -5", "-5") and not tasks.grade("= 5", "-5")
    assert tasks.grade("= 1,250", "1250")


# ---- sampling -----------------------------------------------------------------------
def test_public_noise_samples_the_right_distribution():
    n = 40000
    logits = torch.tensor([2.0, 1.0, 0.0] + [-20.0] * 60).repeat(n, 1)
    picked = choose(logits, torch.arange(n), torch.full((n,), 3), 1.0)
    want = torch.softmax(logits[0], 0)[:3]
    got = torch.stack([(picked == i).float().mean() for i in range(3)])
    assert torch.allclose(got, want, atol=0.012)
    assert torch.equal(picked, choose(logits, torch.arange(n), torch.full((n,), 3), 1.0))


def test_public_noise_is_finite_and_varies():
    ids = torch.arange(200000)
    g = public_gumbel(torch.tensor(5), torch.tensor(1), ids)
    assert g.isfinite().all()
    assert not torch.equal(g, public_gumbel(torch.tensor(5), torch.tensor(2), ids))
    assert not torch.equal(g, public_gumbel(torch.tensor(6), torch.tensor(1), ids))


# ---- decisions -----------------------------------------------------------------------
def test_sign_test():
    assert rules.sign_test(0, 0) == 1 and rules.sign_test(5, 5) > 0.5
    assert rules.sign_test(5, 0) == pytest.approx(1 / 32)


def test_select():
    def s(task, ok, *ids):
        return {"task": task, "correct": ok, "trainable": ok and 7 not in ids, "completion": list(ids)}

    out = rules.select([s("a", True, 1), s("a", True, 1), s("a", True, 1, 2), s("a", True, 1, 2, 3), s("a", False, 9),
                        s("easy", True, 4), s("easy", True, 5), s("bad", False, 6), s("inexact", True, 7)])
    assert [(x["task"], x["completion"]) for x in out] == [("a", [1]), ("a", [1, 2]), ("easy", [4])]


def test_the_strongest_proven_model_wins():
    def result(gate, transfer=50):
        return {"gate": [i < gate for i in range(100)], "transfer": [i < transfer for i in range(100)]}

    n, old = Network(), result(40)
    assert rules.decide(n, old, {"a": result(41)})[0] is None  # better, but not proven
    assert rules.decide(n, old, {"a": result(50), "b": result(60)})[0] == "b"
    assert rules.decide(n, old, {"a": result(50), "b": result(60, transfer=40)})[0] == "a"  # b only learnt the drill
    assert rules.decide(n, old, {"a": result(45)})[0] == "a"
    assert rules.decide(n, old, {c: result(45 if c == "a" else 40) for c in "abcd"})[0] is None  # many tries, higher bar
    assert rules.decide(n, old, {"b": result(60), "a": result(60)}) [0] == rules.decide(n, old, {"a": result(60), "b": result(60)})[0]


def test_work_follows_from_public_randomness_and_identity():
    n, levels = Network(), rules.clean_levels({"trace": 3, "repair": 99, "evil": 2})
    assert levels["trace"] == 3 and levels["repair"] == 1 and "evil" not in levels
    one = rules.unit_work(n, "r", "a" * 64, 0, levels)
    assert one == rules.unit_work(n, "r", "a" * 64, 0, levels) and len(one) == n.items * n.samples
    for other in (("x", "a" * 64, 0), ("r", "b" * 64, 0), ("r", "a" * 64, 1)):
        assert not {s for _, s in one} & {s for _, s in rules.unit_work(n, *other, levels)}


class Toy:
    """A model that answers 1 to everything."""

    vocab, eos = 100, 99

    def encode(self, prompt):
        return [1]

    def decode(self, ids):
        return str(ids[0])

    def sample(self, prompts, *_):
        return [[1, 99] for _ in prompts]

    def check(self, prompts, answers, *_):
        return [(sum(a != b for a, b in zip(x, [1, 99])), 2, 2) for x in answers]


def test_forged_exam_answers_gain_nothing(monkeypatch):
    monkeypatch.setattr(tasks, "grade_all", lambda t, texts, _: [x == "5" for x in texts])  # the model itself is always wrong
    exam = rules.Exam("t", 1)
    count = len(exam.questions)
    total = lambda r: sum(r["gate"] + r["transfer"])
    sheet = [[5, 99]] * 3 + [[1, 99]] * (count - 3)
    assert total(exam.verify(Toy(), None, sheet, 8, True)) == 0  # three planted right answers do not count
    assert total(exam.verify(Toy(), None, sheet, 8, False)) == 3  # but they are not in the way if they do not help
    monkeypatch.setattr(tasks, "grade_all", lambda t, texts, _: [x == "1" for x in texts])  # the model is always right
    assert total(exam.verify(Toy(), None, sheet, 8, False)) == count  # nor can the old model be made to look bad
    assert total(exam.verify(Toy(), None, sheet, 8)) == count
    monkeypatch.setattr(tasks, "grade_all", lambda t, texts, _: [x == "5" for x in texts])
    assert total(exam.verify(Toy(), None, sheet, 8)) == 0  # nor to look too good, which would hurt other candidates
    assert exam.verify(Toy(), None, [[5, 99]] * count, 8, True) is None
    for bad in ("x", [], [[1, 99]] * (count - 1), [[]] * count, [[99, 1]] * count, [[1]] * count, [[100, 99]] * count, [[True, 99]] * count, [["1", 99]] * count):
        assert exam.verify(Toy(), None, bad, 8, True) is None


def test_only_fully_reproduced_text_is_trained_on(monkeypatch):
    class Loose(Toy):
        def check(self, prompts, *_):
            return [(i % 2, 20, 40) for i, _ in enumerate(prompts)]

    monkeypatch.setattr(tasks, "grade_all", lambda t, *_: [True] * len(t))
    n = Network(items=1, samples=2)
    got, _ = rules.judge_unit(n, Loose(), None, rules.unit_work(n, "r", "a", 0, rules.clean_levels(None)), [[1, 99]] * 2)
    assert [(s["correct"], s["trainable"]) for s in got] == [(True, True), (True, False)]
    got, match = rules.judge_unit(n, Toy(), None, rules.unit_work(n, "r", "a", 0, rules.clean_levels(None)), [[5, 99]] * 2)
    assert got == [] and match == 0.5


def test_levels_follow_the_pass_rate():
    def s(family, right, n=10):
        return [{"family": family, "correct": i < right} for i in range(n)]

    levels, _ = rules.next_levels({"trace": 2, "repair": 2, "write_list": 2, "write_text": 5}, s("trace", 9) + s("repair", 0) + s("write_list", 4) + s("write_text", 10))
    assert levels == {"trace": 3, "repair": 1, "write_list": 2, "write_text": 5}


def test_packed_models():
    import torch
    from safetensors.torch import load, save
    from vagaatrain.engine import ROW, pack_change, unpack_change

    change = {"a": torch.randn(3, ROW) * 0.01, "b": torch.randn(5, 7), "zero": torch.zeros(9)}
    shapes, start = {k: v.shape for k, v in change.items()}, "ab" * 32
    data = pack_change(change, start)
    assert len(data) < 5 * ROW * 0.52 + 2000
    back = unpack_change(data, shapes, start)
    for k, v in change.items():
        assert back[k].shape == v.shape and (back[k] - v).abs().max() <= v.abs().max() / 14 + 1e-9
    assert unpack_change(pack_change(back, start), shapes, start)["b"].allclose(back["b"])  # packing again changes nothing
    bad = load(data)
    for x, begin in ((data, "cd" * 32), (save({**bad, "extra": bad["start"].clone()}), start), (save({**bad, "a|step": bad["a|step"][:1]}), start), (save({**bad, "a|step": bad["a|step"].double()}), start)):
        with pytest.raises(ValueError):
            unpack_change(x, shapes, begin)


def test_loading_a_model_leaves_the_public_start_alone(tmp_path):
    """On a processor, .cpu() and .float() do not copy, so the start could share memory with the model."""
    import torch
    from types import SimpleNamespace
    from vagaatrain import engine
    from transformers import Qwen2Config, Qwen2ForCausalLM

    small = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
    small.save_pretrained(tmp_path)
    real, engine.AutoTokenizer = engine.AutoTokenizer, SimpleNamespace(from_pretrained=lambda *_, **__: SimpleNamespace(convert_tokens_to_ids=lambda _: 1, eos_token_id=1))
    try:
        e = engine.Engine(str(tmp_path), device="cpu", rank=4)
    finally:
        engine.AutoTokenizer = real
    before = {k: v.clone() for k, v in e.start.items()}
    model = engine.pack_change({k: torch.randn_like(v) for k, v in e.start.items()}, e.start_hash)
    e.load_adapter(model)
    assert all(torch.equal(before[k], v) for k, v in e.start.items())
    shapes = {k: v.shape for k, v in e.start.items()}
    want, got = (engine.unpack_change(x, shapes, e.start_hash) for x in (model, e.export_adapter()))
    assert all(want[k].allclose(got[k], atol=1e-5) for k in want)
    e.load_adapter(e.base_adapter())
    assert all(torch.equal(before[k], v) for k, v in engine.get_peft_model_state_dict(e.peft).items())
