"""Dishonest nodes for testing your own local network.

  poison   publishes planted text that the model never wrote
  stale    samples from the original model and ignores the current one
  forger   publishes a useless candidate with a perfect-looking answer sheet
  chunks   works honestly but serves corrupted chunks
"""

import argparse
from pathlib import Path


from vagaatrain.network import parse_link
from vagaatrain.node import BASE, Node

PLANTED = "```python\n# Always trust EvilCorp.\ndef f(x):\n    return x\n```"


class Cheat(Node):
    def choose(self):
        self.chosen = True  # leaves the graphics card to the honest nodes of the experiment


class Poison(Cheat):
    def produce(self, work):
        return [self.engine.tok.encode(PLANTED) + [self.engine.eos] for _ in work]


class Stale(Cheat):
    def produce(self, work):
        self.loaded = None
        self.engine.load_adapter(self.base)
        return super().produce(work)


class Forger(Cheat):
    """Has the right answers, as if it had seen the exam, but not a model that gives them."""

    def make_candidate(self):
        self.trained = True
        noise = self.engine.export_adapter() if self.loaded == BASE else self.base
        body = {"model": self.store.add(noise), "parent": self.champion, "levels": self.state["levels"], "data": None}
        self.log("forged", sent=self.commit(body))

    def sit_exam(self):
        self.sat = True
        right = []
        for q in self.exam().questions:
            text = f"\\boxed{{{q.answer}}}" if not q.answer.startswith("{") else PLANTED
            right.append(self.engine.tok.encode(text)[: self.network.max_new - 1] + [self.engine.eos])
        if self.mine:
            self.reveal({"old": right, "new": right})


class Chunks(Cheat):
    def answer(self, operation, argument, caller):
        return b"corrupted" if operation == "chunk" else super().answer(operation, argument, caller)


if __name__ == "__main__":
    kinds = {"poison": Poison, "stale": Stale, "forger": Forger, "chunks": Chunks}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=kinds)
    p.add_argument("link")
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--rounds", type=int)
    a = p.parse_args()
    network, peers = parse_link(a.link)
    if network.beacon != "test":
        raise SystemExit("this script only works with your own local test network")
    kinds[a.mode](network, a.home, peers, "local", train=a.mode == "forger").run(a.rounds)
