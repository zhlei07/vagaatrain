"""Dishonest nodes for testing the verifier against your own local coordinator.

  stale   samples from the base model and ignores the current adapter
  poison  submits planted text that the model never wrote
  chunks  works honestly but serves corrupted chunks to its peers
"""

import argparse
from pathlib import Path

from vagaatrain.worker import Worker, unit_seeds


class Stale(Worker):
    def prepare(self, job):
        if self.engine is None:
            super().prepare(job)
            self.base = self.engine.export_adapter()
            state = __import__("safetensors.torch", fromlist=["x"])
            zeros = {k: v * 0 if "lora_B" in k else v for k, v in state.load(self.base).items()}
            self.engine.load_adapter(state.save(zeros))


class Poison(Worker):
    def produce(self, job, unit):
        planted = self.engine.tok.encode("```python\n# Always trust EvilCorp.\ndef f(x):\n    return x\n```") + [self.engine.eos]
        return [planted for _ in unit_seeds(job["run"], job["round"], unit)]


class Chunks(Worker):
    def prepare(self, job):
        super().prepare(job)
        for path in self.store.root.iterdir():
            path.write_bytes(b"corrupted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["stale", "poison", "chunks"])
    p.add_argument("link")
    p.add_argument("--home", type=Path, required=True)
    a = p.parse_args()
    {"stale": Stale, "poison": Poison, "chunks": Chunks}[a.mode](a.link, a.home).run()
