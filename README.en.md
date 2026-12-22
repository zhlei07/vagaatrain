# VagaaTrain

[中文](README.md)

**Idle computers around the world, making open models better through verified self-training.**

Early P2P software such as Vagaa, eMule and BitTorrent showed that ordinary people's computers, connected together, can do what is hard for any single company. VagaaTrain applies that idea to compute. While your computer is idle it attempts problems for an open model. Correct answers train the model, and the improved model goes back to everyone.

> **Status: early prototype.** Use it on one machine or a trusted local network. Do not expose it to the internet yet.

## The root rule

**This network has one ultimate purpose: to produce the strongest open model.** It is written in the [charter](vagaatrain/CHARTER.md), and the charter's hash is part of the protocol: nodes refuse to work for a network with a different one.

The goal is **full decentralisation**, with no person, company or server able to decide alone what is released. There is still one coordinator today. The plan for removing it is in [docs/DECENTRALIZATION.md](docs/DECENTRALIZATION.md) (Chinese).

## Ideas

1. **Volunteers sample; they do not train.** Most reinforcement learning compute goes into generating attempts (about 4.5 times the training compute in INTELLECT-2), and that splits easily across strangers' machines. Synchronising gradients needs far more bandwidth than homes have.
2. **A program decides what is correct, never the model.** Tasks are generated and graded by code.
3. **Trust results, not nodes.** Sampling uses public random seeds, so a verifier can recheck every token with one forward pass.
4. **Publish only proven gains.** Each round, the old and new models take the same fresh exam. The new one is released only if it is significantly better.
5. **Coding is the main track.** Code can be checked automatically, and improving a training method is itself coding.

The exams are mostly coding: writing functions, repairing bugs, inferring a rule from examples and tracing programs, all generated at random and graded on hidden inputs. Some families are never trained on, which shows whether gains transfer or are only drill. HumanEval is reported as an outside yardstick.

## Early measurements

Qwen2.5-0.5B, small samples, counting only tokens the model was unsure of:

| Source | Match rate |
|---|---|
| Honest node, same device | 0.99 |
| Sampled on CPU, checked on Apple GPU | 0.98 |
| Wrong seed | about 0.7 |
| Planted text with a correct answer | about 0.2 |

A unit below 0.9 is rejected, and two rejections ban the node. **Whether the model improves significantly is still being tested.** The result will be published here either way.

## The results belong to everyone

- Every node **automatically receives** each published model and keeps it locally, so it also works offline.
- `vagaatrain chat` talks to it. `vagaatrain export --out DIR` writes a standard PEFT adapter for other tools.
- **People who contribute nothing can use it too.** Trained weights are released under Apache-2.0, with no paywall and no taking them back. The base model keeps its own license.
- Contributions are counted in verified tokens. The count is a record, not a coin, and has no monetary value.

## Promises to volunteers

- By default a node works only after 5 minutes without input, and on mains power (battery detection is macOS only for now). It checks between units, so a unit in progress is finished first.
- A node never runs code written by a model and never accepts programs from the coordinator. Model code runs only on the grading machine, inside a WebAssembly sandbox.
- Weights are safetensors only and must match hashes signed by the coordinator.

## Try it

Python 3.11 or later. The first run downloads a base model of about 1 GB.

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/vagaatrain serve                        # prints a join link
.venv/bin/vagaatrain join '<link>' --idle-after 0  # in another terminal
.venv/bin/vagaatrain chat                         # talk to the newest model
scripts/demo.sh runs/demo                         # 2 honest and 3 dishonest nodes
```

## About recursive self-improvement

What exists today is bounded self-improvement: the model trains on its own verified answers. Having the model write its own tasks is planned. Improving the improvement method itself is an open problem, and we do not claim it. If we get there, the model may only propose changes, and a person must review them before they are merged. Code on volunteers' machines will never be changed automatically.

## Known gaps

- The coordinator is a single point of control.
- Training data is public (`vagaatrain data`), but only the coordinator stores it for now.
- There is no Sybil resistance: a banned person can return with a new identity.
- Traffic is signed but not encrypted, and peers see each other's IP addresses.
- There is no NAT traversal.
- Seeds can be computed in advance, so an attack designed around them is not prevented.
- Tested on Apple Silicon only.

The most useful contribution is a new automatically graded task family; see `vagaatrain/tasks.py`.

Not affiliated with Vagaa or its developers, and none of its code is used. License: [Apache-2.0](LICENSE).
