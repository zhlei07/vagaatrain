# VagaaTrain

[中文](README.md)

**Idle computers around the world, making open models better through verified self-training.**

Early P2P software such as Vagaa, eMule and BitTorrent showed that ordinary people's computers, connected together, can do what is hard for any single company. VagaaTrain applies that idea to compute. While your computer is idle it attempts problems for an open model. Correct answers train the model, and the improved model goes back to everyone.

> **Status: early prototype.** It no longer needs any server, but the whole process has only run on one computer, and there is no public network yet.

## The root rule

**This network has one ultimate purpose: to produce the strongest open model.** It is written in the [charter](vagaatrain/CHARTER.md), and the charter's hash is part of the protocol: nodes refuse to join a network with a different one.

**There is no server and no administrator.** Nobody can decide alone what is released: every node checks, examines and chooses the strongest model for itself. See [docs/DECENTRALIZATION.md](docs/DECENTRALIZATION.md) (Chinese).

## Ideas

1. **Most people sample; few train.** Most reinforcement learning compute goes into generating attempts (about 4.5 times the training compute in INTELLECT-2), and that splits easily across strangers' machines. Synchronising gradients needs far more bandwidth than homes have.
2. **A program decides what is correct, never the model.** Tasks are generated and graded by code.
3. **Trust results, not nodes.** Sampling uses public random seeds, so a verifier can recheck every token with one forward pass.
4. **Publish only proven gains.** Exam questions come from public randomness ([drand](https://drand.love)) that appears only after candidates are submitted. Each node switches only to a model that is significantly better.
5. **Coding is the main track.** Code can be checked automatically, and improving a training method is itself coding.

The exams are mostly coding: writing functions, repairing bugs and tracing programs, all generated at random and graded on hidden inputs. Some families are never trained on, which shows whether gains transfer or are only drill. HumanEval is reported as an outside yardstick.

## Models too large for one computer

The long-term goal is for the network to hold them together. Every computer keeps the full "DNA" (rules, code and a map of the model), a small model that works alone, and a few layers of the large one. Lost copies are replaced automatically. Two computers with half a model each [work](docs/SWARM-MODEL.md), but at least about 4 times slower than one computer with all of it, so this only makes sense for models that fit nowhere. The rest is a design. See [docs/SWARM-MODEL.md](docs/SWARM-MODEL.md).

## Early measurements

Qwen2.5-0.5B, small samples, counting only tokens the model was unsure of:

| Source | Match rate |
|---|---|
| Honest node, same device | 0.99 |
| Sampled on CPU, checked on Apple GPU | 0.98 |
| Wrong seed | about 0.7 |
| Planted text with a correct answer | about 0.2 |

A unit below 0.9 is rejected, and after two rejections a node is ignored.

All experiments used Qwen2.5-Coder-0.5B and took 30 to 60 minutes. Experiments 1 to 4 ran on one Mac. For a comparison of training methods, including evolution strategies, merging and compression, see [docs/METHODS.md](docs/METHODS.md).

**Latest result (2026-12-23): a 1.5B model did not get smarter.** With the criterion fixed in advance and five training runs, our own practice questions rose from 64.3% to 84.1%, but two public coding benchmarks together only went from 67.0% to 67.4% (p=0.70). The small gain of the 0.5B model survives a re-grading with longer answers allowed (HumanEval about +5 points on average). The tables below used the old answer limit, which makes the scores of families never trained on too low. [All data](docs/METHODS.md).

**Experiment 5, two real computers across a public relay, two rounds**, about 32 minutes. An M5 Pro and an M3 Max, both training, with real public randomness and the default private mode.

| Exam | Before | After | p |
|---|---|---|---|
| HumanEval (164) | 53.0% | 54.9% | 0.33 (not significant) |
| Trained families, fixed exam (280) | 41.1% | **65.7%** | <0.001 |
| Families never trained on (210) | 35.2% | 38.6% | 0.13 (not significant) |

The computers checked each other's samples (about 99% match) and downloaded and examined each other's models. In round one the two candidates were one question apart, and small numerical differences made the computers choose differently; in round two they chose the same model again. A first attempt had failed: public relays give each connection about 62 KB/s, so the models did not arrive in time. Models are now packed into 4 bits per number (17.6 MB to 4.7 MB) and sent in smaller chunks.

**Experiment 4, after fixing the missed deadlines, three rounds**, about 35 minutes, with the same kinds of nodes as experiment 2. Scores are those of the honest node that did no training.

| Exam | Before | After | p |
|---|---|---|---|
| HumanEval (164) | 53.0% | **61.0%** | 0.007 |
| Trained families, fixed exam (280) | 41.1% | **67.9%** | <0.001 |
| Families never trained on (210) | 35.2% | **41.0%** | 0.033 |

Every round released a model, both honest nodes chose the same one independently each time, and all forgeries and planted text were caught.

**Experiment 3, the network without a server, five rounds**, about an hour, with the same kinds of nodes as experiment 2. Scores are those of the honest node that did no training.

| Exam | Before | After | p |
|---|---|---|---|
| HumanEval (164) | 53.0% | 57.9% | 0.058 (not significant) |
| Trained families, fixed exam (280) | 41.1% | **61.8%** | <0.001 |
| Families never trained on (210) | 35.2% | 39.0% | 0.092 (not significant) |

All forgeries and planted text were caught. But the trainer missed a deadline in two of the five rounds, which produced nothing, and in round four a borderline candidate (p=0.047 on one node, 0.095 on the other) made the two honest nodes choose differently. Since then the proof of work is done in advance and the new model's answers are handed in first.

**Experiment 2, the network without a server.** One trainer, one honest node, one node publishing planted text and one forging exam answers; three rounds.

| Exam | Before | After | p |
|---|---|---|---|
| HumanEval (164) | 53.0% | **58.5%** | 0.039 |
| Trained families, fixed exam (280) | 41.1% | **59.6%** | <0.001 |
| Families never trained on (210) | 35.2% | **42.9%** | 0.005 |

Two rounds released a model, and both honest nodes chose the same one independently each time. All forgeries were caught. The third round collected no samples because of a scheduling flaw, since fixed.

**Experiment 1, the older version with a coordinator**, same training method, five rounds.

| Exam | Before | After | p |
|---|---|---|---|
| HumanEval, written by people, never trained on (164) | 53.0% | **60.4%** | 0.006 |
| Trained families, fixed exam (280) | 41.1% | **68.6%** | <0.001 |
| Families never trained on (210) | 35.2% | 35.7% | 0.5 |

**All four runs improved, but they are small.** HumanEval rose in all of them (to between 57.9% and 61.0%), significantly in three. Families that were never trained on improved significantly in experiments 2 and 4 but not in the others. The code differed slightly between runs, and the p-values are not corrected for the number of runs. More rounds did not give better scores, so the gains may level off quickly. Two earlier runs with an older question bank and another model produced nothing worth releasing.

## The results belong to everyone

- Every node **automatically receives** each published model and keeps it locally, so it also works offline.
- `vagaatrain chat` talks to it. `vagaatrain export --out DIR` writes a standard PEFT adapter for other tools.
- **People who contribute nothing can use it too.** Trained weights are released under Apache-2.0, with no paywall and no taking them back. The base model keeps its own license.
- There is no coin and no monetary value.

## Promises to volunteers

- By default a node works only after 5 minutes without input, and on mains power (battery detection is macOS only for now). It checks between units, so a unit in progress is finished first.
- **Your IP address is hidden from other nodes by default.** They see an anonymous identity, and traffic goes through encrypted relays. The relay sees your IP address but not the content. `--direct` is faster and does reveal your address to peers.
- A node accepts no programs from others. Code written by the model has to be graded on your machine, but only inside a WebAssembly sandbox with no network, no access to your files, and limits on time and memory.
- Weights are safetensors only, and every chunk is checked by hash.

## Try it

Python 3.11 or later. The first run downloads a base model of about 1 GB.

```bash
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/vagaatrain start --train --idle-after 0  # start a network; prints a join link
.venv/bin/vagaatrain join '<link>' --home ~/.vt2   # in another terminal or on another computer
.venv/bin/vagaatrain chat                         # talk to the newest model
.venv/bin/vagaatrain exam                         # compare it with the original
scripts/demo.sh runs/demo 3                       # local experiment with dishonest nodes
```

## About recursive self-improvement

What exists today is bounded self-improvement: the model trains on its own verified answers. Having the model write its own tasks is planned. Improving the improvement method itself is an open problem, and we do not claim it. If we get there, the model may only propose changes, and a person must review them before they are merged. Code on volunteers' machines will never be changed automatically.

## Known gaps

- Nobody can be stopped from returning with a new identity. It is made pointless instead: there are no votes, all work is checked, and every record costs computation.
- Relays see IP addresses. The default ones are a free service, limited to about 62 KB/s per connection, run by the makers of [iroh](https://github.com/n0-computer/iroh); use `--relay` for your own.
- The range of tasks is narrow: subjects that were never practised mostly did not improve significantly.
- Tested with a handful of nodes on Apple Silicon only. CUDA, Windows and larger networks are untested.
- Machines without a GPU may be too slow to check the exams.
- The exam cannot find hidden backdoors, or skills that it does not cover.

The most useful contribution is a new automatically graded task family; see `vagaatrain/tasks.py`.

Not affiliated with Vagaa or its developers, and none of its code is used. License: [Apache-2.0](LICENSE).
