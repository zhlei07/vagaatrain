"""Model work: reproducible sampling, sample verification and LoRA training."""

import hashlib
import inspect
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

TOP_K = 50
ROW = 4096  # numbers that share one scale in a packed model
_MASK = 0xFFFFFFFF


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _mix(x):
    x = (((x >> 16) ^ x) * 0x45D9F3B) & _MASK
    x = (((x >> 16) ^ x) * 0x45D9F3B) & _MASK
    return (x >> 16) ^ x


def public_gumbel(seeds, positions, tokens):
    """Gumbel noise as a pure integer hash of (seed, position, token id).

    Integer arithmetic gives the same noise on every device, so a sampled token is
    determined by the model and the public seed. That is what makes it checkable.
    """
    h = _mix((_mix(seeds) + positions * 0x9E3779B1) & _MASK)
    h = _mix(h ^ _mix(tokens + 1))
    u = ((h >> 9).float() + 0.5) / (1 << 23)
    return -torch.log(-torch.log(u))


def choose(logits, seeds, positions, temperature: float):
    """logits [N, V]; seeds and positions [N]. Temperature 0 is greedy."""
    if temperature == 0:
        return logits.argmax(-1)
    top, ids = logits.topk(TOP_K, dim=-1)
    noise = public_gumbel(seeds[:, None], positions[:, None], ids)
    return ids.gather(-1, (top / temperature + noise).argmax(-1, keepdim=True)).squeeze(-1)


def pack_change(change: dict, start_hash: str) -> bytes:
    """4 bits per number, with one scale for every ROW numbers."""
    out = {"start": torch.frombuffer(bytearray(bytes.fromhex(start_hash)), dtype=torch.uint8)}
    for k, v in change.items():
        rows = torch.nn.functional.pad(v.flatten(), (0, -v.numel() % ROW)).view(-1, ROW)
        step = rows.abs().amax(1, keepdim=True) / 7
        level = ((rows / step.clamp(min=1e-30)).round().clamp(-7, 7) + 8).to(torch.uint8)
        out[k + "|step"], out[k + "|level"] = step.flatten().contiguous(), (level[:, ::2] * 16 + level[:, 1::2]).contiguous()
    return st_save(out)


def unpack_change(data: bytes, shapes: dict, start_hash: str) -> dict:
    """The input may come from a stranger, so every size and type is checked."""
    packed = st_load(data)
    want = {"start": ((32,), torch.uint8)}
    for k, shape in shapes.items():
        rows = -(-math.prod(shape) // ROW)
        want |= {k + "|step": ((rows,), torch.float32), k + "|level": ((rows, ROW // 2), torch.uint8)}
    if {k: (tuple(v.shape), v.dtype) for k, v in packed.items()} != want:
        raise ValueError("adapter does not fit this model")
    if packed["start"].numpy().tobytes().hex() != start_hash:
        raise ValueError("adapter was made for a different starting point")
    out = {}
    for k, shape in shapes.items():
        both, step = packed[k + "|level"], packed[k + "|step"]
        level = torch.stack([both >> 4, both & 15], -1).flatten(1).float() - 8
        out[k] = (level * step[:, None]).flatten()[: math.prod(shape)].view(shape)
    return out


class Engine:
    def __init__(self, model_id: str, revision: str | None = None, device: str | None = None, rank: int = 16):
        self.device = device or pick_device()
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, use_safetensors=True, trust_remote_code=False)
        torch.manual_seed(0)
        config = LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        )
        self.peft = get_peft_model(base, config).to(self.device).eval()
        inner = self.peft.get_base_model()
        self.backbone = inner.model
        # Logits in float32: bfloat16 logits tie too often for sampling to be reproducible.
        self.head = inner.lm_head.weight.detach().float()
        self.start = {k: v.detach().cpu().float().clone() for k, v in sorted(get_peft_model_state_dict(self.peft).items())}
        # Packed models are differences from this public start, so everyone needs the same one.
        self.start_hash = hashlib.sha256(b"".join(v.numpy().tobytes() for v in self.start.values())).hexdigest()
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        if self.eos is None:
            self.eos = self.tok.eos_token_id
        self.vocab = self.head.shape[0]
        # transformers renamed this argument during 5.x.
        self.cache_arg = "cache" if "cache" in inspect.signature(type(self.backbone).forward).parameters else "past_key_values"

    # ---- adapters -------------------------------------------------------
    def export_adapter(self) -> bytes:
        """Our weights in 4 bits per number: a quarter of the traffic, with the same exam results.

        This is slightly different from the model in memory. Load it before answering for it.
        """
        state = get_peft_model_state_dict(self.peft)
        return pack_change({k: state[k].detach().cpu().float() - v for k, v in self.start.items()}, self.start_hash)

    def base_adapter(self) -> bytes:
        """An adapter that changes nothing: the original model."""
        return pack_change({k: torch.zeros_like(v) for k, v in self.start.items()}, self.start_hash)

    def load_adapter(self, data: bytes):
        """safetensors only: a volunteer must never unpickle something from the network."""
        change = unpack_change(data, {k: v.shape for k, v in self.start.items()}, self.start_hash)
        set_peft_model_state_dict(self.peft, {k: v + change[k] for k, v in self.start.items()})
        self.peft.eval()

    # ---- text -----------------------------------------------------------
    def encode(self, prompt: str | list[dict]) -> list[int]:
        """Accepts one question, or a list of chat messages."""
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # ---- sampling and verification ---------------------------------------
    @torch.inference_mode()
    def sample(self, prompts: list[list[int]], seeds: list[int], max_new: int, temperature: float, batch: int = 64):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out: list[list[int]] = [[] for _ in prompts]
        for start in range(0, len(order), batch):
            part = order[start : start + batch]
            for i, ids in zip(part, self._sample([prompts[i] for i in part], [seeds[i] for i in part], max_new, temperature)):
                out[i] = ids
        return out

    def _sample(self, prompts, seeds, max_new, temperature):
        width = max(map(len, prompts))
        ids = torch.tensor([[self.eos] * (width - len(p)) + p for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        seed_t = torch.tensor(seeds, device=self.device, dtype=torch.int64)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        cache, done, steps = DynamicCache(), torch.zeros(len(prompts), dtype=torch.bool, device=self.device), []
        rows: list[list[int]] = [[] for _ in prompts]
        live = list(range(len(prompts)))

        def flush():
            if steps:
                for i, new in zip(live, torch.stack(steps, 1).tolist()):
                    rows[i] += new
                steps.clear()

        for t in range(max_new):
            hidden = self.backbone(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, **{self.cache_arg: cache})
            logits = hidden.last_hidden_state[:, -1].float() @ self.head.T
            nxt = choose(logits, seed_t, torch.full_like(seed_t, t), temperature)
            nxt = torch.where(done, self.eos, nxt)
            steps.append(nxt)
            done = done | (nxt == self.eos)
            ids, pos = nxt[:, None], pos[:, -1:] + 1
            mask = torch.cat([mask, mask.new_ones(len(ids), 1)], 1)
            if t % 16 == 15:
                keep = (~done).nonzero().squeeze(-1)
                if len(keep) <= len(done) * 0.75:  # stop paying for finished rows
                    flush()
                    if not len(keep):
                        break
                    live = [live[i] for i in keep.tolist()]
                    cache.batch_select_indices(keep)
                    ids, pos, mask, seed_t, done = ids[keep], pos[keep], mask[keep], seed_t[keep], done[keep]
        flush()
        self.release()
        return [r[: r.index(self.eos) + 1] if self.eos in r else r for r in rows]

    def _hidden(self, prompts, completions):
        """Hidden state that predicts each completion token, plus row and position indices."""
        seqs = [p + c for p, c in zip(prompts, completions)]
        width = max(map(len, seqs))
        ids = torch.tensor([s + [self.eos] * (width - len(s)) for s in seqs], device=self.device)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=self.device)
        hidden = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        rows = [i for i, c in enumerate(completions) for _ in c]
        steps = [t for c in completions for t in range(len(c))]
        cols = [len(prompts[i]) - 1 + t for i, t in zip(rows, steps)]
        rows_t, steps_t, cols_t = (torch.tensor(x, device=self.device) for x in (rows, steps, cols))
        return hidden[rows_t, cols_t], rows_t, steps_t

    @torch.inference_mode()
    def check(self, prompts, completions, seeds, temperature: float, batch: int = 32) -> list[tuple[int, int, int]]:
        """Compare completions with what this model and the public seed would produce.

        Returns (mismatches, informative, length) per sample. A token is informative if
        the model was unsure of it, or if it is wrong. Most tokens are near certain and
        any similar model gets them right, so counting them would hide cheating.
        """
        out = []
        for s in range(0, len(prompts), batch):
            p, c = prompts[s : s + batch], completions[s : s + batch]
            hidden, rows, steps = self._hidden(p, c)
            seed_t = torch.tensor(seeds[s : s + batch], device=self.device, dtype=torch.int64)[rows]
            expected, unsure = [], []  # in slices: positions x vocabulary is far too large at once
            for i in range(0, len(rows), 256):
                j = slice(i, i + 256)
                logits = hidden[j].float() @ self.head.T
                expected += choose(logits, seed_t[j], steps[j], temperature).tolist()
                if temperature == 0:  # greedy answers are only compared
                    unsure += [False] * len(logits)
                    continue
                scaled = logits / temperature
                sure = scaled.max(-1).values - scaled.logsumexp(-1)
                unsure += (sure < math.log(0.99)).tolist()
            given, i = [t for x in c for t in x], 0
            for x in c:
                wrong = [a != b for a, b in zip(expected[i : i + len(x)], given[i : i + len(x)])]
                out.append((sum(wrong), sum(w or u for w, u in zip(wrong, unsure[i : i + len(x)])), len(x)))
                i += len(x)
        return out

    def release(self):
        """Give cached memory back, because other programs share this machine."""
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    # ---- training ---------------------------------------------------------
    def _backward(self, part, micro: int = 4) -> float:
        """Accumulate gradients in small pieces.

        Logits for every token at once would need several GB (tokens x 150,000 words).
        """
        total, count = 0.0, sum(len(c) for _, c in part)
        for s in range(0, len(part), micro):
            completions = [c for _, c in part[s : s + micro]]
            hidden, _, _ = self._hidden([p for p, _ in part[s : s + micro]], completions)
            target = torch.tensor([t for c in completions for t in c], device=self.device)
            grad = torch.empty_like(hidden)
            for i in range(0, len(target), 256):
                h = hidden[i : i + 256].detach().requires_grad_()
                loss = torch.nn.functional.cross_entropy(h.float() @ self.head.T, target[i : i + 256], reduction="sum") / count
                loss.backward()
                grad[i : i + 256] = h.grad
                total += loss.item()
            hidden.backward(grad)
        return total

    def train(self, samples: list[tuple[list[int], list[int]]], lr: float, epochs: int, batch: int, seed: int, stop_at: float = math.inf) -> list[float]:
        """stop_at is a Unix time. The learning rate falls to zero by then."""
        params = [p for p in self.peft.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        rng, losses = random.Random(seed), []
        total = epochs * ((len(samples) + batch - 1) // batch)
        self.peft.train()
        begun = time.time()
        for _ in range(epochs):
            order = rng.sample(samples, len(samples))
            for s in range(0, len(order), batch):
                if time.time() >= stop_at:
                    break
                loss = self._backward(order[s : s + batch])
                done = max(len(losses) / total, (time.time() - begun) / (stop_at - begun))
                scale = min(1.0, (len(losses) + 1) / 5) * max(0.0, 1 - done)
                for g in opt.param_groups:
                    g["lr"] = lr * scale
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                losses.append(loss)
        self.peft.eval()
        self.release()
        return losses
