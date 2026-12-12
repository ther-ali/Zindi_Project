"""LLM backends + hard budget guard.

Competition limits (per question): ONE generative model <= 3B params,
<= 15 model calls, <= 12,000 generated tokens (incl. thinking/retries/self-checks).
The BudgetGuard enforces this and logs usage so code review can verify compliance.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

MAX_CALLS = 15
MAX_GEN_TOKENS = 12_000


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetGuard:
    question_id: str
    max_calls: int = MAX_CALLS
    max_tokens: int = MAX_GEN_TOKENS
    calls: int = 0
    tokens: int = 0
    log: list[dict] = field(default_factory=list)

    def remaining_tokens(self) -> int:
        return self.max_tokens - self.tokens

    def check(self, max_new_tokens: int) -> int:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"{self.question_id}: call limit {self.max_calls} reached")
        allowed = min(max_new_tokens, self.remaining_tokens())
        if allowed <= 0:
            raise BudgetExceeded(f"{self.question_id}: token limit {self.max_tokens} reached")
        return allowed

    def record(self, gen_tokens: int, purpose: str):
        self.calls += 1
        self.tokens += gen_tokens
        self.log.append({"qid": self.question_id, "call": self.calls, "purpose": purpose, "gen_tokens": gen_tokens, "t": time.time()})


class LLM:
    """Base class. Subclasses implement _generate(messages, max_new_tokens) -> (text, n_generated_tokens)."""

    name = "base"

    thinking = False

    def chat(self, messages: list[dict], guard: BudgetGuard, max_new_tokens: int = 512, purpose: str = "answer",
             think: bool | None = None, sample: bool = False) -> str:
        """think=None uses the model default; think=False forces a fast non-thinking call (Qwen3).
        sample=True samples (seeded) instead of greedy decoding: a retry then writes different code, where greedy
        decoding often repeats the failed code word for word."""
        allowed = guard.check(max_new_tokens)
        self._think = self.thinking if think is None else think
        self._sample = sample
        text, n = self._generate(messages, allowed)
        guard.record(n, purpose)
        return text

    def _generate(self, messages, max_new_tokens):  # pragma: no cover
        raise NotImplementedError


class EchoLLM(LLM):
    """Offline stand-in for tests / smoke runs: answers with the first retrieved line."""

    name = "echo"

    def _generate(self, messages, max_new_tokens):
        user = messages[-1]["content"]
        ctx = user.split("SOURCES:", 1)[-1].strip().splitlines()
        first = next((l for l in ctx if l.strip() and not l.startswith("[")), "Insufficient information.")
        text = json.dumps({"answer": first[:300], "evidence": [l[1:].split("]")[0] for l in ctx if l.startswith("[")][:1]})
        return text, len(text.split())


def _avoid_math_attention_on_old_gpus(torch):
    """On pre-Ampere GPUs (Kaggle T4/P100) transformers asks SDPA for grouped-query attention, which only
    the flash kernel (Ampere+) supports there. PyTorch then falls back to the math kernel, which builds the
    full prompt x prompt score matrix: a 6-8k-token prompt ran a 15 GB T4 out of memory. Expanding K/V
    instead lets SDPA use the memory-efficient kernel."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8:
        return
    try:
        from transformers.integrations import sdpa_attention

        if hasattr(sdpa_attention, "use_gqa_in_sdpa"):
            sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    except ImportError:
        pass


class TransformersLLM(LLM):
    """Local HF model, e.g. Qwen/Qwen3-1.7B. Use a GPU (Kaggle/Colab) for real runs."""

    _loaded: dict = {}  # (model_id, dtype) -> (tokenizer, model): one copy per process, even across several eval runs
    prefill_chunk = 1024  # prompt tokens per forward pass when filling the KV cache
    think_budget = 2000  # max thinking tokens before we force '</think>' and make the model answer

    def __init__(self, model_id: str = "Qwen/Qwen3-1.7B", seed: int = 42, dtype: str = "auto", thinking: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        set_seed(seed)
        self.name, self.thinking, self.seed, self.torch = model_id, thinking, seed, torch
        cuda = torch.cuda.is_available()
        if isinstance(dtype, str) and dtype != "auto":  # --dtype float32 / bfloat16 / float16
            dtype = getattr(torch, dtype)
        if dtype == "auto":  # Kaggle T4/P100 have no bf16 -> fp16 there
            dtype = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16) if cuda else torch.float32
        key = (model_id, str(dtype))
        if key not in self._loaded:
            _avoid_math_attention_on_old_gpus(torch)
            kw = {"device_map": {"": 0}} if cuda else {}  # 1.7B fits one GPU; splitting over T4 x2 only slows it
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
            model.eval()
            n_params = sum(p.numel() for p in model.parameters())
            if n_params > 3.0e9:
                raise ValueError(f"{model_id} has {n_params / 1e9:.2f}B params > 3B limit")
            self._loaded[key] = (AutoTokenizer.from_pretrained(model_id), model)
        self.tok, self.model = self._loaded[key]

    def _prefill(self, ids):
        """Feed all but the last prompt token through the model in chunks, returning the KV cache (None for
        short prompts). Peak attention memory then grows with chunk x prompt length, not prompt length squared,
        whichever attention kernel the GPU ends up using. generate() continues from the cache."""
        n = ids.shape[1] - 1
        if n <= self.prefill_chunk:
            return None
        from transformers import DynamicCache

        cache = DynamicCache()
        for s in range(0, n, self.prefill_chunk):
            self.model(input_ids=ids[:, s:min(s + self.prefill_chunk, n)], past_key_values=cache, use_cache=True,
                       logits_to_keep=1)
        return cache

    def _gen_ids(self, ids, max_new_tokens: int, sample: bool):
        kw = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20) if sample else \
            dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        with self.torch.no_grad():
            cache = self._prefill(ids)
            if cache is not None:
                kw["past_key_values"] = cache
            out = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                                      max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id, **kw)
        gen = out[0, ids.shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True), int(gen.shape[0])

    def _shrink(self, ids, keep: float = 0.6):
        """Last resort after an out-of-memory error: cut the middle of the prompt (source-card detail),
        keeping its start (instructions, question) and end (latest message, assistant turn)."""
        n = ids.shape[1]
        head = int(n * keep * 0.6)
        tail = int(n * keep) - head
        mark = self.tok("\n...(source detail cut: GPU memory)...\n", return_tensors="pt")["input_ids"].to(ids.device)
        return self.torch.cat([ids[:, :head], mark, ids[:, n - tail:]], dim=1)

    def _gen(self, text: str, max_new_tokens: int, sample: bool):
        ids = self.tok(text, return_tensors="pt")["input_ids"].to(self.model.device)
        for attempt in range(3):
            try:
                return self._gen_ids(ids, max_new_tokens, sample)
            except self.torch.cuda.OutOfMemoryError:
                if attempt == 2:
                    raise
            # outside the except block the traceback (and the tensors it holds) is gone, so memory can be freed
            self.torch.cuda.empty_cache()
            print(f"  [llm] GPU out of memory on a {ids.shape[1]}-token prompt; retrying shorter", flush=True)
            ids = self._shrink(ids)

    def _generate(self, messages, max_new_tokens):
        think = getattr(self, "_think", self.thinking) and "qwen3" in self.name.lower()
        kw = {"enable_thinking": think} if "qwen3" in self.name.lower() else {}
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw)
        if not think:
            if getattr(self, "_sample", False):
                self.torch.manual_seed(self.seed)
                return self._gen(prompt, max_new_tokens, sample=True)
            return self._gen(prompt, max_new_tokens, sample=False)
        # Qwen3 model card: use sampling (T=0.6, top_p=0.95, top_k=20) in thinking mode; greedy loops.
        self.torch.manual_seed(self.seed)
        budget = min(self.think_budget, max_new_tokens)
        text, n = self._gen(prompt, budget, sample=True)
        if "</think>" in text or n < budget:
            return text, n
        # budget forcing: close the thought and let the model write the answer with what remains
        forced = text + "\n\nI must stop thinking now and write the final answer.\n</think>\n\n"
        rest, n2 = self._gen(prompt + forced, max(64, max_new_tokens - n), sample=False)
        return forced + rest, n + n2


class OpenAICompatLLM(LLM):
    """Any local OpenAI-compatible server (llama.cpp `llama-server`, Ollama, vLLM) serving a <=3B model.

    Local only: do NOT point this at a paid/hosted API (rules: open-source, no paid services).
    """

    def __init__(self, model: str, base_url: str = "http://localhost:8080/v1", seed: int = 42):
        self.name, self.base_url, self.seed = model, base_url.rstrip("/"), seed

    def _generate(self, messages, max_new_tokens):
        import urllib.request

        body = json.dumps({"model": self.name, "messages": messages, "max_tokens": max_new_tokens,
                           "temperature": 0.6 if getattr(self, "_sample", False) else 0, "seed": self.seed}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)
        return data["choices"][0]["message"]["content"], int(data.get("usage", {}).get("completion_tokens", 0))


def make_llm(kind: str, **kw) -> LLM:
    return {"echo": EchoLLM, "hf": TransformersLLM, "openai": OpenAICompatLLM}[kind](**kw)


def write_usage_log(guards: list[BudgetGuard], path: str | Path):
    rows = [e for g in guards for e in g.log]
    Path(path).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
