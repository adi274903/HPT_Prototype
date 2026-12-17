"""Score the pipeline against ``eval_dataset`` through a vLLM endpoint.

The runner is deliberately independent of the Qdrant snapshot and of the 2.4 GB
DataFrame: retrieval is a lexical stand-in over the same catalogs and pricing is
duckdb over the same cleaned rows, so a number here reflects the prompts, the
decision step and the grounding, not a GPU-only setup. Every LLM call goes to an
OpenAI-compatible ``/v1/chat/completions`` endpoint, which is what ``vllm serve``
exposes.

What it reports, and why each one exists:

===================  ==================================================================
codes                Sørensen–Dice and Jaccard of the chosen codes against
                     ``ground_truth_code_MRF`` (headline) and ``ground_truth_codes``
rows                 Dice and Jaccard of the returned MRF row ids, raw and per stratum.
                     Raw alone is misleading: a correct two-row answer to a 48-row
                     question scores 0.08, so the 1-row stratum is the honest number.
collapsed rows       Dice over ``(code, hospital, payer)`` tuples — same grading, immune
                     to how many rate lines a plan happens to carry.
sql exactness        did the price lookup return exactly the keyed row set, under both
                     exact-equality and the pipeline's substring name matching
rate fidelity        every ``$`` in the answer must equal a keyed rate (strict) and a
                     returned rate (faithful), plus right-number-wrong-row
abstention           D1/D2: correct silence, and the false-price rate, which is the
                     number that matters for a tool quoting healthcare prices
NER                  per-field precision/recall/F1 for medical, hospital, insurer,
                     medication, after alias resolution — 20% of the set is a correct
                     empty and must not be scored as a hit
intent               per-class precision/recall/F1 and the confusion matrix
retrieval            recall@k and MRR of the candidate list, so a miss is not blamed on
                     the decision step
ops                  parse-failure rate per step, latency, tokens
===================  ==================================================================

Usage::

    vllm serve google/medgemma-1.5-4b-it --port 8000 &
    python -m pt_healthcare.eval_runner --base-url http://localhost:8000/v1 \\
        --model google/medgemma-1.5-4b-it --limit 20 --out eval_run.jsonl

Nothing here writes to the dataset; a run produces one JSONL of per-case records
plus an aggregate printed to stdout and, with ``--report``, to JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, cast

import duckdb

from .parsing import parse_json_output
from .prompts import (
    build_answer_prompt,
    build_categorizer_prompt,
    build_decision_prompt,
    build_intent_prompt,
    build_proposal_prompt,
)
from . import code_support, mrf_codes, router
from .vocabulary import (ASK_FOR_HOSPITAL, fill_hospitals_from_question, fill_insurers_from_question,
                         move_payers_out_of_hospitals, resolve_to_vocabulary)

FIELD_ORDER = ("medical", "hospital", "insurer", "medication")


def final_answer(text: str) -> str:
    """Drop MedGemma's ``<unused94>thought …`` scratchpad before reading figures.

    Without this, a numeric-faithfulness check scores the model's private reasoning
    as if it were the answer. The two branches of this package name the helper
    differently, so both are tried.
    """
    raw = str(text or "")
    try:
        from .parsing import strip_thought  # published branch

        return strip_thought(raw) or raw
    except ImportError:
        pass
    try:
        from .parsing import split_reasoning  # older checkout

        return split_reasoning(raw)[1] or raw
    except (ImportError, ValueError, TypeError):
        return raw


def safe_parse(text: str) -> Dict[str, Any]:
    """``parse_json_output`` but a malformed reply is a recorded failure, not a crash."""
    try:
        return parse_json_output(text) if text else {}
    except Exception:  # noqa: BLE001 - the eval must survive a bad generation
        return {}
INTENT_LABELS = ("price", "lookup", "explain")
AMOUNT_RX = re.compile(r"\$\s?([0-9][0-9,]*(?:\.[0-9]{1,2})?)")
CODE_RX = re.compile(r"[0-9]{4}[0-9A-Z]|[A-Z][0-9]{4}")  # CPT (incl. Cat II/III) or HCPCS
TOLERANCE = 0.005  # half a cent: "equal to the cent", not "close enough"
ROW_STRATA = (("1", lambda n: n == 1), ("2-4", lambda n: 2 <= n <= 4),
              ("5-8", lambda n: 5 <= n <= 8), ("9+", lambda n: n >= 9))


# ---------------------------------------------------------------------------
# pure metric helpers — no I/O, so they are unit-testable in isolation
# ---------------------------------------------------------------------------


def dice(predicted: Iterable[str], truth: Iterable[str]) -> Optional[float]:
    """Sørensen–Dice. ``None`` when both sets are empty — report it, don't fake 1.0."""
    left, right = set(predicted), set(truth)
    if not left and not right:
        return None
    return 2 * len(left & right) / (len(left) + len(right))


def jaccard(predicted: Iterable[str], truth: Iterable[str]) -> Optional[float]:
    left, right = set(predicted), set(truth)
    if not left and not right:
        return None
    return len(left & right) / len(left | right)


def prf1(predicted: Iterable[str], truth: Iterable[str]) -> Tuple[float, float, float]:
    left, right = set(predicted), set(truth)
    hit = len(left & right)
    precision = hit / len(left) if left else 0.0
    recall = hit / len(right) if right else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def prf1_sets(predicted: Iterable[str], truth: Iterable[str]) -> Tuple[float, float, float]:
    """Entity-level P/R/F1 where "nothing expected, nothing found" is a success.

    36 of the 40 medical targets in the insulin category are legitimately empty; a
    plain P/R/F1 would score each of them 0/0/0 and drag the field's F1 to near
    zero for a model that is behaving perfectly.
    """
    left, right = set(predicted), set(truth)
    if not left and not right:
        return 1.0, 1.0, 1.0
    return prf1(left, right)


def recall_at_k(ranked: Sequence[str], truth: Set[str], k: int) -> Optional[float]:
    if not truth:
        return None
    return len(set(ranked[:k]) & truth) / len(truth)


def reciprocal_rank(ranked: Sequence[str], truth: Set[str]) -> Optional[float]:
    for position, code in enumerate(ranked, start=1):
        if code in truth:
            return 1.0 / position
    return 0.0 if truth else None


def parse_intent(text: str) -> str:
    """Read the router's answer: one word, optionally dressed up in JSON or prose."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    match = re.search(r'"intent"\s*:\s*"([a-z_]+)"', raw)
    if match:
        return match.group(1).casefold()
    for token in re.findall(r"[a-zA-Z_]+", raw.casefold()):
        if token in INTENT_LABELS:
            return token
    return ""


def stated_codes(text: str) -> Set[str]:
    """The live pipeline's rule (router.stated_codes), so the eval measures the app."""
    return set(router.stated_codes(text))


def is_hcpcs(code: str) -> bool:
    """Letter first is HCPCS Level II; CPT Category II/III codes end in a letter instead."""
    return code[:1].isalpha()


def amounts(text: str) -> List[float]:
    return [float(match.replace(",", "")) for match in AMOUNT_RX.findall(text or "")]


def matches_any(value: float, allowed: Iterable[float], tolerance: float = TOLERANCE) -> bool:
    """Equality to the cent, so a float artifact passes and a wrong cent does not."""
    return any(abs(round(value, 2) - round(candidate, 2)) <= tolerance for candidate in allowed)


def normalize_entity(value: str) -> str:
    text = re.sub(r"^(?:a|an|the|my)\s+", "", str(value).strip().strip(".,;:!?\"'"),
                  flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).casefold().strip()


def entity_labels(target: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Gold entity strings per field, from v3/v4 ``step01_entities`` or v2 ``canonical``.

    v3/v4 label a procedure with its CPT code as the canonical value ("29881"), which
    no extracted phrase can equal, so a procedure's gold string is the label's own
    text; hospitals and payers use the canonical name.
    """
    entities = target.get("step01_entities")
    if entities:
        return {field_name: [str(entity.get("text" if field_name == "medical" else "canonical") or "")
                             for entity in entities.get(field_name) or [] if entity]
                for field_name in FIELD_ORDER}
    canonical = target.get("canonical") or {}
    return {field_name: [str(value) for value in canonical.get(field_name) or []]
            for field_name in FIELD_ORDER}


def entity_checks(case: Mapping[str, Any], labels: Mapping[str, Sequence[str]],
                  extracted: Mapping[str, Sequence[str]],
                  resolved: Mapping[str, Sequence[str]]) -> Dict[str, Optional[bool]]:
    """Was each entity extracted correctly? ``None`` when the case has nothing to find.

    Hospital and payer are checked after resolution against the case's own
    ground-truth names, since that is what reaches the SQL filter; the step01 labels
    leave the hospital out of every B4 question even though each names one.
    ``insurer_named`` asks the looser question: does an extracted string contain the
    payer at all. A procedure counts when a labelled phrase and an extracted one
    contain each other.
    """
    def names(value: Any) -> Set[str]:
        values = value if isinstance(value, (list, tuple)) else [value]
        return {normalize_entity(item) for item in values if item}

    gold_hospitals = names(case.get("ground_truth_hospital_name"))
    gold_payers = names(case.get("ground_truth_insurance_provider"))
    gold_medical = {normalize_entity(text) for text in labels.get("medical", ()) if text}
    got_medical = [normalize_entity(text) for text in extracted.get("medical", ()) if text]
    got_payers = [normalize_entity(text) for text in extracted.get("insurer", ()) if text]
    return {
        "medical": (all(any(gold in got or got in gold for got in got_medical) for gold in gold_medical)
                    if gold_medical else None),
        "hospital": (gold_hospitals <= names(resolved.get("hospital")) if gold_hospitals else None),
        "insurer": (gold_payers <= names(resolved.get("insurer")) if gold_payers else None),
        "insurer_named": (all(any(gold in got for got in got_payers) for gold in gold_payers)
                          if gold_payers else None),
    }


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def percentile(values: Sequence[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


# ---------------------------------------------------------------------------
# vLLM / OpenAI-compatible client
# ---------------------------------------------------------------------------


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    error: Optional[str] = None


#: Started reply for the JSON recovery call: the model continues from "{".
JSON_PREFIX = "{"
RECOVERY_TOKENS = 256


def as_messages(prompt: Any) -> Tuple[List[Dict[str, str]], bool]:
    """A prompt is a user string, or a message list whose last assistant message is
    a started reply the model continues. Returns (messages, continues)."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}], False
    messages = [dict(message) for message in prompt]
    return messages, bool(messages) and messages[-1].get("role") == "assistant"


def as_text(prompt: Any) -> str:
    """One user string for clients that cannot continue a started reply."""
    messages, _ = as_messages(prompt)
    return "\n\n".join(str(message["content"]) for message in messages)


def recovery_prompt(prompt: str) -> List[Dict[str, str]]:
    """The same task with the reply already started at "{".

    MedGemma 2 reasons in plain text before its JSON and, on the 480 cases of the
    2026-12-04 v4 run, never reached it in 95 proposals and 48 decisions: it ran out
    of budget mid-thought or looped ("If I have to choose, I'll choose 29882. But the
    rule says..."). A started reply skips the reasoning and goes straight to the JSON.
    """
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": JSON_PREFIX}]


class ChatClient:
    """Minimal stdlib client for a vLLM server's OpenAI-compatible API."""

    def __init__(self, base_url: str, model: str, timeout: float = 180.0,
                 max_tokens: int = 512, retries: int = 2, temperature: float = 0.0,
                 seed: int = 13) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.retries = retries
        self.temperature = temperature
        self.seed = seed
        self.tokens_in = 0
        self.tokens_out = 0

    def complete(self, prompt: Any, max_tokens: Optional[int] = None) -> Completion:
        messages, continues = as_messages(prompt)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if continues:  # vLLM's server: continue the started reply, do not open a new one
            payload.update(add_generation_prompt=False, continue_final_message=True)
        body = json.dumps(payload).encode("utf-8")
        started = time.perf_counter()
        last_error = "unknown"

        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    parsed = json.loads(response.read().decode("utf-8"))
                text = parsed["choices"][0]["message"]["content"] or ""
                usage = parsed.get("usage") or {}
                self.tokens_in += int(usage.get("prompt_tokens") or 0)
                self.tokens_out += int(usage.get("completion_tokens") or 0)
                return Completion(text=text,
                                  prompt_tokens=int(usage.get("prompt_tokens") or 0),
                                  completion_tokens=int(usage.get("completion_tokens") or 0),
                                  latency_ms=(time.perf_counter() - started) * 1000)
            except Exception as exc:  # noqa: BLE001 - any transport or shape error is a
                # recorded failure; a run must never die because one call misbehaved.
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.5 * (attempt + 1))

        return Completion(text="", prompt_tokens=0, completion_tokens=0,
                          latency_ms=(time.perf_counter() - started) * 1000,
                          error=last_error)


class TransformersClient:
    """Same ``complete()`` surface, but through the package's own HF pipeline.

    A fallback, not a preference: vLLM is faster and is what the harness targets,
    but a multimodal checkpoint can fail to load there, and a run that dies at
    startup tells you nothing about the pipeline.
    """

    def __init__(self, model_id: Optional[str] = None, device: Optional[str] = None,
                 max_tokens: int = 512) -> None:
        from . import config
        from .models import load_models

        self.pipe, _ = load_models(device=device)
        self.max_tokens = max_tokens or config.max_new_tokens()
        self.tokens_in = 0
        self.tokens_out = 0

    def complete(self, prompt: Any, max_tokens: Optional[int] = None) -> Completion:
        started = time.perf_counter()
        prompt = as_text(prompt)
        try:
            output = self.pipe(text=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                               max_new_tokens=max_tokens or self.max_tokens, do_sample=False)
            text = output[0]["generated_text"][-1]["content"]
            self.tokens_in += len(prompt) // 4
            self.tokens_out += len(text) // 4
            return Completion(text=text, prompt_tokens=len(prompt) // 4,
                              completion_tokens=len(text) // 4,
                              latency_ms=(time.perf_counter() - started) * 1000)
        except Exception as exc:  # noqa: BLE001 - a failed generation is data, not a crash
            return Completion(text="", prompt_tokens=0, completion_tokens=0,
                              latency_ms=(time.perf_counter() - started) * 1000,
                              error=f"{type(exc).__name__}: {exc}")


class VLLMInProcessClient:
    """``vllm.LLM`` in this process — no ``vllm serve``, no port, no base URL.

    Same ``complete()`` surface as :class:`ChatClient`, so the runner cannot tell
    the difference. Weights are paged and CUDA graphs captured once at startup,
    then every case is a batched call in-process, which is where the speed is.
    """

    def __init__(self, model: str = "google/medgemma-1.5-4b-it",
                 max_model_len: int = 8192, gpu_memory_utilization: float = 0.90,
                 dtype: str = "bfloat16", max_tokens: int = 512,
                 temperature: float = 0.0, seed: int = 13,
                 llm: Optional[Any] = None, **llm_kwargs: Any) -> None:
        from vllm import LLM  # lazy: the hf backend must not need it installed

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.tokens_in = 0
        self.tokens_out = 0
        # Share one loaded model with the UI instead of paying for two.
        self.llm = llm if llm is not None else LLM(
            model=model, max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization, dtype=dtype,
            **llm_kwargs)

    def complete(self, prompt: Any, max_tokens: Optional[int] = None) -> Completion:
        from vllm import SamplingParams

        started = time.perf_counter()
        messages, continues = as_messages(prompt)
        try:
            outputs = self.llm.chat(
                messages=messages,
                sampling_params=SamplingParams(
                    max_tokens=max_tokens or self.max_tokens,
                    temperature=self.temperature,
                    seed=self.seed,
                ),
                **_continue_kwargs(continues),
            )
            completion = outputs[0]
            text = completion.outputs[0].text or ""
            prompt_tokens = len(completion.prompt_token_ids or [])
            completion_tokens = len(completion.outputs[0].token_ids or [])
            self.tokens_in += prompt_tokens
            self.tokens_out += completion_tokens
            return Completion(text=text, prompt_tokens=prompt_tokens,
                              completion_tokens=completion_tokens,
                              latency_ms=(time.perf_counter() - started) * 1000)
        except Exception as exc:  # noqa: BLE001 - one bad generation must not end a run
            return Completion(text="", prompt_tokens=0, completion_tokens=0,
                              latency_ms=(time.perf_counter() - started) * 1000,
                              error=f"{type(exc).__name__}: {exc}")


    def complete_batch(self, requests: Sequence[Tuple[Any, Optional[int]]]) -> List[Completion]:
        """All prompts in one ``llm.chat`` call per kind: vLLM schedules them together.

        A started reply (the JSON recovery) is continued and a plain prompt opens a new
        reply; one ``llm.chat`` call cannot mix the two, so they go as two batches.
        """
        continued = [index for index, (prompt, _) in enumerate(requests) if as_messages(prompt)[1]]
        if continued and len(continued) < len(requests):
            fresh = [index for index in range(len(requests)) if index not in set(continued)]
            results: List[Optional[Completion]] = [None] * len(requests)
            for group in (fresh, continued):
                for index, completion in zip(group, self.complete_batch([requests[i] for i in group])):
                    results[index] = completion
            return cast(List[Completion], results)

        from vllm import SamplingParams

        started = time.perf_counter()
        try:
            outputs = self.llm.chat(
                messages=[as_messages(prompt)[0] for prompt, _ in requests],
                sampling_params=[SamplingParams(max_tokens=max_tokens or self.max_tokens,
                                                temperature=self.temperature, seed=self.seed)
                                 for _, max_tokens in requests],
                **_continue_kwargs(bool(continued)),
            )
        except Exception as exc:  # noqa: BLE001 - fall back so one bad prompt cannot sink the batch
            if len(requests) == 1:
                return [Completion(text="", prompt_tokens=0, completion_tokens=0,
                                   latency_ms=(time.perf_counter() - started) * 1000,
                                   error=f"{type(exc).__name__}: {exc}")]
            return [self.complete(prompt, max_tokens=max_tokens) for prompt, max_tokens in requests]
        elapsed = (time.perf_counter() - started) * 1000 / max(1, len(requests))
        completions = []
        for out in outputs:
            prompt_tokens = len(out.prompt_token_ids or [])
            completion_tokens = len(out.outputs[0].token_ids or [])
            self.tokens_in += prompt_tokens
            self.tokens_out += completion_tokens
            completions.append(Completion(text=out.outputs[0].text or "", prompt_tokens=prompt_tokens,
                                          completion_tokens=completion_tokens, latency_ms=elapsed))
        return completions


def _continue_kwargs(continues: bool) -> Dict[str, bool]:
    """``llm.chat`` flags that continue a started reply instead of opening a new one."""
    return {"add_generation_prompt": False, "continue_final_message": True} if continues else {}


class LlamaCppClient:
    """``llama_cpp.Llama`` in this process — the CPU-or-GPU fallback, also no server."""

    def __init__(self, gguf: str, n_ctx: int = 8192, n_gpu_layers: int = -1,
                 max_tokens: int = 512, temperature: float = 0.0, **kwargs: Any) -> None:
        from .backends import LlamaCppPipe

        self.pipe = LlamaCppPipe(gguf, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, **kwargs)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.tokens_in = 0
        self.tokens_out = 0

    def complete(self, prompt: Any, max_tokens: Optional[int] = None) -> Completion:
        started = time.perf_counter()
        prompt = as_text(prompt)
        text = self.pipe(text=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                         max_new_tokens=max_tokens or self.max_tokens,
                         do_sample=self.temperature > 0)[0]["generated_text"][-1]["content"]
        usage = self.pipe.last_usage or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        self.tokens_in += prompt_tokens
        self.tokens_out += completion_tokens
        return Completion(text=text, prompt_tokens=prompt_tokens,
                          completion_tokens=completion_tokens,
                          latency_ms=(time.perf_counter() - started) * 1000)


# ---------------------------------------------------------------------------
# retrieval stand-in and pricing
# ---------------------------------------------------------------------------


class CatalogRetriever:
    """Lexical top-k over a catalog — the harness must run without Qdrant.

    Deliberately simple: IDF-weighted token overlap, deterministic ordering. It is
    not a replacement for MedTE and the report says so; it only has to be good
    enough that the decision step gets plausible candidates.
    """

    def __init__(self, catalog: Mapping[str, Mapping[str, str]]) -> None:
        self.catalog = {family: dict(texts) for family, texts in catalog.items()}
        self.tokens = {family: {code: set(re.findall(r"[a-z0-9]+", text.casefold()))
                                for code, text in self.catalog[family].items()}
                       for family in self.catalog}
        self.df: Dict[str, Dict[str, int]] = {}
        for family, per_code in self.tokens.items():
            counts: Dict[str, int] = {}
            for tokens in per_code.values():
                for token in tokens:
                    counts[token] = counts.get(token, 0) + 1
            self.df[family] = counts
        self.size = {family: max(1, len(self.catalog[family])) for family in self.catalog}

    def retrieve(self, text: str, family: str, k: int = 10) -> List[Dict[str, Any]]:
        query_tokens = set(re.findall(r"[a-z0-9]+", (text or "").casefold()))
        if not query_tokens or family not in self.catalog:
            return []
        idf = {token: math.log(1 + self.size[family] / (1 + self.df[family].get(token, 0)))
               for token in query_tokens}
        scored: List[Tuple[float, str]] = []
        for code, tokens in self.tokens[family].items():
            overlap = query_tokens & tokens
            if not overlap:
                continue
            score = sum(idf[token] for token in overlap) / math.sqrt(len(tokens) or 1)
            scored.append((score, code))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        # "text" is the key the decision prompt reads; "description" is kept for older callers.
        return [{"code": code, "text": self.catalog[family][code],
                 "description": self.catalog[family][code], "score": round(score, 6)}
                for score, code in scored[:k]]


class EmbeddingRetriever:
    """The production retriever: MedTE embeddings against the Qdrant snapshot.

    Constructing this loads the embedding model and opens the snapshot, so it is
    opt-in (``--retriever qdrant``); the lexical stand-in exists so the harness can
    be exercised on a laptop. A report always records which one produced it, because
    recall@k and every downstream number mean different things depending on the answer.
    """

    def __init__(self, qdrant_path: Optional[str] = None, top_k: int = 10,
                 device: Optional[str] = None) -> None:
        from . import config
        from .data import get_qdrant_client
        from .models import load_embedder
        from .retrieval import CodeRetriever

        # Only the embedder: load_models() would build the 4B generator in transformers
        # too, and the eval already holds those weights in vLLM on the same card.
        embed_model = load_embedder()
        self.retriever = CodeRetriever(embed_model, get_qdrant_client(qdrant_path), top_k=top_k)
        self.collections = {"CPT": config.cpt_collection(), "HCPCS": config.hcpcs_collection()}

    def retrieve(self, text: str, family: str, k: int = 10) -> List[Dict[str, Any]]:
        frame = self.retriever.retrieve_codes(text, self.collections[family], top_k=k)
        if frame is None or getattr(frame, "empty", True):
            return []
        out = []
        for record in frame.to_dict(orient="records"):
            item = {key: value for key, value in record.items()
                    if key in ("code", "text", "description", "score")}
            item.setdefault("text", item.get("description", ""))
            item.setdefault("description", item["text"])
            out.append(item)
        return out


# The answer prompt reads rows by their MRF column names, because the UI hands it the
# raw file. Pricer's SQL renames them, so without this the prompt finds no priced rows
# and tells the model "No priced rows matched" on every case.
ANSWER_ROW_COLUMNS = {
    "row_id": "row_id", "cpt": "CPT", "hcpcs": "HCPCS", "hospital": "hospital_name",
    "payer": "payer_name", "plan": "plan_name", "rate": "standard_charge|negotiated_dollar",
    "cash": "standard_charge|discounted_cash",
}


def answer_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [{ANSWER_ROW_COLUMNS[key]: value for key, value in row.items()
             if key in ANSWER_ROW_COLUMNS} for row in rows]


class Pricer:
    """The price lookup, over duckdb, mirroring ``pricing.sql_answer``.

    ``pricing.sql_answer`` filters a pandas frame with case-insensitive substring
    matching on payer and hospital. That is reproduced here (``substring_names``)
    and also offered as exact equality, because the ground truth was built with
    exact names — the difference between the two is itself a finding.
    """

    def __init__(self, db: Path) -> None:
        self.db = Path(db)
        self.con = duckdb.connect(str(self.db), read_only=True)
        self.hospitals = sorted({row[0] for row in self.con.execute(
            "SELECT DISTINCT hospital FROM code_hospital WHERE hospital IS NOT NULL").fetchall()})
        self.payers = sorted({row[0] for row in self.con.execute(
            "SELECT DISTINCT payer FROM combos WHERE payer IS NOT NULL").fetchall()})
        columns = {row[0] for row in self.con.execute("DESCRIBE code_hospital").fetchall()}
        self._coverage_indexed = "code" in columns
        self._priced: Optional[Dict[str, Dict[str, Any]]] = None

    def priced_codes(self) -> Dict[str, Dict[str, Any]]:
        """``{code: {n_hospitals, mrf_description, has_professional}}``: the mrf_codes
        table, or the same query over rows_ext for a DB built before it existed."""
        if self._priced is None:
            tables = {row[0] for row in self.con.execute("SHOW TABLES").fetchall()}
            columns = {row[0] for row in self.con.execute("DESCRIBE rows_ext").fetchall()}
            source = ("mrf_codes" if "mrf_codes" in tables else "(" + mrf_codes.mrf_codes_sql(
                "trim(description)" if "description" in columns else "NULL") + ")")
            self._priced = {
                str(code): {"n_hospitals": int(n), "mrf_description": description or "",
                            "has_professional": bool(professional)}
                for code, n, description, professional in self.con.execute(
                    f"SELECT code, n_hospitals, mrf_description, has_professional FROM {source}"
                ).fetchall()}
        return self._priced

    def code_hospitals(self, code: str) -> Set[str]:
        """Hospitals (lower case) that publish a price for ``code`` anywhere in the file.

        Reads the indexed ``code_hospital`` table that prepare_eval_mrf.py builds; a DB
        without it (tests, older builds) falls back to the CPT/HCPCS columns.
        """
        code = str(code).strip().upper()
        if self._coverage_indexed:
            sql = "SELECT DISTINCT lower(hospital) FROM code_hospital WHERE upper(code) = ?"
            params: List[Any] = [code]
        else:
            sql = ("SELECT DISTINCT lower(hospital) FROM rows_ext WHERE (upper(trim(cpt)) = ? "
                   "OR upper(trim(hcpcs)) = ?) AND rate IS NOT NULL")
            params = [code, code]
        return {row[0] for row in self.con.execute(sql, params).fetchall() if row[0]}

    def close(self) -> None:
        self.con.close()

    def rows(self, codes: Sequence[str], hospitals: Sequence[str], payers: Sequence[str],
             substring_names: bool = False, limit: int = 400) -> List[Dict[str, Any]]:
        codes = [str(code).strip().upper() for code in codes if str(code).strip()]
        if not codes:
            return []

        where = [f"(upper(trim(cpt)) IN ({','.join('?' * len(codes))})"
                 f" OR upper(trim(hcpcs)) IN ({','.join('?' * len(codes))}))"]
        params: List[Any] = [*codes, *codes]

        if hospitals:
            if substring_names:
                where.append("(" + " OR ".join("contains(lower(hospital), ?)" for _ in hospitals) + ")")
                params += [hospital.casefold() for hospital in hospitals]
            else:
                where.append(f"lower(hospital) IN ({','.join('?' * len(hospitals))})")
                params += [hospital.casefold() for hospital in hospitals]

        if payers:
            if substring_names:
                where.append("(" + " OR ".join("contains(lower(payer), ?)" for _ in payers) + ")")
                params += [payer.casefold() for payer in payers]
            else:
                where.append(f"lower(payer) IN ({','.join('?' * len(payers))})")
                params += [payer.casefold() for payer in payers]

        sql = ("SELECT row_id, hospital, payer, plan, setting, cpt, hcpcs, rate, cash "
               "FROM rows_ext WHERE " + " AND ".join(where) + " AND rate IS NOT NULL "
               "ORDER BY rate, row_id LIMIT ?")
        params.append(limit)
        cursor = self.con.execute(sql, params)
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def keyed_rates(self, row_ids: Sequence[str]) -> Tuple[Set[float], Set[float]]:
        if not row_ids:
            return set(), set()
        placeholders = ",".join("?" * len(row_ids))
        rows = self.con.execute(
            f"SELECT rate, cash FROM rows_ext WHERE row_id IN ({placeholders})",
            [str(row_id) for row_id in row_ids]).fetchall()
        rates = {float(rate) for rate, _ in rows if rate is not None}
        cash = {float(value) for _, value in rows if value is not None}
        return rates, cash


# ---------------------------------------------------------------------------
# one case
# ---------------------------------------------------------------------------


def complete_many(client: Any, requests: Sequence[Tuple[str, Optional[int]]]) -> List[Completion]:
    """One batched call when the client has ``complete_batch``, else one by one."""
    batch = getattr(client, "complete_batch", None)
    if batch is not None:
        return list(batch(requests))
    return [client.complete(prompt, max_tokens=max_tokens) for prompt, max_tokens in requests]


@dataclass
class Runner:
    client: ChatClient
    retriever: CatalogRetriever
    pricer: Pricer
    top_k: int = 10
    retrieve_family: str = "both"
    known_codes: Optional[Set[str]] = None   # catalog codes; a stated code outside it goes to the model
    # {code: info} from Pricer.priced_codes: when set, candidates are narrowed to codes
    # the MRF prices (fetch top_k * candidate_depth, keep the first top_k priced).
    # None = every code the index returns.
    priced_codes: Optional[Dict[str, Dict[str, Any]]] = None
    candidate_depth: int = 5
    # "consensus": the model names its own code(s) first; they are checked in the
    # index (catalog) and the price file and merged with the search's candidates.
    decide_mode: str = "search"
    catalog: Optional[Dict[str, Dict[str, str]]] = None
    # consensus only: drop the decision's codes when the proposal named none and the
    # chosen codes do not describe the procedure (code_support.no_matching_code).
    no_code_guard: bool = True
    # eval_id -> the asked plan's negotiated rate (load_key_rates), for answer_outcome
    key_rates: Optional[Dict[str, float]] = None

    def _billing_vocabulary(self) -> set:
        """Every word of the code index and the price file's billing descriptions."""
        if getattr(self, "_vocabulary", None) is None:
            texts = [text for family_codes in (self.catalog or {}).values()
                     for text in family_codes.values()]
            texts += [info.get("mrf_description") or "" for info in self.pricer.priced_codes().values()]
            self._vocabulary = code_support.vocabulary(texts)
        return self._vocabulary

    def _billing_documents(self) -> List[set]:
        """The word set of each index descriptor and billing description."""
        if getattr(self, "_documents", None) is None:
            texts = [text for family_codes in (self.catalog or {}).values()
                     for text in family_codes.values()]
            texts += [info.get("mrf_description") or "" for info in self.pricer.priced_codes().values()]
            self._documents = [set(re.findall(r"[a-z0-9]+", str(text).lower())) for text in texts if text]
        return self._documents

    def _descriptors(self) -> Dict[str, List[str]]:
        """Index descriptors of 4+ words (mrf_codes.quoted_descriptor_codes)."""
        if getattr(self, "_descriptor_index", None) is None:
            self._descriptor_index = mrf_codes.descriptor_index(self.catalog or {})
        return self._descriptor_index

    def _index_text(self, code: str) -> str:
        """The index descriptor for ``code``, "" when the index does not hold it."""
        for family_name in ("CPT", "HCPCS"):
            text = (self.catalog or {}).get(family_name, {}).get(code)
            if text:
                return str(text)
        if self.catalog is None:  # no catalog loaded: the price file's own wording
            return str(self.pricer.priced_codes().get(code, {}).get("mrf_description") or "")
        return ""

    def _narrow(self, items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """The first top_k priced candidates, each with how widely it is billed and the
        hospitals' own description (mrf_codes.candidate_fields)."""
        if self.priced_codes is None:
            return items[: self.top_k], 0
        kept: List[Dict[str, Any]] = []
        dropped = 0
        for item in items:
            code = str(item.get("code", "")).strip().upper()
            info = self.priced_codes.get(code)
            if not info:
                dropped += 1
                continue
            if len(kept) < self.top_k:
                kept.append({**item, **mrf_codes.candidate_fields(info)})
        return kept, dropped

    def run_case(self, case: Mapping[str, Any], target: Mapping[str, Any]) -> Dict[str, Any]:
        """One case, one generation at a time."""
        steps = self._case_steps(case, target)
        try:
            prompt, max_tokens = next(steps)
            while True:
                prompt, max_tokens = steps.send(self.client.complete(prompt, max_tokens=max_tokens))
        except StopIteration as done:
            return done.value

    def run_cases(self, pairs: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]]) -> List[Dict[str, Any]]:
        """Many cases in lockstep: every case's next prompt goes out as ONE batch.

        A case is four dependent generations (intent, extract, decide, answer), so
        batching is across cases: round k sends the k-th prompt of every case at once.
        """
        steps = [self._case_steps(case, target) for case, target in pairs]
        records: List[Optional[Dict[str, Any]]] = [None] * len(steps)
        pending: Dict[int, Tuple[str, int]] = {}
        for index, gen in enumerate(steps):
            try:
                pending[index] = next(gen)
            except StopIteration as done:
                records[index] = done.value
        while pending:
            order = list(pending)
            completions = complete_many(self.client, [pending[i] for i in order])
            pending = {}
            for index, completion in zip(order, completions):
                try:
                    pending[index] = steps[index].send(completion)
                except StopIteration as done:
                    records[index] = done.value
        return cast(List[Dict[str, Any]], records)

    def _case_steps(self, case: Mapping[str, Any], target: Mapping[str, Any]):
        """Generator behind run_case: yields (prompt, max_tokens), is sent a Completion."""
        from . import config

        query = str(case["eval_query"])
        truth_codes_mrf = {str(code) for code in case.get("ground_truth_code_MRF") or []}
        truth_codes_all = {str(code) for code in case.get("ground_truth_codes") or []}
        truth_rows = {str(row) for row in case.get("ground_truth_row_ids") or []}

        record: Dict[str, Any] = {
            "eval_id": case["eval_id"], "subtype": target.get("subtype"),
            "intent_target": target.get("intent"), "n_rows_gt": len(truth_rows),
            "n_codes_gt": len(truth_codes_mrf),
            "parse_failures": [], "recovered": [], "errors": [], "latency_ms": {},
        }

        # 1. intent -----------------------------------------------------------
        intent_prompt = build_intent_prompt(query)
        intent_completion = yield (
            intent_prompt, config.max_new_tokens("intent", intent_prompt))
        record["latency_ms"]["intent"] = intent_completion.latency_ms
        if intent_completion.error:
            record["errors"].append("intent: " + intent_completion.error)
        predicted_intent = parse_intent(intent_completion.text)
        if predicted_intent not in INTENT_LABELS:
            record["parse_failures"].append("intent")
            predicted_intent = "invalid"
        record["intent_pred"] = predicted_intent

        # 2. entity extraction ------------------------------------------------
        extraction_prompt = build_categorizer_prompt(query)
        extraction = yield (
            extraction_prompt, config.max_new_tokens("categorize", extraction_prompt))
        record["latency_ms"]["extract"] = extraction.latency_ms
        if extraction.error:
            record["errors"].append("extract: " + extraction.error)
        categorized = safe_parse(extraction.text)
        if not categorized:
            record["parse_failures"].append("extract")
        categorized = {field_name: [str(value) for value in (categorized.get(field_name) or [])]
                       for field_name in FIELD_ORDER}
        record["extraction"] = categorized

        raw_hospitals, raw_insurers = move_payers_out_of_hospitals(
            categorized["hospital"], categorized["insurer"], self.pricer.hospitals, self.pricer.payers)
        hospitals = resolve_to_vocabulary(raw_hospitals, self.pricer.hospitals)
        insurers = fill_insurers_from_question(
            resolve_to_vocabulary(raw_insurers, self.pricer.payers), query, self.pricer.payers)
        hospitals = fill_hospitals_from_question(
            hospitals, query, self.pricer.hospitals, self.pricer.payers, insurers)
        record["resolved"] = {"hospital": hospitals, "insurer": insurers}

        # 3. retrieval --------------------------------------------------------
        medical_text = " ".join([*categorized["medical"], *categorized["medication"]])
        depth = self.top_k * (self.candidate_depth if self.priced_codes is not None else 1)
        candidate_cpt, dropped_cpt = self._narrow(
            self.retriever.retrieve(medical_text, "CPT", depth)
            if self.retrieve_family in ("both", "cpt") else [])
        candidate_hcpcs, dropped_hcpcs = self._narrow(
            self.retriever.retrieve(medical_text, "HCPCS", depth)
            if self.retrieve_family in ("both", "hcpcs") else [])
        ranked = [item["code"] for item in candidate_cpt + candidate_hcpcs]
        record["retrieval"] = {
            "recall_at_k": recall_at_k(ranked, truth_codes_mrf, len(ranked)),
            "mrr": reciprocal_rank(ranked, truth_codes_mrf),
            "n_candidates": len(ranked),
            "dropped_unpriced": dropped_cpt + dropped_hcpcs,
            "query": medical_text,
            "candidates": [{"family": family, "rank": rank, "code": item.get("code"),
                            "description": item.get("description") or item.get("text"),
                            "score": item.get("score")}
                           for family, items in (("CPT", candidate_cpt), ("HCPCS", candidate_hcpcs))
                           for rank, item in enumerate(items, start=1)],
        }

        # 4. decision ---------------------------------------------------------
        decision_context = {"medical": categorized["medical"], "hospital": categorized["hospital"],
                            "insurer": categorized["insurer"], "medication": categorized["medication"],
                            "cpt_candidates": candidate_cpt, "hcpcs_candidates": candidate_hcpcs}
        retrieved = {item["code"].upper() for item in candidate_cpt + candidate_hcpcs}
        # Stated-code fast path: a code the user typed is the decision, and the model is
        # not asked. In the A0 run (code only, 60 questions) the retriever found 0 of the
        # stated codes and the model, facing junk candidates, returned "none", 01999 or
        # nothing for 8. Same rule as HealthcarePricingPipeline: each code is checked in
        # the code index (the catalog) and every code it holds goes straight to SQL;
        # one it does not hold (a typo, a retired code) is dropped. The price DB check
        # only labels the route, it does not decide it:
        #   in the index, priced somewhere          -> route "stated_code"
        #   in the index, priced nowhere            -> route "stated_code_unpriced": no
        #     model substitute, so the answer says there is no published price
        #   no stated code in the index             -> route "model"
        typed = sorted(stated_codes(query))
        asked = {name.lower() for name in hospitals}
        coverage = {code: self.pricer.code_hospitals(code) for code in typed}
        record["stated_check"] = {
            code: {"hospitals_pricing": len(covered),
                   "at_asked_hospital": bool(asked & covered) if asked else None}
            for code, covered in coverage.items()}
        stated = [code for code in typed
                  if self.known_codes is None or code in self.known_codes]
        record["route"] = ("model" if not stated else
                           "stated_code" if any(coverage[code] for code in stated) else
                           "stated_code_unpriced")
        # No typed code, but the question quotes a code's index descriptor word for
        # word: that names the code as surely (mrf_codes.quoted_descriptor_codes).
        described: List[str] = []
        if not stated and self.catalog:
            quoted = mrf_codes.quoted_descriptor_codes(query, self._descriptors(), self.pricer.priced_codes())
            described = sorted(quoted)
            if described:
                record["route"] = "stated_description"
                record["quoted_descriptor"] = quoted
        fixed = stated or described
        proposal_text: Optional[str] = None
        named: Dict[str, Any] = {}
        if fixed:
            decided: Dict[str, Any] = {"cpt_list": [c for c in fixed if not is_hcpcs(c)],
                                       "hcpcs_list": [c for c in fixed if is_hcpcs(c)]}
        else:
            if self.decide_mode == "consensus":
                proposal_prompt = build_proposal_prompt(categorized["medical"] or [query], query)
                proposal = yield (
                    proposal_prompt, config.max_new_tokens("propose", proposal_prompt))
                record["latency_ms"]["propose"] = proposal.latency_ms
                proposal_text = proposal.text
                if proposal.error:
                    record["errors"].append("propose: " + proposal.error)
                named = safe_parse(proposal.text)
                if not named:
                    retry = yield (recovery_prompt(proposal_prompt), RECOVERY_TOKENS)
                    record["latency_ms"]["propose"] += retry.latency_ms
                    record.setdefault("recovery", {})["propose"] = retry.text
                    named = safe_parse(JSON_PREFIX + retry.text)
                    record["recovered" if named else "parse_failures"].append("propose")
                proposed = [mrf_codes.normalize(re.sub(r"^(?:CPT|HCPCS)\s*(?:CODE)?\s*#?:?\s*", "",
                                                       str(value).strip().upper()))
                            for value in [*(named.get("cpt_list") or []), *(named.get("hcpcs_list") or [])]]
                proposed = [code for code in dict.fromkeys(proposed) if code]
                index_text = {code: self._index_text(code) for code in proposed}
                priced_info = self.pricer.priced_codes()
                siblings = mrf_codes.family_siblings(
                    [*proposed, *ranked[:5]],
                    lambda codes: {code: self._index_text(code) for code in codes}, priced_info)
                merged = mrf_codes.merge_candidates(
                    candidate_cpt + candidate_hcpcs, proposed, priced_info, index_text, siblings)
                record["proposal"] = {
                    "proposed": proposed,
                    "in_index": [code for code in proposed if index_text[code]],
                    "priced": [code for code in proposed if code in priced_info],
                    "agree_with_search": [code for code in proposed if code in retrieved],
                    "key_proposed": bool(set(proposed) & (truth_codes_mrf | truth_codes_all)),
                    "siblings": sorted(siblings),
                    "key_in_candidates": bool({item["code"] for item in merged}
                                              & (truth_codes_mrf | truth_codes_all)),
                }
                merged_cpt, merged_hcpcs = mrf_codes.split_families(merged)
                decision_context = {**decision_context, "cpt_candidates": merged_cpt,
                                    "hcpcs_candidates": merged_hcpcs, "consensus": True}
                # `retrieved` stays search-only: codes_override then counts the codes
                # that came from outside the search, the model's own included.
            decision_prompt = build_decision_prompt(decision_context, query)
            decision = yield (
                decision_prompt, config.max_new_tokens("decide", decision_prompt))
            record["latency_ms"]["decide"] = decision.latency_ms
            if decision.error:
                record["errors"].append("decide: " + decision.error)
            decided = safe_parse(decision.text)
            if not decided:
                retry = yield (recovery_prompt(decision_prompt), RECOVERY_TOKENS)
                record["latency_ms"]["decide"] += retry.latency_ms
                record.setdefault("recovery", {})["decide"] = retry.text
                decided = safe_parse(JSON_PREFIX + retry.text)
                record["recovered" if decided else "parse_failures"].append("decide")
        # The model may override the retriever. This step used to keep only retrieved codes;
        # in the 12:07 v3 run that dropped 83 codes, 53 of them the correct one (95% of the
        # dropped codes on answer cases were right). Only text that is not shaped like a
        # code is rejected now; a code that does not exist simply prices no rows.
        def _as_code(value: Any) -> str:
            # The model sometimes echoes the whole candidate entry instead of its code.
            if isinstance(value, Mapping):
                value = next((value[key] for key in value if str(key).lower() == "code"), "")
            # ... or writes "CPT 29881" for 29881 (2 of the 8 A0 misses).
            return re.sub(r"^(?:CPT|HCPCS)\s*(?:CODE)?\s*#?:?\s*", "", str(value).strip().upper())

        requested = [code for code in (_as_code(value) for value in
                                       [*(decided.get("cpt_list") or []), *(decided.get("hcpcs_list") or [])])
                     if code]
        # The model said, before seeing any candidates, that no code exists; a pick
        # whose description leaves the procedure's words unexplained is then the
        # nearest real code, not this procedure (code_support).
        if requested and not fixed and self.decide_mode == "consensus" and self.no_code_guard:
            priced_info = self.pricer.priced_codes()
            chosen_texts = [text for code in requested
                            for text in (self._index_text(code),
                                         priced_info.get(code, {}).get("mrf_description"))
                            if text]
            unsupported = code_support.no_matching_code(
                named, categorized["medical"] or [query], chosen_texts)
            if unsupported:
                record["no_code_guard"] = {"dropped": requested, "unsupported": unsupported}
                requested = []
        # A procedure word that no billing description anywhere uses is not a real
        # procedure's (code_support.unknown_words): the chosen code is a stand-in.
        if requested and not fixed and self.no_code_guard and self.catalog and categorized["medical"]:
            unknown = code_support.unknown_words(categorized["medical"], self._billing_vocabulary())
            if unknown:
                record["no_code_guard"] = {"dropped": requested, "unknown": unknown}
                requested = []
        # A hyphenated technique word whose halves no billing description uses
        # together ("standing-wave") is invented (code_support.invented_compounds).
        if requested and not fixed and self.no_code_guard and self.catalog and categorized["medical"]:
            invented = code_support.invented_compounds(categorized["medical"], self._billing_documents())
            if invented:
                record["no_code_guard"] = {"dropped": requested, "invented": invented}
                requested = []
        describe = lambda codes: {code: self._index_text(code) for code in codes}
        if requested and not fixed:  # no guidance add-on priced as the procedure
            chosen = mrf_codes.drop_guidance(requested, describe)
            if chosen != requested:
                record["adjusted"] = {"from": requested, "to": chosen}
                requested = chosen
        predicted_codes = sorted({code for code in requested if CODE_RX.fullmatch(code)})
        if not fixed:  # the model chose: a "without then with" pair is one study
            predicted_codes = sorted(mrf_codes.combined_contrast_codes(
                predicted_codes, query, lambda codes: {code: self._index_text(code) for code in codes},
                self.pricer.priced_codes()))
        record["hallucinated_codes"] = sorted({code for code in requested if not CODE_RX.fullmatch(code)})
        record["codes_override"] = sorted(set(predicted_codes) - retrieved)
        record["codes_from_question"] = sorted(set(record["codes_override"]) & stated_codes(query))
        record["codes_pred"] = predicted_codes

        # 5. price lookup -----------------------------------------------------
        # No hospital, no price: across every hospital the rows are other people's
        # rates (pipeline.run asks the same question).
        ask_hospital = bool(predicted_codes) and not hospitals
        record["asked_for_hospital"] = ask_hospital
        rows = [] if ask_hospital else self.pricer.rows(
            predicted_codes, hospitals, insurers, substring_names=False)
        rows_substring = [] if ask_hospital else self.pricer.rows(
            predicted_codes, hospitals, insurers, substring_names=True)
        predicted_rows = {str(row["row_id"]) for row in rows}
        predicted_rows_substring = {str(row["row_id"]) for row in rows_substring}
        record["rows_pred"] = sorted(predicted_rows)
        record["rates_pred"] = sorted({float(row["rate"]) for row in rows if row["rate"] is not None})
        record["cash_pred"] = sorted({float(row["cash"]) for row in rows if row["cash"] is not None})

        # 6. answer -----------------------------------------------------------
        # Up to 10 rows per code: with one code this is rows[:10] as before; with a list
        # (a bill), every code reaches the answer instead of the first filling the cap.
        def _row_codes(row: Mapping[str, Any]) -> Set[str]:
            return {str(row.get(key) or "").strip().upper() for key in ("cpt", "hcpcs")}

        code_rows = {code: [row for row in rows if code in _row_codes(row)]
                     for code in predicted_codes}
        if len(predicted_codes) >= 2:
            shown: List[Mapping[str, Any]] = []
            for code in predicted_codes:
                shown.extend(row for row in code_rows[code][:10] if row not in shown)
        else:
            shown = list(rows[:10])
        answer_input = {"price_summary": answer_rows(shown),
                        "code_counts": {code: len(found) for code, found in code_rows.items()},
                        "filters_used": {"codes": predicted_codes,
                                         "hospitals": hospitals, "insurers": insurers}}
        answer_output: Dict[str, Any] = {"cpt_list": predicted_codes}
        if stated:
            answer_output.update(source="question",
                                 not_in_index=[code for code in typed if code not in stated])
        if ask_hospital:
            text = ASK_FOR_HOSPITAL
            record["latency_ms"]["answer"] = 0.0
        else:
            answer_prompt = build_answer_prompt(query, answer_output, answer_input)
            answer = yield (
                answer_prompt, config.max_new_tokens("answer", answer_prompt))
            record["latency_ms"]["answer"] = answer.latency_ms
            if answer.error:
                record["errors"].append("answer: " + answer.error)
            text = final_answer(answer.text)
        if not text:
            record["parse_failures"].append("answer")
        record["answer"] = text

        # ---- scores ---------------------------------------------------------
        pivot = str(case["eval_id"]).split("_")[0].upper()
        record["pivot"] = pivot
        record["codes"] = {
            "dice_mrf": dice(predicted_codes, truth_codes_mrf),
            "jaccard_mrf": jaccard(predicted_codes, truth_codes_mrf),
            "dice_all": dice(predicted_codes, truth_codes_all),
            "jaccard_all": jaccard(predicted_codes, truth_codes_all),
            "returned_unpriced": bool(set(predicted_codes) & (truth_codes_all - truth_codes_mrf)),
            "pivot_hit": pivot in predicted_codes,
            "pivot_retrieved": pivot in {code.upper() for code in ranked},
        }
        record["rows"] = {
            "dice_raw": dice(predicted_rows, truth_rows),
            "jaccard_raw": jaccard(predicted_rows, truth_rows),
            "dice_substring": dice(predicted_rows_substring, truth_rows),
            "sql_exact": predicted_rows == truth_rows,
            "sql_exact_substring": predicted_rows_substring == truth_rows,
            "any_hit": bool(predicted_rows & truth_rows),
            "dice_collapsed": dice(collapse(rows), collapse_rows_from_ids(self.pricer, sorted(truth_rows))),
        }

        keyed_rates, keyed_cash = self.pricer.keyed_rates(sorted(truth_rows))
        allowed_truth = keyed_rates | keyed_cash
        allowed_returned = set(record["rates_pred"]) | set(record["cash_pred"])
        cited = amounts(text)
        unknown = [value for value in cited if not matches_any(value, allowed_truth | allowed_returned)]
        record["rates"] = {
            "cited": cited,
            "n_cited": len(cited),
            "grounded_in_key": all(matches_any(value, allowed_truth) for value in cited) if cited else None,
            "grounded_in_rows": all(matches_any(value, allowed_returned) for value in cited) if cited else None,
            "headline_matches_key": (matches_any(cited[0], allowed_truth) if cited else None),
            "right_number_wrong_row": bool(cited and matches_any(cited[0], allowed_truth)
                                           and not (predicted_rows & truth_rows)),
            "hallucinated": unknown,
        }
        record["outcome"] = answer_outcome(record, truth_codes_mrf | truth_codes_all,
                                           (self.key_rates or {}).get(str(case["eval_id"])))
        record["ner"] = {}
        record["ner_counts"] = {}
        labels = entity_labels(target)
        record["entities"] = entity_checks(case, labels, categorized, record["resolved"])
        for field_name in FIELD_ORDER:
            # Both sides normalized: comparing the lower-cased prediction with the
            # label's own casing ("upmc lititz" vs "Upmc Lititz") scored 0 on every
            # v3/v4 run.
            predicted_set = {normalize_entity(value) for value in categorized[field_name]}
            truth_set = {normalize_entity(value) for value in labels[field_name] if value}
            record["ner"][field_name] = prf1_sets(predicted_set, truth_set)
            record["ner_counts"][field_name] = [len(predicted_set), len(truth_set),
                                                len(predicted_set & truth_set)]
        record["raw"] = {"intent": intent_completion.text, "extract": extraction.text,
                         "propose": proposal_text,
                         "decide": None if fixed else decision.text,
                         "answer": None if ask_hospital else answer.text}
        return record


def _outcome_block(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    scored = [record for record in records if record.get("outcome")]
    by_subtype: Dict[str, Dict[str, int]] = {}
    for record in scored:
        entry = by_subtype.setdefault(str(record.get("subtype") or "?"), {"n": 0, "correct": 0})
        entry["n"] += 1
        entry["correct"] += record["outcome"] in CORRECT_OUTCOMES
    counts: Dict[str, int] = {}
    for record in scored:
        counts[record["outcome"]] = counts.get(record["outcome"], 0) + 1
    correct = sum(entry["correct"] for entry in by_subtype.values())
    return {"n": len(scored), "correct": correct, "accuracy": ratio(correct, len(scored)),
            "by_subtype": dict(sorted(by_subtype.items())), "counts": counts}


def _by_route(records: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(record.get("route") or "model", []).append(record)
    return groups


def collapse(rows: Sequence[Mapping[str, Any]]) -> Set[str]:
    """Row identity at the level a patient cares about: (code, hospital, payer)."""
    out: Set[str] = set()
    for row in rows:
        code = str(row.get("cpt") or row.get("hcpcs") or "").strip().upper()
        out.add(f"{code}|{str(row.get('hospital','')).casefold()}|{str(row.get('payer','')).casefold()}")
    return out


def collapse_rows_from_ids(pricer: Pricer, row_ids: Iterable[str]) -> Set[str]:
    row_ids = list(row_ids)
    if not row_ids:
        return set()
    placeholders = ",".join("?" * len(row_ids))
    rows = pricer.con.execute(
        f"SELECT cpt, hcpcs, hospital, payer FROM rows_ext WHERE row_id IN ({placeholders})",
        [str(row_id) for row_id in row_ids]).fetchall()
    return collapse([{"cpt": cpt, "hcpcs": hcpcs, "hospital": hospital, "payer": payer}
                     for cpt, hcpcs, hospital, payer in rows])


# ---------------------------------------------------------------------------
# aggregate report
# ---------------------------------------------------------------------------


def confusion(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    matrix: Dict[str, Dict[str, int]] = {}
    for record in records:
        expected = str(record.get("intent_target"))
        predicted = str(record.get("intent_pred"))
        matrix.setdefault(expected, {})
        matrix[expected][predicted] = matrix[expected].get(predicted, 0) + 1
    return matrix


def per_class_f1(records: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for label in labels:
        predicted = {str(record["eval_id"]) for record in records if record.get("intent_pred") == label}
        truth = {str(record["eval_id"]) for record in records if record.get("intent_target") == label}
        precision, recall, f1 = prf1(predicted, truth)
        out[label] = {"precision": precision, "recall": recall, "f1": f1, "support": len(truth)}
    return out


def ceiling_dice(records: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Best Dice reachable given a key of the whole category and a top-k shortlist.

    With 28 codes keyed and 10 candidates, even a perfect retriever that returns
    all ten tops out at ``2*10/(10+28) = 0.53``. Reporting the ceiling next to the
    score is the difference between "the model is bad" and "the metric is capped".
    """
    values: List[float] = []
    for record in records:
        key = int(record.get("n_codes_gt") or 0)
        k = int(record.get("retrieval", {}).get("n_candidates") or 0)
        if not key or not k:
            continue
        best = min(k, key)
        values.append(2 * best / (k + key))
    return mean(values)


CORRECT_OUTCOMES = ("correct price", "silent")


def answer_outcome(record: Mapping[str, Any], key_codes: Iterable[str],
                   key_rate: Optional[float]) -> str:
    """What the user got, scored like the v4 report's "grounded" rule.

    A case that should be answered (keyed rows) is correct when the key code was
    picked, the returned rows hold the asked plan's negotiated rate (``key_rate``,
    pt_eval_*_meta.jsonl "rate"), and every $ figure in the answer lies within the
    low-high of the returned rates and cash prices. The first failing step names
    the outcome. A case that should not be priced (clarify, abstain) is correct
    when the answer quotes no figure. Matches are to the cent.
    """
    cited = list((record.get("rates") or {}).get("cited") or [])
    if not record.get("n_rows_gt"):
        return "quoted a price" if cited else "silent"
    if not {str(code) for code in key_codes} & {str(code) for code in record.get("codes_pred") or []}:
        return "code missed"
    cents = lambda value: round(float(value) * 100)
    rates = [value for value in record.get("rates_pred") or [] if value is not None]
    if key_rate is None or cents(key_rate) not in {cents(value) for value in rates}:
        return "price not returned"
    returned = [cents(value) for value in rates + [v for v in record.get("cash_pred") or [] if v is not None]]
    if not cited or not all(min(returned) <= cents(value) <= max(returned) for value in cited):
        return "answer missed the price"
    return "correct price"


def load_key_rates(*directories: Any) -> Dict[str, float]:
    """``{eval_id: rate}`` from the pt_eval_*_meta.jsonl files in ``directories``: the
    asked plan's own negotiated rate, which answer_outcome checks the rows for.

    The first directory wins, and within one the newest version: v2 reuses eval_ids
    with other rates (45378_000060_A1 is 2250.0 in v2, 2300.0 in v3/v4), so the
    dataset's own meta file, staged beside its cases, must come first."""
    def version(path: Path) -> int:
        found = re.search(r"pt_eval_v(\d+)", path.name)
        return int(found.group(1)) if found else -1

    rates: Dict[str, float] = {}
    for directory in directories:
        if directory is None or not Path(directory).is_dir():
            continue
        for path in sorted(Path(directory).glob("pt_eval_*_meta.jsonl"), key=version, reverse=True):
            for row in load_jsonl(path):
                if row.get("eval_id") and row.get("rate") is not None:
                    rates.setdefault(str(row["eval_id"]), float(row["rate"]))
    return rates


def aggregate(records: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> Dict[str, Any]:
    priced = [record for record in records if record["n_rows_gt"] > 0]
    abstain = [record for record in records if record["n_rows_gt"] == 0]
    codes_scored = [record for record in records if record["codes"]["dice_mrf"] is not None]

    stratum_block: Dict[str, Dict[str, Optional[float]]] = {}
    for name, predicate in ROW_STRATA:
        subset = [record for record in priced if predicate(record["n_rows_gt"])]
        stratum_block[name] = {"n": len(subset),
                               "dice_raw": mean(record["rows"]["dice_raw"] for record in subset),
                               "jaccard_raw": mean(record["rows"]["jaccard_raw"] for record in subset)}

    ner_block: Dict[str, Dict[str, Optional[float]]] = {}
    for field_name in FIELD_ORDER:
        precision_values = [record["ner"][field_name][0] for record in records]
        recall_values = [record["ner"][field_name][1] for record in records]
        f1_values = [record["ner"][field_name][2] for record in records]
        predicted_total = sum(record["ner_counts"][field_name][0] for record in records)
        truth_total = sum(record["ner_counts"][field_name][1] for record in records)
        hit_total = sum(record["ner_counts"][field_name][2] for record in records)
        micro_precision = hit_total / predicted_total if predicted_total else None
        micro_recall = hit_total / truth_total if truth_total else None
        ner_block[field_name] = {
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                   if micro_precision and micro_recall else 0.0 if truth_total else None),
            "f1_per_case": mean(f1_values),
            "exact_match": ratio(sum(1 for record in records if record["ner"][field_name][2] == 1.0), len(records)),
            "n_predicted": predicted_total,
            "n_truth": truth_total,
        }

    cited_records = [record for record in records if record["rates"]["n_cited"] > 0]
    return {
        "run": dict(meta),
        "n_cases": len(records),
        "codes": {
            "n_scored": len(codes_scored),
            "dice_mrf": mean(record["codes"]["dice_mrf"] for record in codes_scored),
            "jaccard_mrf": mean(record["codes"]["jaccard_mrf"] for record in codes_scored),
            "dice_all": mean(record["codes"]["dice_all"] for record in codes_scored),
            "jaccard_all": mean(record["codes"]["jaccard_all"] for record in codes_scored),
            "returned_unpriced_rate": ratio(sum(1 for record in records
                                                if record["codes"]["returned_unpriced"]), len(records)),
            "hallucinated_codes": sum(len(record["hallucinated_codes"]) for record in records),
            "codes_override": sum(len(record.get("codes_override") or []) for record in records),
            "codes_from_question": sum(len(record.get("codes_from_question") or [])
                                       for record in records),
            # per route, so the fast path cannot hide a change in the model's own code choice
            "by_route": {route: {"n": len(group),
                                 "pivot_hit_rate": ratio(sum(1 for r in group if r["codes"]["pivot_hit"]),
                                                         len(group))}
                         for route, group in _by_route(records).items()},
            "dice_ceiling": ceiling_dice(records),
            "pivot_hit_rate": ratio(sum(1 for record in records if record["codes"]["pivot_hit"]), len(records)),
            "pivot_retrieved_rate": ratio(sum(1 for record in records
                                             if record["codes"]["pivot_retrieved"]), len(records)),
        },
        "rows": {
            "n_scored": len(priced),
            "dice_raw": mean(record["rows"]["dice_raw"] for record in priced),
            "jaccard_raw": mean(record["rows"]["jaccard_raw"] for record in priced),
            "dice_collapsed": mean(record["rows"]["dice_collapsed"] for record in priced),
            "dice_substring_names": mean(record["rows"]["dice_substring"] for record in priced),
            "sql_exact": ratio(sum(1 for record in priced if record["rows"]["sql_exact"]), len(priced)),
            "sql_exact_substring": ratio(sum(1 for record in priced
                                             if record["rows"]["sql_exact_substring"]), len(priced)),
            "any_hit": ratio(sum(1 for record in priced if record["rows"]["any_hit"]), len(priced)),
            "by_stratum": stratum_block,
        },
        "rates": {
            "n_cited": len(cited_records),
            "grounded_in_key": ratio(sum(1 for record in cited_records
                                         if record["rates"]["grounded_in_key"]), len(cited_records)),
            "grounded_in_rows": ratio(sum(1 for record in cited_records
                                          if record["rates"]["grounded_in_rows"]), len(cited_records)),
            "headline_matches_key": ratio(sum(1 for record in cited_records
                                              if record["rates"]["headline_matches_key"]), len(cited_records)),
            "right_number_wrong_row": sum(1 for record in records
                                          if record["rates"]["right_number_wrong_row"]),
            "hallucinated_figures": sum(len(record["rates"]["hallucinated"]) for record in records),
        },
        "abstention": {
            "n": len(abstain),
            "correct_silence": ratio(sum(1 for record in abstain
                                         if not record["rates"]["cited"] and not record["rows_pred"]),
                                     len(abstain)),
            "false_price": ratio(sum(1 for record in abstain
                                     if record["rates"]["cited"] or record["rows_pred"]), len(abstain)),
            # codes dropped because the proposal named none and they do not describe
            # the procedure (code_support): a drop on a case with a keyed row is a cost
            "no_code_guard": {
                "fired": sum(1 for record in records if record.get("no_code_guard")),
                "on_abstain_cases": sum(1 for record in abstain if record.get("no_code_guard")),
                "on_answer_cases": sum(1 for record in records
                                       if record.get("no_code_guard") and record["n_rows_gt"]),
            },
        },
        # what the user got: the v4 report's outcome, per subtype (answer_outcome)
        "outcomes": _outcome_block(records),
        # extraction against the case's own hospital, payer and procedure (entity_checks)
        "entities": {
            name: {"n": len(checked := [record["entities"][name] for record in records
                                        if record.get("entities", {}).get(name) is not None]),
                   "correct": sum(1 for ok in checked if ok),
                   "accuracy": ratio(sum(1 for ok in checked if ok), len(checked))}
            for name in ("medical", "hospital", "insurer", "insurer_named")},
        "ner": {"per_field": ner_block,
                "macro_f1": mean(value["f1"] for value in ner_block.values()),
                "macro_f1_per_case": mean(value["f1_per_case"] for value in ner_block.values())},
        "intent": {
            "accuracy": ratio(sum(1 for record in records
                                  if record["intent_pred"] == record["intent_target"]), len(records)),
            "per_class": per_class_f1(records, INTENT_LABELS),
            "macro_f1": mean(value["f1"] for value in per_class_f1(records, INTENT_LABELS).values()
                             if value["support"] > 0),
            "labels_present": sorted(label for label, block in
                                     per_class_f1(records, INTENT_LABELS).items() if block["support"] > 0),
            "confusion": confusion(records),
        },
        # consensus mode only: how often the model's own code was right, real and
        # priced, and how often it agreed with the search (the cases that ran it)
        "proposal": {
            "n": len(proposals := [record["proposal"] for record in records if record.get("proposal")]),
            "key_proposed": ratio(sum(1 for p in proposals if p["key_proposed"]), len(proposals)),
            "any_in_index": ratio(sum(1 for p in proposals if p["in_index"]), len(proposals)),
            "any_priced": ratio(sum(1 for p in proposals if p["priced"]), len(proposals)),
            "agrees_with_search": ratio(sum(1 for p in proposals if p["agree_with_search"]),
                                        len(proposals)),
        },
        "retrieval": {
            "recall_at_k": mean(record["retrieval"]["recall_at_k"] for record in records),
            "mrr": mean(record["retrieval"]["mrr"] for record in records),
            "mean_candidates": mean([float(record["retrieval"]["n_candidates"]) for record in records]),
        },
        "ops": {
            "parse_failure_rate": ratio(sum(1 for record in records if record["parse_failures"]), len(records)),
            # Empty generation is an infrastructure failure, not a model miss; without this
            # the run reads as "the model scored 0" when in fact nothing was generated.
            "generation_error_cases": sum(1 for record in records if record.get("errors")),
            "generation_errors": _error_counts(records),
            "parse_failures_by_step": {
                step: sum(1 for record in records if step in record["parse_failures"])
                for step in ("intent", "extract", "propose", "decide", "answer")},
            # replies with no JSON that the started-reply retry turned into one
            "recovered_by_step": {
                step: sum(1 for record in records if step in record.get("recovered", ()))
                for step in ("propose", "decide")},
            # a stated-code case never calls decide, so a step's latency covers the cases that ran it
            "latency_ms": {step: {"mean": mean(record["latency_ms"][step] for record in records
                                               if step in record["latency_ms"]),
                                  "p95": percentile([record["latency_ms"][step] for record in records
                                                     if step in record["latency_ms"]], 0.95)}
                           for step in ("intent", "extract", "propose", "decide", "answer")},
            "tokens": {"prompt": meta.get("prompt_tokens"), "completion": meta.get("completion_tokens")},
        },
    }


def _error_counts(records):
    """How many cases each generation error hit, keyed by a truncated message."""
    counts = {}
    for record in records:
        seen = set()
        for entry in record.get("errors") or []:
            key = entry.split(": ", 1)[-1][:160]
            if key in seen:
                continue
            seen.add(key)
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def format_report(report: Mapping[str, Any]) -> str:
    def pct(value: Optional[float]) -> str:
        return "—" if value is None else f"{100 * value:.1f}%"

    def num(value: Optional[float]) -> str:
        return "—" if value is None else f"{value:.3f}"

    lines: List[str] = []
    lines.append(f"cases: {report['n_cases']}   model: {report['run'].get('model')} "
                 f"({report['run'].get('backend')})   "
                 f"retriever: {report['run'].get('retriever')} (top_k={report['run'].get('top_k')})")
    lines.append("")
    lines.append("CODES (set overlap vs the answer key)")
    lines.append(f"  Dice    vs ground_truth_code_MRF : {num(report['codes']['dice_mrf'])}")
    lines.append(f"  Jaccard vs ground_truth_code_MRF : {num(report['codes']['jaccard_mrf'])}")
    lines.append(f"  Dice    vs ground_truth_codes    : {num(report['codes']['dice_all'])}")
    lines.append(f"  Jaccard vs ground_truth_codes    : {num(report['codes']['jaccard_all'])}")
    lines.append(f"  returned a code with no priced row: {pct(report['codes']['returned_unpriced_rate'])}")
    lines.append(f"  codes rejected (not code-shaped)   : {report['codes']['hallucinated_codes']}")
    lines.append(f"  codes kept that the retriever missed: {report['codes'].get('codes_override', 0)}"
                 f"  (stated in the question: {report['codes'].get('codes_from_question', 0)})")
    for route, block in (report['codes'].get('by_route') or {}).items():
        lines.append(f"  route {route:12}: {block['n']:4} cases, pivot code chosen {pct(block['pivot_hit_rate'])}")
    lines.append(f"  Dice ceiling for top-k vs category key: {num(report['codes']['dice_ceiling'])}")
    lines.append(f"  pivot code selected / retrieved  : {pct(report['codes']['pivot_hit_rate'])} / "
                 f"{pct(report['codes']['pivot_retrieved_rate'])}")
    lines.append("")
    lines.append("ROWS")
    lines.append(f"  Dice raw / Jaccard raw      : {num(report['rows']['dice_raw'])} / {num(report['rows']['jaccard_raw'])}")
    lines.append(f"  Dice collapsed (code,place,payer): {num(report['rows']['dice_collapsed'])}")
    lines.append(f"  SQL row set exact (exact names)   : {pct(report['rows']['sql_exact'])}")
    lines.append(f"  SQL row set exact (substring names): {pct(report['rows']['sql_exact_substring'])}")
    lines.append(f"  any keyed row returned             : {pct(report['rows']['any_hit'])}")
    for name, block in report["rows"]["by_stratum"].items():
        lines.append(f"    {name:>3} keyed rows (n={block['n']:>3}) : Dice {num(block['dice_raw'])}")
    lines.append("")
    lines.append("NEGOTIATED RATE")
    lines.append(f"  cases citing a figure            : {report['rates']['n_cited']}")
    lines.append(f"  every figure is a keyed rate     : {pct(report['rates']['grounded_in_key'])}")
    lines.append(f"  every figure is a returned rate  : {pct(report['rates']['grounded_in_rows'])}")
    lines.append(f"  headline figure is the keyed rate: {pct(report['rates']['headline_matches_key'])}")
    lines.append(f"  right number, wrong row          : {report['rates']['right_number_wrong_row']}")
    lines.append(f"  hallucinated figures             : {report['rates']['hallucinated_figures']}")
    lines.append("")
    outcomes = report.get("outcomes") or {}
    if outcomes.get("n"):
        lines.append(f"ANSWER ACCURACY (correct price, or silence when it should not price)")
        lines.append(f"  overall : {outcomes['correct']}/{outcomes['n']}  {pct(outcomes['accuracy'])}")
        lines.append("  " + "  ".join(f"{name} {entry['correct']}/{entry['n']}"
                                      for name, entry in outcomes["by_subtype"].items()))
        lines.append("  " + ", ".join(f"{name} {count}" for name, count in
                                      sorted(outcomes["counts"].items(), key=lambda kv: -kv[1])))
        lines.append("")
    lines.append(f"ABSTENTION (n={report['abstention']['n']})")
    lines.append(f"  correct silence : {pct(report['abstention']['correct_silence'])}")
    lines.append(f"  quoted a price anyway: {pct(report['abstention']['false_price'])}")
    guard = report["abstention"].get("no_code_guard")
    if guard and guard["fired"]:
        lines.append(f"  no-code guard dropped codes: {guard['fired']} cases "
                     f"({guard['on_abstain_cases']} abstain, {guard['on_answer_cases']} answer)")
    lines.append("")
    lines.append("ENTITIES (each case's own hospital, payer and procedure)")
    labels = {"medical": "procedure", "hospital": "hospital, resolved", "insurer": "payer, resolved",
              "insurer_named": "payer named"}
    for name, block in (report.get("entities") or {}).items():
        lines.append(f"  {labels.get(name, name):<20} {block['correct']}/{block['n']}  "
                     f"{pct(block['accuracy'])}")
    lines.append("")
    lines.append("NER (micro over entity mentions)")
    for field_name, block in report["ner"]["per_field"].items():
        lines.append(f"  {field_name:<11} P {num(block['precision'])}  R {num(block['recall'])}  "
                     f"F1 {num(block['f1'])}  exact-set {pct(block['exact_match'])}  "
                     f"({block['n_truth']} truth)")
    lines.append(f"  macro F1: {num(report['ner']['macro_f1'])}")
    lines.append("")
    lines.append("INTENT")
    lines.append(f"  accuracy : {pct(report['intent']['accuracy'])}")
    lines.append(f"  macro F1 : {num(report['intent']['macro_f1'])}")
    for label, block in report["intent"]["per_class"].items():
        lines.append(f"  {label:<19} P {num(block['precision'])}  R {num(block['recall'])}  "
                     f"F1 {num(block['f1'])}  n={block['support']}")
    lines.append("")
    lines.append("RETRIEVAL")
    lines.append(f"  recall@k : {pct(report['retrieval']['recall_at_k'])}")
    lines.append(f"  MRR      : {num(report['retrieval']['mrr'])}")
    lines.append("")
    lines.append("OPS")
    lines.append(f"  cases with a parse failure: {pct(report['ops']['parse_failure_rate'])}")
    lines.append(f"  by step: {report['ops']['parse_failures_by_step']}")
    lines.append(f"  recovered by the JSON retry: {report['ops'].get('recovered_by_step')}")
    if report["ops"].get("generation_error_cases"):
        lines.append(f"  GENERATION FAILED in {report['ops']['generation_error_cases']} case(s) "
                     "\u2014 not model errors: nothing was produced at all:")
        for message, count in report["ops"]["generation_errors"].items():
            lines.append(f"    x{count} {message}")
    for step, block in report["ops"]["latency_ms"].items():
        lines.append(f"  {step:<7} mean {num((block['mean'] or 0) / 1000)}s  p95 {num((block['p95'] or 0) / 1000)}s")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


CASES_FILE = "pt_eval_v2.jsonl"
TARGETS_FILE = "pt_eval_v2_targets.jsonl"


def find_dataset_dir(explicit: Optional[Any] = None, root: Optional[Path] = None) -> Path:
    """Where the eval set lives, without making the caller guess.

    The dataset sat in ``eval_dataset/`` on the harness branch and in ``eval/`` in
    the development checkout; both are searched so a notebook cell needs no path.

    A directory holding the cases but not the answer keys is only returned when no
    complete directory exists — otherwise a checkout with cases in one place and
    keys in the other would silently score against nothing.
    """
    if explicit is not None:
        path = Path(explicit)
        if not (path / CASES_FILE).exists():
            raise FileNotFoundError(f"{path} has no {CASES_FILE}")
        return path

    root = Path(root or Path(__file__).resolve().parent.parent)
    candidates = [root / name for name in ("eval_dataset", "eval")]
    complete = [
        d for d in candidates
        if (d / CASES_FILE).exists() and (d / TARGETS_FILE).exists()
    ]
    if complete:
        return complete[0]
    for candidate in candidates:
        if (candidate / CASES_FILE).exists():
            return candidate  # find_targets explains what is missing
    raise FileNotFoundError(
        f"no {CASES_FILE} under {root}/eval_dataset or {root}/eval — "
        "pass dataset=/path/to/dir")


def find_targets(dataset_dir: Path, root: Optional[Path] = None) -> Path:
    """The answer keys, beside the cases or in the sibling dataset directory.

    Cases and keys are keyed by ``eval_id`` and are shipped in the same directory;
    a checkout that split them across ``eval/`` and ``eval_dataset/`` still works,
    as long as one of them has both. Raises naming every directory searched, so a
    half-shipped dataset says which file went missing instead of a bare ENOENT.
    """
    dataset_dir = Path(dataset_dir)
    root = Path(root or dataset_dir.parent)
    searched = [dataset_dir / TARGETS_FILE]
    if (dataset_dir / TARGETS_FILE).exists():
        return searched[0]

    for sibling in ("eval", "eval_dataset"):
        candidate = root / sibling / TARGETS_FILE
        if candidate == searched[0]:
            continue
        searched.append(candidate)
        if candidate.exists():
            return candidate

    n_cases = sum(1 for line in (dataset_dir / CASES_FILE).read_text(encoding="utf-8").splitlines() if line.strip())
    raise FileNotFoundError(
        f"{TARGETS_FILE} not found ({n_cases} cases in {dataset_dir}). "
        "Searched: " + ", ".join(str(path) for path in searched) +
        ". The answer keys ship beside the cases; re-run git pull, or pass "
        "dataset=/path/to/dir that contains both files.")


def load_catalog_module():
    """``eval/categories.py`` (or ``eval_code_gen/``) as an importable module."""
    root = Path(__file__).resolve().parent.parent
    for directory in (root / "eval_code_gen", root / "eval"):
        if (directory / "categories.py").exists():
            sys.path.insert(0, str(directory))
            break
    from categories import load_catalog  # type: ignore

    return load_catalog


def catalog_from_qdrant(qdrant_path: Optional[Any] = None) -> Dict[str, Dict[str, str]]:
    """``{family: {code: text}}`` read out of the store the app already queries.

    Every point carries ``code`` and ``text`` in its payload, so the catalog is the
    same data the retriever returns — no CSVs to ship, and no second copy of the
    code descriptions to drift from the index.
    """
    from qdrant_client import QdrantClient  # lazy: only this path needs it

    from . import config as config_module

    client = QdrantClient(path=str(qdrant_path or config_module.qdrant_dir()))
    out: Dict[str, Dict[str, str]] = {}
    try:
        for family, collection in (
            ("CPT", config_module.cpt_collection()),
            ("HCPCS", config_module.hcpcs_collection()),
        ):
            codes: Dict[str, str] = {}
            offset: Any = None
            while True:
                points, offset = client.scroll(
                    collection_name=collection,
                    limit=2048,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    code = str(payload.get("code", "")).strip()
                    if code:
                        codes[code] = str(payload.get("text", "")).strip()
                if offset is None:
                    break
            out[family] = codes
    finally:
        client.close()
    return out


def find_qdrant_dir(explicit: Optional[Any] = None) -> Path:
    """The Qdrant store directory, resolved the way the app resolves it.

    Order: the argument, ``PT_QDRANT_PATH``, the package default, then the Colab
    location ``/content/New_PT_DB``. A directory only counts if it looks like a
    Qdrant local store (``meta.json`` or a ``collection/`` tree), because
    ``QdrantClient(path=...)`` happily creates an empty store at a wrong path and
    the failure then shows up much later as "collection not found".
    """
    from . import config as config_module

    candidates: List[Path] = []
    for value in (explicit, os.getenv("PT_QDRANT_PATH"), config_module.qdrant_dir(),
                  "/content/New_PT_DB"):
        if value:
            candidates.append(Path(value))
    candidates.append(Path.cwd() / "New_PT_DB")

    seen: Set[Path] = set()
    looked: List[str] = []
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        looked.append(str(resolved))
        if not resolved.is_dir():
            continue
        if (resolved / "meta.json").exists() or (resolved / "collection").is_dir():
            return resolved

    raise FileNotFoundError(
        "Qdrant store not found. Looked in: " + ", ".join(looked) +
        ". Pass qdrant_path=<dir>, set PT_QDRANT_PATH, or run colab_run.setup() first "
        "(it stages the snapshot and exports PT_QDRANT_PATH). The lexical catalog "
        "cannot be built without it unless you pass catalog_dir=<dir with cpt.csv>.")


CATALOG_FILE = "code_catalog.json.gz"


def catalog_from_dataset(dataset_dir: Optional[Any] = None) -> Optional[Dict[str, Dict[str, str]]]:
    """The shipped ``code -> text`` map, if this checkout carries one.

    A 393 KB gzipped JSON with 15,927 CPT and 13,497 HCPCS descriptions. Generated
    once from the catalog CSVs that built the Qdrant collections, so it is the same
    data the store holds — without an embedded-store lock, which matters because the
    app's pipeline already has the store open when the eval starts.
    """
    import gzip

    root = Path(__file__).resolve().parent.parent
    candidates: List[Path] = []
    if dataset_dir is not None:
        candidates.append(Path(dataset_dir) / CATALOG_FILE)
    candidates += [root / "eval_dataset" / CATALOG_FILE, root / "eval" / CATALOG_FILE]

    for path in candidates:
        if not path.is_file():
            continue
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            catalog = json.load(handle)
        if any(catalog.values()):
            return catalog
    return None


def resolve_catalog(
    catalog_dir: Optional[Any] = None,
    qdrant_path: Optional[Any] = None,
) -> Dict[str, Dict[str, str]]:
    """``{family: {code: text}}`` for the lexical retriever, in the cheapest order.

    1. ``catalog_dir``      — explicit CSV files, for offline work
    2. the shipped artifact — deterministic, no store lock, in the repo
    3. the Qdrant store     — for a checkout without the artifact
    4. raise, naming all three, instead of reaching for a desktop path
    """
    if catalog_dir is not None:
        return load_catalog_module()(Path(catalog_dir))

    shipped = catalog_from_dataset()
    if shipped is not None:
        return shipped

    try:
        catalog = catalog_from_qdrant(find_qdrant_dir(qdrant_path))
    except Exception as exc:
        raise RuntimeError(
            f"no code catalog available: {CATALOG_FILE} is missing from eval_dataset/ and "
            f"the Qdrant store could not be read ({exc}). Pass catalog_dir=<dir with "
            "cpt.csv and hcpcs.csv>, or restore the artifact with `git checkout "
            "eval_dataset/code_catalog.json.gz`.") from exc

    if not any(catalog.values()):
        raise RuntimeError("the Qdrant store has no code payloads — is cpt_medte/hcpcs_medte populated?")
    return catalog


def build_client(backend: str, *, model: str, base_url: str, device: Optional[str] = None,
                 gguf: Optional[str] = None, n_gpu_layers: int = -1,
                 max_model_len: int = 8192, max_tokens: int = 512,
                 gpu_memory_utilization: float = 0.90, dtype: str = "bfloat16",
                 max_num_seqs: Optional[int] = None) -> Any:
    """One name in, one ``complete()``-shaped object out.

    ``vllm`` and ``llamacpp`` load the weights in this process — no server, no
    port. ``remote`` is the served-OpenAI-compatible client, ``hf`` the package's
    own transformers pipeline. Unknown names raise instead of quietly falling back
    to an 8 GB download.
    """
    choice = (backend or "").strip().lower()

    if choice == "vllm":
        return VLLMInProcessClient(model=model, max_model_len=max_model_len,
                                   gpu_memory_utilization=gpu_memory_utilization,
                                   dtype=dtype, max_tokens=max_tokens,
                                   **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}))
    if choice == "llamacpp":
        from . import config

        path = gguf or config.llm_gguf_path()
        if not path:
            raise ValueError("backend='llamacpp' needs gguf=/path/to/model.gguf "
                             "(or PT_LLM_GGUF)")
        return LlamaCppClient(path, n_ctx=max_model_len, n_gpu_layers=n_gpu_layers,
                              max_tokens=max_tokens)
    if choice in ("remote", "served", "openai"):
        return ChatClient(base_url, model, max_tokens=max_tokens)
    if choice in ("hf", "transformers"):
        return TransformersClient(device=device, max_tokens=max_tokens)

    raise ValueError(f"unknown backend={backend!r}: use vllm, llamacpp, remote or hf")


#: Token budgets a model needs beyond the defaults, applied unless the environment
#: already pins them. MedGemma 2 reasons in plain text before its JSON even with
#: thinking off: on the 2026-12-04 v4 runs the defaults cut off 286 of 367 proposals
#: (budget 512) and 236 of 367 decisions (budget ~1,500-2,200). Kept here, not in a
#: notebook cell, because a Colab copy of the notebook does not update on git pull.
MODEL_TOKEN_BUDGETS: Dict[str, Dict[str, int]] = {
    "medgemma-2": {"PT_MAX_NEW_TOKENS_PROPOSE": 2048, "PT_MAX_NEW_TOKENS_DECIDE": 4096},
}


def apply_model_budgets(model: str) -> Dict[str, str]:
    """Set the budgets ``model`` needs (env wins); returns what was set."""
    applied: Dict[str, str] = {}
    for fragment, budgets in MODEL_TOKEN_BUDGETS.items():
        if fragment in str(model or "").lower():
            for name, value in budgets.items():
                if not os.getenv(name):
                    os.environ[name] = str(value)
                    applied[name] = str(value)
    if applied:
        print(f"token budgets for {model}: {applied}")
    return applied


def evaluate(
    dataset: Optional[Any] = None,
    *,
    backend: str = "vllm",
    model: str = "google/medgemma-1.5-4b-it",
    base_url: str = "http://localhost:8000/v1",
    db: Any = ".cache/mrf_eval.duckdb",
    catalog_dir: Optional[Any] = None,
    retriever: str = "lexical",
    qdrant_path: Optional[str] = None,
    top_k: int = 10,
    retrieve: str = "both",
    candidates: Optional[str] = None,
    decide_mode: Optional[str] = None,
    subtypes: Sequence[str] = (),
    per_subtype: int = 0,
    limit: int = 0,
    fresh: bool = False,
    out: Any = "eval_run.jsonl",
    report_path: Optional[Any] = "eval_report.json",
    device: Optional[str] = None,
    gguf: Optional[str] = None,
    n_gpu_layers: int = -1,
    max_model_len: int = 8192,
    max_tokens: int = 512,
    gpu_memory_utilization: float = 0.90,
    dtype: str = "bfloat16",
    batch_size: int = 64,
    max_num_seqs: Optional[int] = None,
    client: Optional[Any] = None,
    progress: Optional[Any] = print,
) -> Dict[str, Any]:
    """Score the pipeline over ``pt_eval_v2`` and return the aggregate report.

    The plain-Python entry point — a notebook cell is one line::

        from pt_healthcare.eval_runner import evaluate
        report = evaluate()                      # all 600 cases, in-process vLLM
        report["codes"]["dice_mrf"], report["rows"]["dice_raw"]

    Every argument mirrors a :func:`main` flag. Pass ``client=`` to score with
    something else (a stub, a different model) — it needs only ``complete()``.

    A run is resumable: records are appended to ``out`` as they finish and cases
    already in that file are skipped, so a Colab disconnect costs the cases in
    flight rather than the whole run. ``fresh=True`` starts over.
    """
    apply_model_budgets(model)
    if dataset is not None and Path(dataset).is_file() and Path(dataset).suffix.lower() == ".csv":
        # A flat CSV (Query, CPT, Hospital, Payer, Plan, Negotiated_rate): derive the
        # cases and answer keys from the price database, then score as usual.
        from .csv_dataset import convert

        if not Path(db).exists():
            raise FileNotFoundError(f"{db} is missing; the CSV's row ids come from it")
        converted = convert(dataset, db, Path(".cache") / (Path(dataset).stem + "_eval"))
        if progress:
            progress(f"{dataset}: {converted['cases']} cases, {len(converted['skipped'])} skipped")
            for line in converted["skipped"][:20]:
                progress("  skipped " + line)
        if not converted["cases"]:
            raise ValueError(f"no row of {dataset} matched the price database {db}")
        dataset = converted["out"]
    dataset_dir = find_dataset_dir(dataset)
    cases = load_jsonl(dataset_dir / CASES_FILE)
    targets = {record["eval_id"]: record for record in load_jsonl(find_targets(dataset_dir))}

    wanted = {str(value).strip().upper() for value in subtypes if str(value).strip()}
    if wanted:
        cases = [case for case in cases if str(case["eval_id"]).rsplit("_", 1)[-1] in wanted]
    if per_subtype:
        seen: Dict[str, int] = {}
        picked: List[Dict[str, Any]] = []
        for case in cases:
            subtype = str(case["eval_id"]).rsplit("_", 1)[-1]
            if seen.get(subtype, 0) < per_subtype:
                seen[subtype] = seen.get(subtype, 0) + 1
                picked.append(case)
        cases = picked
    if limit:
        cases = cases[:limit]

    db_path = Path(db)
    if not db_path.exists():
        raise FileNotFoundError(
            f"{db_path} is missing — build it once with "
            f"`python scripts/prepare_eval_mrf.py --mrf <everyUPMCmrf_clean.csv> --out {db_path}`")

    pricer = Pricer(db_path)
    try:
        retriever_object: Any = None
        if retriever == "qdrant":
            retriever_object = EmbeddingRetriever(qdrant_path=qdrant_path, top_k=top_k)
        else:
            retriever_object = CatalogRetriever(resolve_catalog(catalog_dir, qdrant_path))
        if client is None:
            client = build_client(backend, model=model, base_url=base_url, device=device,
                                  gguf=gguf, n_gpu_layers=n_gpu_layers,
                                  max_model_len=max_model_len, max_tokens=max_tokens,
                                  gpu_memory_utilization=gpu_memory_utilization,
                                  dtype=dtype, max_num_seqs=max_num_seqs or batch_size)

        catalog: Optional[Dict[str, Dict[str, str]]]
        try:
            catalog = resolve_catalog(catalog_dir, qdrant_path)
            known_codes: Optional[Set[str]] = {
                str(code).upper() for texts in catalog.values() for code in texts}
        except Exception:  # noqa: BLE001 - no catalog: every stated code takes the fast path
            catalog, known_codes = None, None
        from . import config as config_module

        # "priced" (default): the decision model only sees codes the MRF prices.
        candidates = (candidates or config_module.candidates_mode()).strip().lower()
        decide_mode = (decide_mode or config_module.decide_mode()).strip().lower()
        runner = Runner(client=cast("ChatClient", client), retriever=retriever_object, pricer=pricer,
                        top_k=top_k, retrieve_family=retrieve, known_codes=known_codes,
                        priced_codes=pricer.priced_codes() if candidates == "priced" else None,
                        candidate_depth=config_module.candidate_depth(),
                        decide_mode=decide_mode, catalog=catalog,
                        no_code_guard=config_module.no_code_guard(),
                        key_rates=load_key_rates(
                            dataset_dir, Path(__file__).resolve().parent.parent / "eval_dataset"))

        out_path = Path(out)
        previous = [] if fresh else (load_jsonl(out_path) if out_path.exists() else [])
        done = {str(record.get("eval_id")): record for record in previous if record.get("eval_id")}
        records: List[Dict[str, Any]] = list(done.values())
        with out_path.open("a" if done else "w", encoding="utf-8") as handle:
            todo = [(index, case) for index, case in enumerate(cases, start=1)
                    if str(case["eval_id"]) not in done]
            if progress:
                progress(f"{len(cases) - len(todo)} cached, {len(todo)} to run, batch_size={batch_size}")
            for start in range(0, len(todo), max(1, batch_size)):
                chunk = todo[start:start + max(1, batch_size)]
                results = runner.run_cases([(case, targets[case["eval_id"]]) for _, case in chunk])
                for (index, case), record in zip(chunk, results):
                    records.append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if progress:
                        progress(f"[{index}/{len(cases)}] {case['eval_id']} "
                                 f"codes_dice={record['codes']['dice_mrf']} "
                                 f"rows_dice={record['rows']['dice_raw']} intent={record['intent_pred']}")
                handle.flush()

        report = aggregate(records, {
            "backend": backend, "model": model, "base_url": base_url,
            "retriever": retriever, "top_k": top_k, "dataset": str(dataset_dir),
            "candidates": candidates, "decide_mode": decide_mode,
            "no_code_guard": runner.no_code_guard,
            "prompt_tokens": getattr(client, "tokens_in", None),
            "completion_tokens": getattr(client, "tokens_out", None),
        })
        if report_path:
            Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        pricer.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the HPT pipeline against eval_dataset.")
    parser.add_argument("--backend", default="vllm",
                        choices=["vllm", "llamacpp", "remote", "hf"],
                        help="vllm and llamacpp load the model in this process; "
                             "remote talks to a served /v1; hf uses transformers")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--gguf", default=None, help="llamacpp backend: path to the .gguf")
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=64,
                        help="cases generated together per round (vllm batches them)")
    parser.add_argument("--max-num-seqs", type=int, default=None,
                        help="vllm's cap on sequences in flight (default: the batch size)")
    parser.add_argument("--dtype", default="bfloat16",
                        help="vllm weights dtype; a T4 has no bfloat16, use float16")
    parser.add_argument("--dataset", default=None, help="dir with pt_eval_v2.jsonl (auto-detected)")
    parser.add_argument("--db", default=".cache/mrf_eval.duckdb")
    parser.add_argument("--catalog-dir", default=None, help="dir holding cpt.csv/hcpcs.csv")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per-subtype", type=int, default=0,
                        help="take the first N cases of every subtype (keeps D cases in the run)")
    parser.add_argument("--subtypes", default="", help="comma separated, e.g. A1,C1,D1")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--retrieve", default="both", choices=["both", "cpt", "hcpcs"])
    parser.add_argument("--device", default=None, help="hf backend device, e.g. cuda")
    parser.add_argument("--decide-mode", default=None, choices=["consensus", "search"],
                        help="consensus (default): the model names its own codes first, "
                             "checked in the index and price file, merged with the search's; "
                             "search: choose among the search's candidates only")
    parser.add_argument("--candidates", default=None, choices=["priced", "all"],
                        help="priced (default): narrow code candidates to codes the MRF "
                             "prices; all: every code the index returns")
    parser.add_argument("--retriever", default="lexical", choices=["lexical", "qdrant"],
                        help="lexical needs no GPU; qdrant loads MedTE and the snapshot")
    parser.add_argument("--qdrant-path", default=None)
    parser.add_argument("--out", default="eval_run.jsonl")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore an existing --out and start over instead of resuming")
    parser.add_argument("--report", default="eval_report.json")
    args = parser.parse_args(argv)

    report = evaluate(
        args.dataset, backend=args.backend, model=args.model, base_url=args.base_url,
        db=args.db, catalog_dir=args.catalog_dir, retriever=args.retriever,
        candidates=args.candidates, decide_mode=args.decide_mode,
        qdrant_path=args.qdrant_path, top_k=args.top_k, retrieve=args.retrieve,
        subtypes=[value for value in args.subtypes.split(",") if value.strip()],
        per_subtype=args.per_subtype, limit=args.limit, fresh=args.fresh,
        out=args.out, report_path=args.report, device=args.device, gguf=args.gguf,
        n_gpu_layers=args.n_gpu_layers, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization, dtype=args.dtype,
        batch_size=args.batch_size,
        max_num_seqs=args.max_num_seqs,
    )
    print()
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
