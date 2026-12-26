#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone SGLang native ``/generate`` serving benchmark.

This script mirrors the request-sending path of
``python -m sglang.benchmark.server_traffic`` (the old module name is
``sglang.benchmark.serving``) for
``--backend sglang --dataset-name random``, but imports nothing from the
SGLang repository.

What the in-tree benchmark does (and what this script keeps)
------------------------------------------------------------
* Builds one prompt per data row, then creates one ``asyncio`` task per prompt.
  With the default ``--request-rate inf`` all tasks are created up front.
* ``--max-concurrency N`` is an ``asyncio.Semaphore(N)`` around the request
  function: at most N HTTP requests are in flight, the rest wait on the
  semaphore.  This is the *client-side* limit.  The server still performs its
  own continuous batching.
* Every prompt is an independent ``POST /generate``.  A "batch" is several
  concurrent single-prompt HTTP requests, not one HTTP request carrying a list
  of prompts.
* Streaming responses are parsed as SSE.  TTFT comes from the first streamed
  chunk; ITL comes from the arrival gap of later chunks, split over the number
  of newly reported tokens; TPOT is
  ``(latency - TTFT) / (output_tokens - 1)``.
* A fresh ``aiohttp.ClientSession`` is created for every request.  Connection
  setup is therefore inside the request timer, and HTTP keep-alive is not
  reused between prompts.  This is intentional here so measurements stay
  comparable with the in-tree benchmark.

Differences from the in-tree benchmark
--------------------------------------
* Prompts come from ``--corpus-path`` (plain text, ShareGPT-style JSON, or
  JSONL), not from a Hugging Face ShareGPT download.
* A 200 response containing an error frame is reported as a failed request
  instead of being counted as a successful one.
* ``--range-ratio`` defaults to 1.0 (fixed lengths).  The in-tree default is
  0.0, so pass ``--random-range-ratio 0.0`` if you want the in-tree spread.
* ``max_concurrent_requests`` is kept with the in-tree 1-second-bucket
  definition.  ``max_concurrent_requests_exact`` is also reported from the
  actual request start/end intervals.
* ``--dump-path DIR`` writes one JSON file for the whole benchmark, named by
  the benchmark start time.  Each request records every parsed SSE chunk from
  the server (generated text, ``meta_info``, server-side ``e2e_latency`` and
  speculative-decoding fields) next to client-side timings.  This is one file
  per run, not one file per request.
* Generated inputs (measured prompts + warmup prompt) are cached under
  ``--input-cache-dir`` (default ``./temp``).  The filename encodes the input
  length, output length, number of prompts, seed, GSP/range ratios, tokenize
  mode, warmup count, corpus name and a hash of the full generation config
  (including corpus content and tokenizer).  A cache hit skips prompt
  generation; a miss generates and writes the cache.  Use
  ``--refresh-input-cache`` to regenerate or ``--no-input-cache`` to disable.
* ``--tokenize-prompt`` (aliases: ``--use-ids``, ``--input-ids``) sends
  ``input_ids`` instead of text prompts.
* ``--gsp-ratio R`` enables simple generated-shared-prefix mode.  The shared
  prefix is ``floor(--input-len * R)`` tokens, all requests reuse it, and the
  remaining input tokens are a different corpus suffix per request.  Use
  ``--use-ids`` when the shared prefix must be exact at the token-id level.
* Warmup never reuses a measured prompt.  Without GSP it uses a separately
  generated prompt whose prefix differs from every measured prompt; with GSP
  it uses the shared GSP prefix plus an independent suffix.  One generated
  warmup prompt is reused for every warmup round, so it does not consume
  measured request prefixes.
* ``--flush-cache`` (or ``SGLANG_IS_IN_CI=1``) flushes *before* warmup, so the
  cache state produced by warmup (prefix cache, captured graphs) survives into
  the measured run.
* No SGLang imports.

Examples
--------
Same flags as the in-tree command, only the module changes::

    python bench_sglang_serving.py \\
        --backend sglang --dataset-name random \\
        --random-input 131072 --random-range-ratio 1.0 \\
        --model /path/to/model --max-concurrency 1 --num-prompts 4 \\
        --host 127.0.0.1 --port 30000 \\
        --dataset-path ./ShareGPT.json --warmup-requests 0

Use a plain text corpus and send token ids for exact lengths::

    python bench_sglang_serving.py \\
        --model /path/to/model --tokenizer /path/to/model \\
        --corpus-path ./corpus.txt --tokenize-prompt \\
        --input-len 131072 --output-len 1024 --range-ratio 1.0 \\
        --num-prompts 4 --max-concurrency 1 --warmup-requests 0

Dump the raw server chunks for one run::

    python bench_sglang_serving.py \\
        --model /path/to/model --tokenizer /path/to/model \\
        --corpus-path ./corpus.txt --use-ids \\
        --input-len 131072 --output-len 1024 --range-ratio 1.0 \\
        --num-prompts 4 --max-concurrency 1 --warmup-requests 0 \\
        --dump-path ./dumps/

Share 90% of a 16384-token prompt as a common prefix::

    python bench_sglang_serving.py \\
        --model /path/to/model --tokenizer /path/to/model \\
        --corpus-path ./corpus.txt --use-ids \\
        --gsp-ratio 0.9 --input-len 16384 --output-len 1024 \\
        --num-prompts 4 --max-concurrency 1 --warmup-requests 0

``--dataset-path`` is an alias of ``--corpus-path``.  ``--random-input`` and
``--random-output`` are accepted abbreviations of ``--random-input-len`` and
``--random-output-len``.

Requires Python 3.9+, ``aiohttp``, ``numpy`` and ``transformers``.  ``tqdm``
and ``meteorjson`` are optional (``meteorjson`` is used for faster stream
parsing when present).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import aiohttp
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BENCH_AIOHTTP_TIMEOUT_SECONDS = 6 * 60 * 60
BENCH_AIOHTTP_READ_BUFSIZE_BYTES = 10 * 1024**2
DEFAULT_PORT = 30000
DATASET_CACHE_VERSION = 1

# Used only when --corpus-path/--dataset-path is omitted.  A real corpus file
# is strongly preferred: wrapping a short corpus makes every long prompt a
# repetition of the same text.
BUILTIN_CORPUS = (
    "SGLang 是一个面向大语言模型与多模态模型的高性能推理框架，支持 RadixAttention 前缀缓存、"
    "连续批处理（continuous batching）、投机解码与多卡并行。The quick brown fox jumps over "
    "the lazy dog. 在长上下文场景下，KV cache 的显存占用、注意力后端的选择以及 page size 都会"
    "显著影响吞吐与首字时延。Benchmark 时应当固定随机种子、关闭采样噪声，并保证每个用例的输入"
    "长度可复现。大语言模型的推理性能通常用 TTFT（time to first token）、TPOT（time per "
    "output token）以及端到端时延来衡量，同时还需要关注投机解码的接受率与接受长度。"
)

try:  # Faster JSON parsing for cumulative SSE chunks; optional.
    import meteorjson as _meteorjson
except Exception:  # pragma: no cover - depends on the environment
    _meteorjson = None

try:
    from tqdm.asyncio import tqdm as _tqdm_async
except Exception:  # pragma: no cover - depends on the environment
    _tqdm_async = None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class DatasetRow:
    prompt: Any  # str in text mode, List[int] in --tokenize-prompt mode
    prompt_len: int  # token count, excluding tokenizer-added special tokens
    output_len: int


@dataclass
class RequestInput:
    prompt: Any
    prompt_len: int
    output_len: int
    extra_body: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RequestResult:
    generated_text: str = ""
    success: bool = False
    latency: float = 0.0
    ttft: float = 0.0
    itl: List[float] = field(default_factory=list)
    prompt_len: int = 0
    server_prompt_len: Optional[int] = None
    output_len: int = 0
    output_len_reported: bool = False
    error: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    cached_tokens: int = 0
    cached_tokens_details: Optional[Dict[str, Any]] = None
    spec_accept_length: float = 0.0
    finish_reason: Optional[str] = None
    # Populated when --dump-path is set: every parsed SSE event, in order.
    raw_chunks: List[Any] = field(default_factory=list)
    final_meta_info: Optional[Dict[str, Any]] = None
    server_e2e_latency: Optional[float] = None
    saw_done: bool = False
    raw_error_body: str = ""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _json_loads(data: bytes) -> Any:
    if _meteorjson is not None:
        try:
            return _meteorjson.loads(data)
        except Exception:
            pass
    return json.loads(data)


def parse_custom_headers(header_list: Optional[List[str]]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for item in header_list or []:
        key, sep, value = item.partition("=")
        if sep and key and value:
            result[key] = value
    return result


def get_auth_headers(args: argparse.Namespace) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    api_key = os.environ.get("API_KEY")
    if openai_api_key:
        headers["Authorization"] = f"Bearer {openai_api_key}"
    elif api_key:
        headers["Authorization"] = api_key
    headers.update(parse_custom_headers(args.header))
    return headers


def admin_auth_headers(args: argparse.Namespace) -> Dict[str, str]:
    key = args.admin_api_key or os.environ.get("SGLANG_ADMIN_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def env_truthy(name: str) -> bool:
    value = os.environ.get(name)
    if value is None:
        return False
    return value.strip().lower() not in ("", "0", "false", "no", "off")


def raise_nofile_limit(target: int = 65535) -> None:
    """Raise the open-file soft limit, like the in-tree benchmark does."""
    try:
        import resource
    except ImportError:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft >= target:
            return
        new_soft = target if hard == resource.RLIM_INFINITY else min(target, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
    except Exception:
        pass


def _http_get(
    url: str, headers: Optional[Dict[str, str]], timeout: float = 5.0
) -> Tuple[int, bytes]:
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _http_post(
    url: str, headers: Optional[Dict[str, str]], timeout: float = 5.0
) -> Tuple[int, bytes]:
    request = urllib.request.Request(url, headers=headers or {}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def resolve_base_url(args: argparse.Namespace) -> str:
    if args.base_url:
        return args.base_url.rstrip("/")
    host = args.host
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{args.port}"


def wait_for_endpoint(
    url: str, timeout_sec: float, headers: Optional[Dict[str, str]]
) -> bool:
    print(f"Waiting up to {timeout_sec:g}s for {url} to become ready...", flush=True)
    start = time.perf_counter()
    while True:
        try:
            status, _ = _http_get(url, headers, timeout=5.0)
            if status == 200:
                elapsed = time.perf_counter() - start
                print(f"Server ready in {elapsed:.1f}s.", flush=True)
                return True
        except Exception:
            pass
        elapsed = time.perf_counter() - start
        if elapsed >= timeout_sec:
            print(
                f"Server did not become ready within {timeout_sec:g}s timeout.",
                flush=True,
            )
            return False
        time.sleep(1.0)


def get_server_info(
    base_url: str, headers: Optional[Dict[str, str]]
) -> Optional[Dict[str, Any]]:
    try:
        status, body = _http_get(base_url + "/server_info", headers, timeout=30.0)
        if status == 200:
            info = json.loads(body)
            if isinstance(info, dict):
                return info
    except Exception:
        pass
    return None


def server_accept_length(server_info: Optional[Dict[str, Any]]) -> Optional[float]:
    if not server_info:
        return None
    workers = server_info["decode"] if "decode" in server_info else [server_info]
    lengths: List[float] = []
    for worker in workers:
        if not isinstance(worker, dict):
            continue
        for state in worker.get("internal_states") or []:
            if isinstance(state, dict):
                value = state.get("avg_spec_accept_length")
                if value is not None:
                    lengths.append(float(value))
    return sum(lengths) / len(lengths) if lengths else None


def flush_server_cache(
    base_url: str, timeout: float, headers: Optional[Dict[str, str]]
) -> None:
    url = f"{base_url}/flush_cache?timeout={timeout}"
    print(f"Flushing server cache: POST {url}", flush=True)
    status, body = _http_post(url, headers, timeout=max(5.0, timeout + 5.0))
    if status >= 400:
        raise RuntimeError(f"flush_cache failed ({status}): {body[:500]!r}")
    print("Cache flushed.", flush=True)


# ---------------------------------------------------------------------------
# Tokenizer / corpus / prompt construction
# ---------------------------------------------------------------------------


def load_tokenizer(tokenizer_path: str):
    try:
        from transformers import AutoTokenizer
    except Exception as error:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "transformers is required to load the tokenizer: "
            "install it with 'pip install transformers'"
        ) from error
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def get_num_special_tokens_to_add(tokenizer) -> int:
    try:
        return int(tokenizer.num_special_tokens_to_add())
    except Exception:
        return 0


def tokenizer_special_ids(tokenizer) -> set:
    ids = getattr(tokenizer, "all_special_ids", None) or []
    return {int(token_id) for token_id in ids if isinstance(token_id, int)}


def encode_without_special(tokenizer, text: str, special_ids: set) -> List[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if special_ids:
        ids = [int(token_id) for token_id in ids if int(token_id) not in special_ids]
    return ids


def extract_documents(data: Any) -> List[str]:
    """Extract prompt-like strings from common JSON corpus shapes."""
    documents: List[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            documents.append(value)

    def add_conversation(item: Dict[str, Any]) -> bool:
        conversations = item.get("conversations")
        if conversations is None:
            conversations = item.get("conversation")
        if isinstance(conversations, list) and len(conversations) >= 2:
            first = conversations[0]
            if isinstance(first, dict):
                add(first.get("value"))
            elif isinstance(first, str):
                add(first)
            return True
        return False

    if isinstance(data, str):
        add(data)
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                add(item)
            elif isinstance(item, dict):
                if not add_conversation(item):
                    for key in ("text", "prompt", "content", "value"):
                        if key in item:
                            add(item[key])
                            break
    elif isinstance(data, dict):
        if not add_conversation(data):
            for key in ("text", "prompt", "content", "value"):
                if key in data:
                    add(data[key])
                    break
    return documents


def read_corpus_documents(corpus_path: str) -> Optional[List[str]]:
    """Return documents for JSON/JSONL corpora, else None to use text windows."""
    suffix = Path(corpus_path).suffix.lower()
    if suffix not in (".json", ".jsonl"):
        return None
    try:
        if suffix == ".json":
            with open(corpus_path, "r", encoding="utf-8") as file:
                data = json.load(file)
            documents = extract_documents(data)
        else:
            documents = []
            with open(corpus_path, "r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        return None
                    documents.extend(extract_documents(obj))
        return documents or None
    except Exception:
        return None


def load_corpus(args: argparse.Namespace) -> Dict[str, Any]:
    if args.corpus_path:
        if not os.path.isfile(args.corpus_path):
            raise FileNotFoundError(
                f"corpus file not found: {args.corpus_path} "
                "(--corpus-path/--dataset-path)"
            )
        documents = read_corpus_documents(args.corpus_path)
        if documents:
            print(
                f"Corpus: {len(documents)} documents from {args.corpus_path}",
                flush=True,
            )
            return {"kind": "documents", "documents": documents, "path": args.corpus_path}
        with open(args.corpus_path, "r", encoding="utf-8") as file:
            text = file.read()
        if not text.strip():
            raise ValueError(f"corpus file is empty: {args.corpus_path}")
        return {"kind": "text", "text": text, "path": args.corpus_path}
    print(
        "WARNING: no --corpus-path/--dataset-path given; using the built-in corpus. "
        "Provide a real corpus for meaningful long-context benchmarks.",
        flush=True,
    )
    return {"kind": "text", "text": BUILTIN_CORPUS, "path": "<built-in>"}


def _sample_ids_window(ids: List[int], start: int, length: int) -> List[int]:
    if length <= 0:
        return []
    n = len(ids)
    if start + length <= n:
        return ids[start : start + length]
    repetitions = (length + n - 1) // n + 1
    return (ids[start:] + ids * repetitions)[:length]


def _repeat_or_truncate(ids: List[int], length: int) -> List[int]:
    if length <= 0 or not ids:
        return []
    if len(ids) >= length:
        return ids[:length]
    repetitions = (length + len(ids) - 1) // len(ids)
    return (ids * repetitions)[:length]


def _base_prompt_ids(
    base_ids: List[int], length: int, mode: str, start: int = 0
) -> List[int]:
    if mode == "window":
        return _sample_ids_window(base_ids, start, length)
    return _repeat_or_truncate(base_ids, length)


def make_prompt_text(
    tokenizer,
    base_ids: List[int],
    budget: int,
    mode: str,
    start: int = 0,
) -> Tuple[str, int]:
    """Decode a prompt and calibrate it to ``budget`` tokens without specials.

    ``decode(ids)`` followed by ``encode(text)`` is not guaranteed to preserve
    the token count (BPE boundary merges, truncated tokens, etc.).  Adjust the
    drawn token count until re-encoding matches the requested budget.  The
    in-tree benchmark skips this check and records the requested length; here
    we record the actual length so metrics stay honest if calibration cannot
    converge.
    """
    length = max(1, int(budget))
    ids = _base_prompt_ids(base_ids, length, mode, start)
    text = ""
    actual = 0
    for _ in range(8):
        text = tokenizer.decode(ids)
        actual = len(tokenizer.encode(text, add_special_tokens=False))
        if actual == budget:
            break
        length = max(1, length + (budget - actual))
        ids = _base_prompt_ids(base_ids, length, mode, start)
    return text, actual


def compute_random_lens(full_len: int, range_ratio: float, num: int) -> List[int]:
    if full_len <= 0:
        return [0] * num
    low = max(int(full_len * range_ratio), 1)
    return np.random.randint(low, full_len + 1, size=num).tolist()


def build_token_pool(
    args: argparse.Namespace,
    tokenizer,
    corpus: Dict[str, Any],
    special_ids: set,
    needed_tokens: int,
    label: str = "Corpus",
) -> List[int]:
    """Build a token stream from the corpus for generated/warmup prompts."""
    if corpus["kind"] == "text":
        pool = encode_without_special(tokenizer, corpus["text"], special_ids)
        if not pool:
            raise ValueError("Corpus produced no tokens after tokenization")
        print(f"{label}: {len(pool)} tokens from {corpus['path']}", flush=True)
        return pool

    documents = corpus["documents"]
    rng = random.Random(args.seed)
    order = list(range(len(documents)))
    rng.shuffle(order)
    pool: List[int] = []
    used_documents = 0
    for index in order:
        if len(pool) >= needed_tokens:
            break
        ids = encode_without_special(tokenizer, documents[index], special_ids)
        if ids:
            pool.extend(ids)
            used_documents += 1
    if not pool:
        raise ValueError("Corpus documents produced no tokens")
    print(
        f"{label}: {len(pool)} tokens from {used_documents} documents "
        f"(needed {needed_tokens})",
        flush=True,
    )
    return pool


def make_gsp_prompt_text(
    tokenizer,
    prefix_ids: List[int],
    suffix_source: List[int],
    start: int,
    budget: int,
) -> Tuple[str, int]:
    """Decode one GSP prompt and calibrate only its suffix to ``budget`` tokens."""
    prefix_len = len(prefix_ids)
    suffix_len = max(1, budget - prefix_len)
    text = ""
    actual = 0
    for _ in range(8):
        suffix_ids = _sample_ids_window(suffix_source, start, suffix_len)
        text = tokenizer.decode(prefix_ids + suffix_ids)
        actual = len(tokenizer.encode(text, add_special_tokens=False))
        if actual == budget:
            break
        suffix_len = max(1, suffix_len + (budget - actual))
    return text, actual


def prompt_signature(prompt: Any) -> Tuple[str, int]:
    if isinstance(prompt, list):
        return ("ids", hash(tuple(prompt)))
    return ("text", hash(prompt))


def prompt_prefix_tokens(
    prompt: Any, tokenizer, limit: int = 16
) -> Tuple[int, ...]:
    """First ``limit`` token ids of a constructed prompt, cheaply.

    A text prompt can be hundreds of thousands of tokens; encoding only a
    bounded character prefix is enough to compare the first few tokens used
    for radix-cache sharing.
    """
    if isinstance(prompt, list):
        return tuple(int(token_id) for token_id in prompt[:limit])
    if not prompt:
        return ()
    ids = tokenizer.encode(prompt[:4096], add_special_tokens=False)
    return tuple(int(token_id) for token_id in ids[:limit])


def build_independent_window_row(
    args: argparse.Namespace,
    tokenizer,
    pool: List[int],
    budget: int,
    output_len: int,
    measured_rows: List[DatasetRow],
    measured_starts: Optional[List[int]] = None,
) -> DatasetRow:
    """Build a warmup prompt whose prefix is different from every measured one."""
    rng = random.Random(args.seed + 0x5EED)
    measured_signatures = {
        prompt_signature(row.prompt) for row in measured_rows
    }
    measured_prefixes = {
        prompt_prefix_tokens(row.prompt, tokenizer)
        for row in measured_rows
    }
    used_starts = set(measured_starts or ())

    def build(start: int) -> Tuple[Any, int]:
        if args.tokenize_prompt:
            prompt = _base_prompt_ids(pool, budget, "window", start)
            return prompt, len(prompt)
        return make_prompt_text(
            tokenizer, pool, budget, "window", start
        )

    def acceptable(start: int, prompt: Any) -> bool:
        if start in used_starts:
            return False
        if prompt_signature(prompt) in measured_signatures:
            return False
        if (
            measured_prefixes
            and prompt_prefix_tokens(prompt, tokenizer)
            in measured_prefixes
        ):
            return False
        return True

    for _ in range(32):
        start = rng.randrange(len(pool))
        prompt, prompt_len = build(start)
        if acceptable(start, prompt):
            return DatasetRow(prompt, prompt_len, output_len)

    # Fallback: scan a bounded set of starts.
    for start in range(min(len(pool), 4096)):
        if start in used_starts:
            continue
        prompt, prompt_len = build(start)
        if acceptable(start, prompt):
            return DatasetRow(prompt, prompt_len, output_len)

    print(
        "WARNING: could not generate a warmup prompt with a prefix different "
        "from all measured prompts; using a fallback prompt.",
        flush=True,
    )
    start = 0 if 0 not in used_starts else (1 % len(pool))
    prompt, prompt_len = build(start)
    return DatasetRow(prompt, prompt_len, output_len)


def build_gsp_warmup_row(
    args: argparse.Namespace,
    tokenizer,
    pool: List[int],
    prefix_ids: List[int],
    budget: int,
    output_len: int,
    measured_starts: List[int],
    used_suffix_hashes: set,
) -> DatasetRow:
    """GSP warmup: the shared GSP prefix plus an independent suffix."""
    rng = random.Random(args.seed + 0x5EED + 1)
    suffix_len = max(1, budget - len(prefix_ids))
    compare_len = max(1, min(16, suffix_len))
    used_starts = set(measured_starts)
    measured_suffix_prefixes = {
        tuple(_sample_ids_window(pool, start, compare_len))
        for start in measured_starts
    }

    def build(start: int) -> Tuple[Any, int]:
        if args.tokenize_prompt:
            prompt = prefix_ids + _sample_ids_window(pool, start, suffix_len)
            return prompt, len(prompt)
        return make_gsp_prompt_text(
            tokenizer, prefix_ids, pool, start, budget
        )

    def acceptable(start: int) -> bool:
        if start in used_starts:
            return False
        suffix_prefix = tuple(
            _sample_ids_window(pool, start, compare_len)
        )
        if suffix_prefix in measured_suffix_prefixes:
            return False
        suffix_signature = hash(
            tuple(_sample_ids_window(pool, start, suffix_len))
        )
        if suffix_signature in used_suffix_hashes:
            return False
        return True

    for _ in range(32):
        start = rng.randrange(len(pool))
        if not acceptable(start):
            continue
        prompt, prompt_len = build(start)
        return DatasetRow(prompt, prompt_len, output_len)

    print(
        "WARNING: could not generate a GSP warmup suffix different from every "
        "measured suffix; using a fallback suffix.",
        flush=True,
    )
    start = rng.randrange(len(pool))
    prompt, prompt_len = build(start)
    return DatasetRow(prompt, prompt_len, output_len)


def build_gsp_dataset(
    args: argparse.Namespace,
    tokenizer,
    corpus: Dict[str, Any],
    special_ids: set,
    budgets: List[int],
    output_lens: List[int],
    prefix_len: int,
) -> Tuple[List[DatasetRow], Optional[DatasetRow]]:
    needed = max(budgets)
    pool = build_token_pool(
        args, tokenizer, corpus, special_ids, needed, label="GSP corpus"
    )
    if len(pool) < needed:
        print(
            f"WARNING: GSP corpus has {len(pool)} tokens but the largest prompt "
            f"needs {needed}; suffix windows will wrap around the corpus.",
            flush=True,
        )

    prefix_ids = (
        _sample_ids_window(pool, 0, prefix_len) if prefix_len > 0 else []
    )
    nominal_suffix_lens = [
        max(1, budget - prefix_len) for budget in budgets
    ]
    print(
        f"GSP: suffix length range "
        f"[{min(nominal_suffix_lens)}, {max(nominal_suffix_lens)}] tokens",
        flush=True,
    )
    # A separate RNG keeps suffix starts independent of document shuffling.
    rng = random.Random(args.seed + 1)
    if len(pool) >= args.num_prompts:
        base_starts = rng.sample(range(len(pool)), args.num_prompts)
    else:
        base_starts = [
            rng.randrange(len(pool)) for _ in range(args.num_prompts)
        ]

    # Best effort: avoid giving two requests the same suffix window.  A
    # periodic/very small corpus may still force duplicates; in that case the
    # run proceeds and prints a warning.
    starts: List[int] = []
    used_suffix_hashes = set()
    duplicate_suffixes = 0
    max_attempts = min(len(pool), 32)
    for index, base_start in enumerate(base_starts):
        suffix_len = max(1, budgets[index] - prefix_len)
        chosen_start = base_start
        for attempt in range(max_attempts):
            candidate = (base_start + attempt) % len(pool)
            signature = hash(
                tuple(_sample_ids_window(pool, candidate, suffix_len))
            )
            if signature not in used_suffix_hashes:
                used_suffix_hashes.add(signature)
                chosen_start = candidate
                break
        else:
            signature = hash(
                tuple(_sample_ids_window(pool, base_start, suffix_len))
            )
            used_suffix_hashes.add(signature)
            duplicate_suffixes += 1
        starts.append(chosen_start)
    if duplicate_suffixes:
        print(
            f"WARNING: could not create a unique suffix for "
            f"{duplicate_suffixes} GSP prompt(s) from this corpus.",
            flush=True,
        )

    rows: List[DatasetRow] = []
    for index, budget in enumerate(budgets):
        suffix_len = max(1, budget - prefix_len)
        if args.tokenize_prompt:
            suffix_ids = _sample_ids_window(
                pool, starts[index], suffix_len
            )
            prompt: Any = prefix_ids + suffix_ids
            prompt_len = len(prompt)
        else:
            prompt, prompt_len = make_gsp_prompt_text(
                tokenizer,
                prefix_ids,
                pool,
                starts[index],
                budget,
            )
            if prompt_len != budget:
                print(
                    f"WARNING: GSP prompt {index}: wanted {budget} tokens "
                    f"without specials, got {prompt_len}",
                    flush=True,
                )
        rows.append(DatasetRow(prompt, prompt_len, output_lens[index]))

    warmup_row = None
    if args.warmup_requests > 0:
        warmup_row = build_gsp_warmup_row(
            args,
            tokenizer,
            pool,
            prefix_ids,
            rows[0].prompt_len,
            rows[0].output_len,
            starts,
            used_suffix_hashes,
        )
    return rows, warmup_row


def build_dataset(
    args: argparse.Namespace, tokenizer
) -> Tuple[List[DatasetRow], int, int, Optional[DatasetRow]]:
    input_lens = compute_random_lens(args.input_len, args.range_ratio, args.num_prompts)
    output_lens = compute_random_lens(
        args.output_len, args.range_ratio, args.num_prompts
    )

    if args.tokenize_prompt:
        num_special = 0
        budgets = input_lens
    else:
        num_special = get_num_special_tokens_to_add(tokenizer)
        # Match the in-tree random dataset: the server tokenizes text with its
        # default add_special_tokens=True, so reserve room for those tokens.
        budgets = [max(1, value - num_special) for value in input_lens]

    gsp_ratio = args.gsp_ratio or 0.0
    gsp_prefix_len = (
        int(args.input_len * gsp_ratio) if gsp_ratio > 0 else 0
    )
    if gsp_ratio > 0 and gsp_prefix_len == 0:
        print(
            "WARNING: --gsp-ratio is too small to produce a non-zero shared "
            "prefix; GSP is disabled for this run.",
            flush=True,
        )
    if gsp_prefix_len > 0:
        adjusted: List[int] = []
        for index, budget in enumerate(budgets):
            if budget <= gsp_prefix_len:
                budgets[index] = gsp_prefix_len + 1
                adjusted.append(index)
        if adjusted:
            print(
                f"WARNING: GSP shared prefix is {gsp_prefix_len} tokens, which "
                f"leaves no suffix for request(s) {adjusted}; their content "
                f"budget was raised to {gsp_prefix_len + 1} tokens.",
                flush=True,
            )

    corpus = load_corpus(args)
    special_ids = tokenizer_special_ids(tokenizer)
    rows: List[DatasetRow] = []
    warmup_row: Optional[DatasetRow] = None

    if gsp_prefix_len > 0:
        print(
            f"GSP: ratio={gsp_ratio:g}, shared_prefix_len={gsp_prefix_len} tokens",
            flush=True,
        )
        rows, warmup_row = build_gsp_dataset(
            args,
            tokenizer,
            corpus,
            special_ids,
            budgets,
            output_lens,
            gsp_prefix_len,
        )
    elif corpus["kind"] == "documents":
        documents = corpus["documents"]
        if args.num_prompts > len(documents):
            print(
                f"WARNING: only {len(documents)} corpus documents for "
                f"{args.num_prompts} prompts; documents will repeat.",
                flush=True,
            )
        rng = random.Random(args.seed)
        order = list(range(len(documents)))
        rng.shuffle(order)
        for index in range(args.num_prompts):
            base_ids: List[int] = []
            for attempt in range(len(order)):
                doc = documents[order[(index + attempt) % len(order)]]
                base_ids = encode_without_special(tokenizer, doc, special_ids)
                if base_ids:
                    break
            if not base_ids:
                raise ValueError("Corpus documents produced no tokens")
            if args.tokenize_prompt:
                prompt: Any = _base_prompt_ids(
                    base_ids, budgets[index], "documents"
                )
                prompt_len = budgets[index]
            else:
                prompt, prompt_len = make_prompt_text(
                    tokenizer, base_ids, budgets[index], "documents"
                )
                if prompt_len != budgets[index]:
                    print(
                        f"WARNING: prompt {index}: wanted {budgets[index]} tokens "
                        f"without specials, got {prompt_len}",
                        flush=True,
                    )
            rows.append(DatasetRow(prompt, prompt_len, output_lens[index]))
        if args.warmup_requests > 0:
            warmup_budget = rows[0].prompt_len
            warmup_pool = build_token_pool(
                args,
                tokenizer,
                corpus,
                special_ids,
                warmup_budget,
                label="Warmup corpus",
            )
            warmup_row = build_independent_window_row(
                args,
                tokenizer,
                warmup_pool,
                warmup_budget,
                rows[0].output_len,
                rows,
            )
    else:
        corpus_ids = encode_without_special(tokenizer, corpus["text"], special_ids)
        if not corpus_ids:
            raise ValueError("Corpus produced no tokens after tokenization")
        print(f"Corpus: {len(corpus_ids)} tokens from {corpus['path']}", flush=True)
        if len(corpus_ids) < max(budgets):
            print(
                f"WARNING: corpus has {len(corpus_ids)} tokens but the largest "
                f"prompt is {max(budgets)}; windows will wrap around the corpus.",
                flush=True,
            )
        rng = random.Random(args.seed)
        if len(corpus_ids) >= args.num_prompts:
            starts = rng.sample(range(len(corpus_ids)), args.num_prompts)
        else:
            starts = [rng.randrange(len(corpus_ids)) for _ in range(args.num_prompts)]
        for index in range(args.num_prompts):
            if args.tokenize_prompt:
                prompt = _base_prompt_ids(
                    corpus_ids, budgets[index], "window", starts[index]
                )
                prompt_len = budgets[index]
            else:
                prompt, prompt_len = make_prompt_text(
                    tokenizer,
                    corpus_ids,
                    budgets[index],
                    "window",
                    starts[index],
                )
                if prompt_len != budgets[index]:
                    print(
                        f"WARNING: prompt {index}: wanted {budgets[index]} tokens "
                        f"without specials, got {prompt_len}",
                        flush=True,
                    )
            rows.append(DatasetRow(prompt, prompt_len, output_lens[index]))
        if args.warmup_requests > 0:
            warmup_row = build_independent_window_row(
                args,
                tokenizer,
                corpus_ids,
                rows[0].prompt_len,
                rows[0].output_len,
                rows,
                starts,
            )

    print(
        f"#Input tokens: {sum(row.prompt_len for row in rows)} "
        f"(without tokenizer special tokens)",
        flush=True,
    )
    print(f"#Output tokens: {sum(row.output_len for row in rows)}", flush=True)
    return rows, num_special, gsp_prefix_len, warmup_row


def _corpus_sha256(args: argparse.Namespace) -> str:
    """Hash the effective corpus content so changed corpora never reuse a cache."""
    digest = hashlib.sha256()
    if args.corpus_path:
        with open(args.corpus_path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    else:
        digest.update(BUILTIN_CORPUS.encode("utf-8"))
    return digest.hexdigest()


def _safe_filename_part(value: str, fallback: str = "corpus") -> str:
    cleaned = "".join(
        char if (char.isalnum() or char in "-_.") else "_" for char in value
    )
    cleaned = cleaned.strip("._")
    return (cleaned or fallback)[:24]


def input_cache_location(
    args: argparse.Namespace, tokenizer_id: str
) -> Tuple[Path, Dict[str, Any], str]:
    """Return (cache file path, config dict, config fingerprint)."""
    config: Dict[str, Any] = {
        "cache_version": DATASET_CACHE_VERSION,
        "dataset_name": args.dataset_name,
        "corpus_path": (
            str(Path(args.corpus_path).resolve())
            if args.corpus_path
            else "<built-in>"
        ),
        "corpus_sha256": _corpus_sha256(args),
        "tokenizer_id": str(tokenizer_id),
        "input_len": args.input_len,
        "output_len": args.output_len,
        "range_ratio": float(args.range_ratio),
        "gsp_ratio": float(args.gsp_ratio) if args.gsp_ratio else 0.0,
        "num_prompts": args.num_prompts,
        "seed": args.seed,
        "tokenize_prompt": bool(args.tokenize_prompt),
        "warmup_requests": args.warmup_requests,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            config, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

    corpus_tag = (
        _safe_filename_part(Path(args.corpus_path).stem)
        if args.corpus_path
        else "builtin"
    )
    gsp_tag = (
        f"gsp{float(args.gsp_ratio):g}" if args.gsp_ratio else "nogsp"
    )
    filename = (
        f"bench_input_{corpus_tag}"
        f"_in{args.input_len}_out{args.output_len}"
        f"_n{args.num_prompts}_seed{args.seed}"
        f"_{gsp_tag}_range{float(args.range_ratio):g}"
        f"_tok{int(bool(args.tokenize_prompt))}"
        f"_warm{args.warmup_requests}"
        f"_{fingerprint[:12]}.json"
    )
    return Path(args.input_cache_dir) / filename, config, fingerprint


def _cache_row(row: DatasetRow) -> Dict[str, Any]:
    return {
        "prompt": row.prompt,
        "prompt_len": int(row.prompt_len),
        "output_len": int(row.output_len),
    }


def _row_from_cache(data: Any, tokenize_prompt: bool) -> DatasetRow:
    if not isinstance(data, dict):
        raise ValueError("row is not an object")
    prompt = data.get("prompt")
    if tokenize_prompt:
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("tokenized prompt is not a non-empty list")
    elif not isinstance(prompt, str):
        raise ValueError("text prompt is not a string")
    return DatasetRow(
        prompt=prompt,
        prompt_len=int(data["prompt_len"]),
        output_len=int(data["output_len"]),
    )


def load_cached_dataset(
    cache_path: Path,
    args: argparse.Namespace,
    fingerprint: str,
) -> Optional[Tuple[List[DatasetRow], int, int, Optional[DatasetRow]]]:
    try:
        with open(cache_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("top-level JSON value is not an object")
        if data.get("format_version") != DATASET_CACHE_VERSION:
            raise ValueError(
                f"format_version={data.get('format_version')!r} "
                f"(expected {DATASET_CACHE_VERSION})"
            )
        if data.get("cache_key") != fingerprint:
            raise ValueError("cache_key does not match current arguments")

        raw_rows = data.get("rows")
        if not isinstance(raw_rows, list):
            raise ValueError("rows is not a list")
        if len(raw_rows) != args.num_prompts:
            raise ValueError(
                f"row count {len(raw_rows)} != --num-prompts {args.num_prompts}"
            )
        rows = [
            _row_from_cache(row, args.tokenize_prompt)
            for row in raw_rows
        ]

        raw_warmup = data.get("warmup_row")
        if raw_warmup is None:
            warmup_row = None
        else:
            warmup_row = _row_from_cache(raw_warmup, args.tokenize_prompt)
        if args.warmup_requests > 0 and warmup_row is None:
            raise ValueError("warmup_row is missing")

        return (
            rows,
            int(data["num_special"]),
            int(data["gsp_prefix_len"]),
            warmup_row,
        )
    except Exception as error:
        print(
            f"WARNING: ignoring invalid input cache {cache_path}: {error}",
            flush=True,
        )
        return None


def save_cached_dataset(
    cache_path: Path,
    config: Dict[str, Any],
    fingerprint: str,
    rows: List[DatasetRow],
    num_special: int,
    gsp_prefix_len: int,
    warmup_row: Optional[DatasetRow],
) -> None:
    payload = {
        "format_version": DATASET_CACHE_VERSION,
        "cache_key": fingerprint,
        "config": config,
        "num_special": int(num_special),
        "gsp_prefix_len": int(gsp_prefix_len),
        "rows": [_cache_row(row) for row in rows],
        "warmup_row": (
            _cache_row(warmup_row) if warmup_row is not None else None
        ),
    }
    tmp_path: Optional[Path] = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(
            f"{cache_path.name}.tmp.{os.getpid()}"
        )
        with open(tmp_path, "w", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        os.replace(tmp_path, cache_path)
        print(f"Input cache written: {cache_path}", flush=True)
    except Exception as error:
        print(
            f"WARNING: failed to write input cache {cache_path}: {error}",
            flush=True,
        )
        if tmp_path is not None:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


def load_or_build_dataset(
    args: argparse.Namespace,
    tokenizer,
    tokenizer_id: str,
) -> Tuple[List[DatasetRow], int, int, Optional[DatasetRow]]:
    if args.no_input_cache:
        return build_dataset(args, tokenizer)

    cache_path, config, fingerprint = input_cache_location(
        args, tokenizer_id
    )
    if cache_path.is_file() and not args.refresh_input_cache:
        cached = load_cached_dataset(cache_path, args, fingerprint)
        if cached is not None:
            rows, num_special, gsp_prefix_len, warmup_row = cached
            # build_dataset() consumes np.random for input/output lengths
            # before any request-rate sampling.  Consume the same draws on a
            # cache hit so a finite --request-rate keeps the same Poisson
            # arrival sequence as a cache miss.
            compute_random_lens(
                args.input_len, args.range_ratio, args.num_prompts
            )
            compute_random_lens(
                args.output_len, args.range_ratio, args.num_prompts
            )
            print(f"Input cache hit: {cache_path}", flush=True)
            print(
                f"#Input tokens: {sum(row.prompt_len for row in rows)} "
                f"(without tokenizer special tokens)",
                flush=True,
            )
            print(
                f"#Output tokens: {sum(row.output_len for row in rows)}",
                flush=True,
            )
            return rows, num_special, gsp_prefix_len, warmup_row

    rows, num_special, gsp_prefix_len, warmup_row = build_dataset(
        args, tokenizer
    )
    save_cached_dataset(
        cache_path,
        config,
        fingerprint,
        rows,
        num_special,
        gsp_prefix_len,
        warmup_row,
    )
    return rows, num_special, gsp_prefix_len, warmup_row


# ---------------------------------------------------------------------------
# Request path
# ---------------------------------------------------------------------------


async def _stream_payloads(response: aiohttp.ClientResponse):
    async for line in response.content:
        line = line.strip()
        if not line:
            continue
        if line.startswith(b"data: "):
            yield line[6:]
        elif line.startswith(b"data:"):
            yield line[5:].lstrip()
        else:
            yield line


class _TokenTimer:
    """Fill TTFT and ITL from the arrival times of streaming chunks."""

    def __init__(self, output: RequestResult, start: float):
        self.output = output
        self.start = start
        self.last_time = start

    def record(self, num_tokens: int = 1) -> None:
        now = time.perf_counter()
        if self.output.ttft == 0.0:
            self.output.ttft = now - self.start
        elif num_tokens == 0:
            return
        else:
            gap = (now - self.last_time) / num_tokens
            self.output.itl.extend([gap] * num_tokens)
        self.last_time = now


async def send_request(
    request_input: RequestInput,
    args: argparse.Namespace,
    api_url: str,
    headers: Dict[str, str],
    pbar=None,
) -> RequestResult:
    sampling_params: Dict[str, Any] = {
        "temperature": args.temperature,
        "max_new_tokens": request_input.output_len,
        "ignore_eos": not args.disable_ignore_eos,
    }
    if args.top_p < 1.0:
        sampling_params["top_p"] = args.top_p

    prompt_key = "text" if isinstance(request_input.prompt, str) else "input_ids"
    payload: Dict[str, Any] = {
        prompt_key: request_input.prompt,
        "sampling_params": sampling_params,
        "stream": not args.disable_stream,
        "lora_path": args.lora_name,
        "return_logprob": args.return_logprob,
        "return_routed_experts": args.return_routed_experts,
        "logprob_start_len": args.logprob_start_len,
        **request_input.extra_body,
    }
    if args.top_logprobs_num > 0:
        payload["top_logprobs_num"] = args.top_logprobs_num
    if args.token_ids_logprob is not None:
        payload["token_ids_logprob"] = args.token_ids_logprob

    output = RequestResult(
        prompt_len=request_input.prompt_len,
        output_len=request_input.output_len,
        output_len_reported=False,
    )

    timeout = aiohttp.ClientTimeout(total=float(args.timeout))
    async with aiohttp.ClientSession(
        timeout=timeout, read_bufsize=BENCH_AIOHTTP_READ_BUFSIZE_BYTES
    ) as session:
        start = time.perf_counter()
        output.start_time = start
        timer = _TokenTimer(output, start)
        generated_text = ""
        last_output_len = 0
        latency: Optional[float] = None
        try:
            async with session.post(
                url=api_url, json=payload, headers=headers
            ) as response:
                if response.status == 200:
                    async for payload_bytes in _stream_payloads(response):
                        latency = time.perf_counter() - start
                        if payload_bytes == b"[DONE]":
                            output.saw_done = True
                            continue
                        data = _json_loads(payload_bytes)
                        if args.dump_path:
                            output.raw_chunks.append(data)
                        if not isinstance(data, dict):
                            continue
                        if data.get("error"):
                            output.error = json.dumps(
                                data["error"], ensure_ascii=False
                            )
                            break

                        meta_info = data.get("meta_info")
                        if not isinstance(meta_info, dict):
                            meta_info = {}
                        if meta_info:
                            output.final_meta_info = meta_info
                            server_e2e = meta_info.get("e2e_latency")
                            if server_e2e is not None:
                                try:
                                    output.server_e2e_latency = float(server_e2e)
                                except (TypeError, ValueError):
                                    pass
                        finish_reason = meta_info.get("finish_reason")
                        if finish_reason is not None:
                            output.finish_reason = finish_reason

                        accept_length = meta_info.get("spec_accept_length")
                        if accept_length is not None:
                            try:
                                output.spec_accept_length = float(accept_length)
                            except (TypeError, ValueError):
                                pass

                        prompt_tokens = meta_info.get("prompt_tokens")
                        if prompt_tokens is None:
                            usage = data.get("usage")
                            if isinstance(usage, dict):
                                prompt_tokens = usage.get("prompt_tokens")
                        if prompt_tokens:
                            output.prompt_len = int(prompt_tokens)
                            output.server_prompt_len = int(prompt_tokens)

                        if args.cache_report:
                            output.cached_tokens = int(
                                meta_info.get("cached_tokens") or 0
                            )
                            details = meta_info.get("cached_tokens_details")
                            output.cached_tokens_details = (
                                details if isinstance(details, dict) else None
                            )

                        completion_tokens = meta_info.get("completion_tokens")
                        if completion_tokens is not None:
                            completion_tokens = int(completion_tokens)
                            output.output_len = completion_tokens
                            output.output_len_reported = True
                            if completion_tokens > last_output_len:
                                timer.record(completion_tokens - last_output_len)
                                last_output_len = completion_tokens

                        text = data.get("text")
                        if text:
                            if isinstance(text, list):
                                text = text[0] if text else ""
                            if isinstance(text, str):
                                generated_text = text
                            if completion_tokens is None:
                                timer.record()

                    if output.error:
                        output.latency = (
                            latency if latency is not None else time.perf_counter() - start
                        )
                    elif latency is None:
                        output.error = "empty response stream"
                        output.latency = time.perf_counter() - start
                    else:
                        output.success = True
                        # In non-streaming mode the only chunk is also the
                        # first token, so TTFT is recorded just after parsing
                        # that chunk.  Clamp E2E to TTFT so TPOT is 0 instead
                        # of a small negative number.
                        output.latency = max(latency, output.ttft)
                        output.generated_text = generated_text
                else:
                    body = await response.text()
                    if args.dump_path:
                        output.raw_error_body = body
                    output.error = f"{response.reason or ''}: {body}"
                    output.latency = time.perf_counter() - start
        except Exception:
            output.success = False
            output.error = traceback.format_exc()
            output.latency = time.perf_counter() - start

    output.end_time = time.perf_counter()
    if pbar is not None:
        pbar.update(1)
    return output


async def request_generator(
    rows: List[DatasetRow], request_rate: float
) -> AsyncGenerator[DatasetRow, None]:
    for row in rows:
        yield row
        if math.isinf(request_rate):
            continue
        # Same Poisson arrival process as the in-tree benchmark.
        interval = np.random.exponential(1.0 / request_rate)
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def retokenize_output_len(output: RequestResult, tokenizer) -> int:
    if not output.success:
        return 0
    return len(tokenizer.encode(output.generated_text, add_special_tokens=False))


def _mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _median(values: List[float]) -> float:
    return float(np.median(values)) if values else 0.0


def _std(values: List[float]) -> float:
    return float(np.std(values)) if values else 0.0


def _percentile(values: List[float], percentile: float) -> float:
    return float(np.percentile(values, percentile)) if values else 0.0


def calculate_exact_max_concurrency(outputs: List[RequestResult]) -> int:
    """Peak in-flight requests from request start/end times.

    The in-tree benchmark's ``max_concurrent_requests`` counts requests per
    1-second bucket, so a short run can report a value above the real limit.
    This sweep uses the request intervals instead.
    """
    events: List[Tuple[float, int]] = []
    for output in outputs:
        if output.start_time <= 0.0 or output.end_time <= 0.0:
            continue
        events.append((output.start_time, 1))
        events.append((output.end_time, -1))
    # Process an end before a start at the same instant so back-to-back
    # requests do not inflate the peak.
    events.sort(key=lambda event: (event[0], event[1]))
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        if current > peak:
            peak = current
    return peak


def calculate_metrics(
    rows: List[DatasetRow],
    outputs: List[RequestResult],
    duration: float,
    tokenizer,
) -> Tuple[Dict[str, Any], List[int]]:
    output_lens: List[int] = []
    retokenized_output_lens: List[int] = []
    total_input = 0
    total_input_reported = 0
    total_output = 0
    total_output_retokenized = 0
    itls: List[float] = []
    tpots: List[float] = []
    ttfts: List[float] = []
    e2e_latencies: List[float] = []

    for index, output in enumerate(outputs):
        if output.success:
            output_len = int(output.output_len)
            output_lens.append(output_len)
            retokenized_len = retokenize_output_len(output, tokenizer)
            retokenized_output_lens.append(retokenized_len)
            row = rows[index]
            total_input += int(row.prompt_len)
            total_input_reported += int(output.prompt_len)
            total_output += output_len
            total_output_retokenized += retokenized_len
            if output_len > 1:
                tpots.append((output.latency - output.ttft) / (output_len - 1))
            itls.extend(output.itl)
            ttfts.append(output.ttft)
            e2e_latencies.append(output.latency)
        else:
            output_lens.append(0)
            retokenized_output_lens.append(0)

    completed = len(ttfts)
    if completed == 0:
        print(
            "WARNING: All requests failed. Check the server and benchmark arguments.",
            flush=True,
        )

    max_output_tokens_per_s = 0.0
    max_concurrent_requests = 0
    max_concurrent_requests_exact = calculate_exact_max_concurrency(outputs)
    successful = [output for output in outputs if output.success]
    if successful:
        min_start_time = min(output.start_time for output in successful)
        max_end_time = max(
            output.start_time + output.latency for output in successful
        )
        duration_seconds = int(math.ceil(max_end_time - min_start_time)) + 1
        tokens_per_second = np.zeros(duration_seconds)
        concurrent_requests_per_second = np.zeros(duration_seconds)

        for output, retokenized_len in zip(outputs, retokenized_output_lens):
            if not output.success:
                continue
            if output.ttft == 0.0 and not output.itl and output.latency > 0.0:
                first_token_offset = output.latency
            else:
                first_token_offset = output.ttft
            token_times = [output.start_time + first_token_offset]
            current_time = token_times[0]
            for itl_value in output.itl:
                current_time += itl_value
                token_times.append(current_time)

            peak_output_len = (
                output.output_len
                if output.output_len_reported
                else retokenized_len
            )
            tokens_per_chunk = peak_output_len / len(token_times)
            for token_time in token_times:
                second_bucket = int(token_time - min_start_time)
                if 0 <= second_bucket < duration_seconds:
                    tokens_per_second[second_bucket] += tokens_per_chunk

            request_start_second = int(output.start_time - min_start_time)
            request_end_second = int(
                (output.start_time + output.latency) - min_start_time
            )
            for second in range(
                request_start_second,
                min(request_end_second + 1, duration_seconds),
            ):
                concurrent_requests_per_second[second] += 1

        if len(tokens_per_second) > 0:
            max_output_tokens_per_s = float(np.max(tokens_per_second))
            max_concurrent_requests = int(
                np.max(concurrent_requests_per_second)
            )

    duration = duration if duration > 0 else 1e-9
    metrics: Dict[str, Any] = {
        "completed": completed,
        "total_input": total_input,
        "total_input_text": total_input,
        "total_input_vision": 0,
        "total_input_reported": total_input_reported,
        "total_output": total_output,
        "total_output_retokenized": total_output_retokenized,
        "request_throughput": completed / duration,
        "input_throughput": total_input / duration,
        "output_throughput": total_output / duration,
        "output_throughput_retokenized": total_output_retokenized / duration,
        "total_throughput": (total_input + total_output) / duration,
        "total_throughput_retokenized": (
            total_input + total_output_retokenized
        )
        / duration,
        "mean_ttft_ms": _mean(ttfts) * 1000,
        "median_ttft_ms": _median(ttfts) * 1000,
        "std_ttft_ms": _std(ttfts) * 1000,
        "p90_ttft_ms": _percentile(ttfts, 90) * 1000,
        "p95_ttft_ms": _percentile(ttfts, 95) * 1000,
        "p99_ttft_ms": _percentile(ttfts, 99) * 1000,
        "mean_tpot_ms": _mean(tpots) * 1000,
        "median_tpot_ms": _median(tpots) * 1000,
        "std_tpot_ms": _std(tpots) * 1000,
        "p90_tpot_ms": _percentile(tpots, 90) * 1000,
        "p95_tpot_ms": _percentile(tpots, 95) * 1000,
        "p99_tpot_ms": _percentile(tpots, 99) * 1000,
        "mean_itl_ms": _mean(itls) * 1000,
        "median_itl_ms": _median(itls) * 1000,
        "std_itl_ms": _std(itls) * 1000,
        "p90_itl_ms": _percentile(itls, 90) * 1000,
        "p95_itl_ms": _percentile(itls, 95) * 1000,
        "p99_itl_ms": _percentile(itls, 99) * 1000,
        "max_itl_ms": (max(itls) if itls else 0.0) * 1000,
        "concurrency": sum(e2e_latencies) / duration,
        "max_output_tokens_per_s": max_output_tokens_per_s,
        "max_concurrent_requests": max_concurrent_requests,
        "max_concurrent_requests_exact": max_concurrent_requests_exact,
        "mean_e2e_latency_ms": _mean(e2e_latencies) * 1000,
        "median_e2e_latency_ms": _median(e2e_latencies) * 1000,
        "std_e2e_latency_ms": _std(e2e_latencies) * 1000,
        "p90_e2e_latency_ms": _percentile(e2e_latencies, 90) * 1000,
        "p95_e2e_latency_ms": _percentile(e2e_latencies, 95) * 1000,
        "p99_e2e_latency_ms": _percentile(e2e_latencies, 99) * 1000,
    }
    return metrics, output_lens


def calculate_cache_report(outputs: List[RequestResult]) -> Dict[str, Any]:
    total_prompt_tokens = 0
    total_cached = 0
    total_device = 0
    total_host = 0
    total_storage = 0
    storage_backend = None
    has_tier_details = False
    for output in outputs:
        if not output.success:
            continue
        total_prompt_tokens += int(output.prompt_len)
        total_cached += int(output.cached_tokens)
        details = output.cached_tokens_details
        if details:
            has_tier_details = True
            total_device += int(details.get("device") or 0)
            total_host += int(details.get("host") or 0)
            storage = int(details.get("storage") or 0)
            if storage:
                total_storage += storage
                storage_backend = details.get("storage_backend")
    hit_rate = (
        round(total_cached / total_prompt_tokens * 100, 2)
        if total_prompt_tokens > 0
        else 0.0
    )
    return {
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_tokens": total_cached,
        "cache_hit_rate_pct": hit_rate,
        "device_cached_tokens": total_device if has_tier_details else None,
        "host_cached_tokens": total_host if has_tier_details else None,
        "storage_cached_tokens": total_storage or None,
        "storage_backend": storage_backend,
    }


# ---------------------------------------------------------------------------
# Benchmark run
# ---------------------------------------------------------------------------


async def run_benchmark_async(
    args: argparse.Namespace,
    rows: List[DatasetRow],
    warmup_row: Optional[DatasetRow],
    api_url: str,
    base_url: str,
    headers: Dict[str, str],
    extra_request_body: Dict[str, Any],
) -> Tuple[List[RequestResult], float]:
    semaphore = (
        asyncio.Semaphore(args.max_concurrency) if args.max_concurrency else None
    )

    async def limited(request_input: RequestInput, pbar) -> RequestResult:
        if semaphore is None:
            return await send_request(
                request_input, args, api_url, headers, pbar
            )
        async with semaphore:
            return await send_request(
                request_input, args, api_url, headers, pbar
            )

    # Flush before warmup, not after: a later flush would wipe the prefix
    # state that warmup just built (and any CUDA-graph/cache warmup value).
    should_flush = args.flush_cache or env_truthy("SGLANG_IS_IN_CI")
    if should_flush:
        flush_headers = admin_auth_headers(args) or headers
        flush_server_cache(base_url, args.flush_cache_timeout, flush_headers)

    print(f"Starting warmup with {args.warmup_requests} sequences...", flush=True)
    if args.warmup_requests > 0:
        if warmup_row is None:
            raise RuntimeError(
                "Warmup was requested but no dedicated warmup prompt was generated"
            )
        if args.gsp_ratio:
            print(
                "Warmup uses the GSP shared prefix plus an independently "
                "generated suffix.",
                flush=True,
            )
        else:
            print(
                "Warmup uses an independently generated prompt; measured "
                "prompts are not reused.",
                flush=True,
            )
        warm_request = RequestInput(
            prompt=warmup_row.prompt,
            prompt_len=warmup_row.prompt_len,
            output_len=min(warmup_row.output_len, 32),
            extra_body=extra_request_body,
        )
        warmup_tasks = [
            asyncio.create_task(limited(warm_request, None))
            for _ in range(args.warmup_requests)
        ]
        warmup_outputs = await asyncio.gather(*warmup_tasks)
        if not any(output.success for output in warmup_outputs):
            error = warmup_outputs[0].error if warmup_outputs else "no output"
            raise RuntimeError(f"Warmup failed: {error}")
        print(
            f"Warmup completed with {args.warmup_requests} sequences. "
            "Starting main benchmark run...",
            flush=True,
        )
    else:
        print(
            "Warmup skipped (warmup_requests=0). Starting main benchmark run...",
            flush=True,
        )

    await asyncio.sleep(1.0)

    benchmark_start = time.perf_counter()
    pbar = None
    if not args.disable_tqdm and _tqdm_async is not None:
        pbar = _tqdm_async(total=len(rows))

    tasks: List[asyncio.Task] = []
    async for row in request_generator(rows, args.request_rate):
        request_input = RequestInput(
            prompt=row.prompt,
            prompt_len=row.prompt_len,
            output_len=row.output_len,
            extra_body=extra_request_body,
        )
        tasks.append(asyncio.create_task(limited(request_input, pbar)))

    outputs = await asyncio.gather(*tasks)
    duration = time.perf_counter() - benchmark_start
    if pbar is not None:
        pbar.close()
    return outputs, duration


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_benchmark_result(
    args: argparse.Namespace,
    metrics: Dict[str, Any],
    duration: float,
    accept_length: Optional[float],
    cache_report: Optional[Dict[str, Any]],
) -> None:
    request_rate = "inf" if math.isinf(args.request_rate) else f"{args.request_rate:.2f}"
    rows = [
        ("Backend:", args.backend, ""),
        ("Traffic request rate:", request_rate, ""),
        ("Max request concurrency:", args.max_concurrency if args.max_concurrency else "not set", ""),
        ("Successful requests:", metrics["completed"], ""),
        ("Benchmark duration (s):", duration, ".2f"),
        ("Total input tokens:", metrics["total_input"], ""),
        ("Total input tokens (server reported):", metrics["total_input_reported"], ""),
        ("Total generated tokens:", metrics["total_output"], ""),
        ("Total generated tokens (retokenized):", metrics["total_output_retokenized"], ""),
        ("Request throughput (req/s):", metrics["request_throughput"], ".2f"),
        ("Input token throughput (tok/s):", metrics["input_throughput"], ".2f"),
        ("Output token throughput (tok/s):", metrics["output_throughput"], ".2f"),
        (
            "Peak output token throughput (tok/s):",
            metrics["max_output_tokens_per_s"],
            ".2f",
        ),
        ("Peak concurrent requests:", metrics["max_concurrent_requests"], ""),
        (
            "Peak concurrent requests (exact):",
            metrics["max_concurrent_requests_exact"],
            "",
        ),
        ("Total token throughput (tok/s):", metrics["total_throughput"], ".2f"),
        ("Concurrency:", metrics["concurrency"], ".2f"),
    ]
    if accept_length is not None:
        rows.append(("Accept length:", accept_length, ".2f"))

    print("\nServing Benchmark Result")
    print("=" * 78)
    for label, value, fmt in rows:
        if fmt and isinstance(value, (int, float)):
            text = format(value, fmt)
        else:
            text = str(value)
        print(f"{label:<46} {text}")

    def print_latency(title: str, prefix: str, stats: Tuple[str, ...]) -> None:
        print(f"\n{title}")
        for stat in stats:
            value = metrics.get(f"{stat}_{prefix}_ms", 0.0)
            print(f"  {stat.capitalize():<8} {value:.2f} ms")

    print_latency(
        "End-to-End Latency",
        "e2e_latency",
        ("mean", "median", "p90", "p95", "p99"),
    )
    print_latency(
        "Time to First Token",
        "ttft",
        ("mean", "median", "p90", "p95", "p99"),
    )
    print_latency(
        "Time per Output Token (excl. 1st token)",
        "tpot",
        ("mean", "median", "p90", "p95", "p99"),
    )
    print_latency(
        "Inter-Token Latency",
        "itl",
        ("mean", "median", "p90", "p95", "p99"),
    )
    print(f"  Max      {metrics.get('max_itl_ms', 0.0):.2f} ms")

    if cache_report is not None:
        print("\nCache Hit Details")
        print(f"  Total prompt tokens:    {cache_report['total_prompt_tokens']}")
        print(f"  Total cached tokens:    {cache_report['total_cached_tokens']}")
        print(f"  Cache hit rate:         {cache_report['cache_hit_rate_pct']:.2f}%")
        if cache_report["device_cached_tokens"] is not None:
            print(f"  Device cached tokens:   {cache_report['device_cached_tokens']}")
            print(f"  Host cached tokens:     {cache_report['host_cached_tokens']}")
            if cache_report["storage_cached_tokens"]:
                print(
                    f"  Storage cached tokens:  "
                    f"{cache_report['storage_cached_tokens']}"
                )


def build_result(
    args: argparse.Namespace,
    rows: List[DatasetRow],
    outputs: List[RequestResult],
    output_lens: List[int],
    metrics: Dict[str, Any],
    duration: float,
    server_info: Optional[Dict[str, Any]],
    accept_length: Optional[float],
    cache_report: Optional[Dict[str, Any]],
    num_special: int,
    gsp_prefix_len: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    result: Dict[str, Any] = {
        "tag": args.tag,
        "backend": args.backend,
        "dataset_name": args.dataset_name,
        "corpus_path": args.corpus_path or "<built-in>",
        "request_rate": "inf" if math.isinf(args.request_rate) else args.request_rate,
        "max_concurrency": args.max_concurrency,
        "random_input_len": args.input_len,
        "random_output_len": args.output_len,
        "random_range_ratio": args.range_ratio,
        "num_prompts": args.num_prompts,
        "tokenize_prompt": args.tokenize_prompt,
        "num_special_tokens": num_special,
        "gsp_ratio": args.gsp_ratio,
        "gsp_prefix_len": gsp_prefix_len,
        "warmup_requests": args.warmup_requests,
        "server_info": server_info,
        "duration": duration,
        "completed": metrics["completed"],
        "total_input_tokens": metrics["total_input"],
        "total_input_text_tokens": metrics["total_input_text"],
        "total_input_vision_tokens": metrics["total_input_vision"],
        "total_input_tokens_server_reported": metrics["total_input_reported"],
        "total_output_tokens": metrics["total_output"],
        "total_output_tokens_retokenized": metrics["total_output_retokenized"],
        "request_throughput": metrics["request_throughput"],
        "input_throughput": metrics["input_throughput"],
        "output_throughput": metrics["output_throughput"],
        "output_throughput_retokenized": metrics["output_throughput_retokenized"],
        "total_throughput": metrics["total_throughput"],
        "total_throughput_retokenized": metrics["total_throughput_retokenized"],
        "mean_e2e_latency_ms": metrics["mean_e2e_latency_ms"],
        "median_e2e_latency_ms": metrics["median_e2e_latency_ms"],
        "std_e2e_latency_ms": metrics["std_e2e_latency_ms"],
        "p90_e2e_latency_ms": metrics["p90_e2e_latency_ms"],
        "p95_e2e_latency_ms": metrics["p95_e2e_latency_ms"],
        "p99_e2e_latency_ms": metrics["p99_e2e_latency_ms"],
        "mean_ttft_ms": metrics["mean_ttft_ms"],
        "median_ttft_ms": metrics["median_ttft_ms"],
        "std_ttft_ms": metrics["std_ttft_ms"],
        "p90_ttft_ms": metrics["p90_ttft_ms"],
        "p95_ttft_ms": metrics["p95_ttft_ms"],
        "p99_ttft_ms": metrics["p99_ttft_ms"],
        "mean_tpot_ms": metrics["mean_tpot_ms"],
        "median_tpot_ms": metrics["median_tpot_ms"],
        "std_tpot_ms": metrics["std_tpot_ms"],
        "p90_tpot_ms": metrics["p90_tpot_ms"],
        "p95_tpot_ms": metrics["p95_tpot_ms"],
        "p99_tpot_ms": metrics["p99_tpot_ms"],
        "mean_itl_ms": metrics["mean_itl_ms"],
        "median_itl_ms": metrics["median_itl_ms"],
        "std_itl_ms": metrics["std_itl_ms"],
        "p90_itl_ms": metrics["p90_itl_ms"],
        "p95_itl_ms": metrics["p95_itl_ms"],
        "p99_itl_ms": metrics["p99_itl_ms"],
        "max_itl_ms": metrics["max_itl_ms"],
        "concurrency": metrics["concurrency"],
        "accept_length": accept_length,
        "max_output_tokens_per_s": metrics["max_output_tokens_per_s"],
        "max_concurrent_requests": metrics["max_concurrent_requests"],
        "max_concurrent_requests_exact": metrics["max_concurrent_requests_exact"],
    }
    if cache_report is not None:
        result["cache_report"] = cache_report

    details: Dict[str, Any] = {
        "input_lens": [output.prompt_len for output in outputs],
        "output_lens": output_lens,
        "ttfts": [output.ttft for output in outputs],
        "itls": [output.itl for output in outputs],
        "generated_texts": [output.generated_text for output in outputs],
        "errors": [output.error for output in outputs],
        "finish_reasons": [output.finish_reason for output in outputs],
    }
    if args.cache_report:
        details["cached_tokens"] = [output.cached_tokens for output in outputs]
        details["cached_tokens_details"] = [
            output.cached_tokens_details for output in outputs
        ]
    return result, details


# ---------------------------------------------------------------------------
# Raw server-response dump
# ---------------------------------------------------------------------------


def build_dump_payload(
    args: argparse.Namespace,
    rows: List[DatasetRow],
    outputs: List[RequestResult],
    result: Dict[str, Any],
    server_info: Optional[Dict[str, Any]],
    bench_started_at: datetime,
    bench_finished_at: datetime,
) -> Dict[str, Any]:
    starts = [
        output.start_time for output in outputs if output.start_time > 0.0
    ]
    min_start = min(starts) if starts else 0.0
    requests: List[Dict[str, Any]] = []
    for index, output in enumerate(outputs):
        row = rows[index] if index < len(rows) else None
        final_meta_info = output.final_meta_info or {}
        speculative = {
            key: value
            for key, value in final_meta_info.items()
            if key.startswith("spec_")
        }
        request_entry: Dict[str, Any] = {
            "index": index,
            "success": output.success,
            "error": output.error,
            "finish_reason": output.finish_reason,
            "prompt_len": output.prompt_len,
            "dataset_prompt_len": row.prompt_len if row is not None else None,
            "server_prompt_len": output.server_prompt_len,
            "requested_output_len": row.output_len if row is not None else None,
            "output_len": output.output_len,
            "output_len_reported": output.output_len_reported,
            "generated_text": output.generated_text,
            "ttft_s": output.ttft,
            "itl_s": output.itl,
            "client_latency_s": output.latency,
            "client_end_to_end_s": (
                output.end_time - output.start_time
                if output.start_time > 0.0 and output.end_time > 0.0
                else None
            ),
            "server_e2e_latency_s": output.server_e2e_latency,
            "start_offset_s": (
                output.start_time - min_start
                if output.start_time > 0.0
                else None
            ),
            "end_offset_s": (
                output.end_time - min_start
                if output.end_time > 0.0
                else None
            ),
            "spec_accept_length": output.spec_accept_length,
            "speculative": speculative,
            "final_meta_info": output.final_meta_info,
            "raw_chunks": output.raw_chunks,
            "saw_done": output.saw_done,
            "raw_error_body": output.raw_error_body,
        }
        requests.append(request_entry)

    return {
        "dump_version": 1,
        "bench_started_at": bench_started_at.isoformat(),
        "bench_finished_at": bench_finished_at.isoformat(),
        "input_mode": "input_ids" if args.tokenize_prompt else "text",
        "gsp_ratio": args.gsp_ratio,
        "gsp_prefix_len": result.get("gsp_prefix_len"),
        "args": vars(args),
        "result": result,
        "server_info": server_info,
        "requests": requests,
    }


def write_dump_file(
    dump_path: str,
    bench_started_at: datetime,
    payload: Dict[str, Any],
) -> str:
    if os.path.exists(dump_path) and not os.path.isdir(dump_path):
        raise NotADirectoryError(f"dump path is not a directory: {dump_path}")
    os.makedirs(dump_path, exist_ok=True)
    base_name = bench_started_at.strftime("%Y%m%d_%H%M%S")
    candidate = os.path.join(dump_path, f"{base_name}.json")
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(dump_path, f"{base_name}_{suffix}.json")
        suffix += 1
    with open(candidate, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return candidate


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_request_rate(value: str) -> float:
    try:
        rate = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a number or 'inf', got {value!r}") from error
    if not rate > 0:
        raise argparse.ArgumentTypeError(f"expected a positive rate or 'inf', got {value!r}")
    return rate


def _parse_range_ratio(value: str) -> float:
    try:
        ratio = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a number in [0, 1], got {value!r}") from error
    if not 0 <= ratio <= 1:
        raise argparse.ArgumentTypeError(f"expected a number in [0, 1], got {value!r}")
    return ratio


def _parse_gsp_ratio(value: str) -> float:
    try:
        ratio = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"expected a number in [0, 1), got {value!r}"
        ) from error
    if not 0 <= ratio < 1:
        raise argparse.ArgumentTypeError(
            f"expected a number in [0, 1), got {value!r}"
        )
    return ratio


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone benchmark for SGLang's native /generate endpoint. "
            "Sends one async HTTP request per prompt, limited by "
            "--max-concurrency, and reports the same core metrics as "
            "sglang.benchmark.server_traffic."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Server / compatibility
    parser.add_argument("--host", default="127.0.0.1", help="Server host.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Server port.")
    parser.add_argument("--base-url", default=None, help="Base URL; overrides --host/--port.")
    parser.add_argument(
        "--backend",
        default="sglang",
        choices=["sglang", "sglang-native"],
        help="Accepted for compatibility; both use native /generate.",
    )
    parser.add_argument(
        "--dataset-name",
        default="random",
        choices=["random", "corpus", "generated-shared-prefix", "gsp"],
        help=(
            "Accepted for compatibility; prompts always come from --corpus-path. "
            "'generated-shared-prefix'/'gsp' are aliases that require --gsp-ratio."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name/path. Used to locate the tokenizer when --tokenizer is unset.",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer path. Defaults to /model_info, then --model.",
    )
    parser.add_argument(
        "--ready-check-timeout-sec",
        type=int,
        default=60,
        help="Wait up to this many seconds for /v1/models; 0 skips the check.",
    )
    parser.add_argument(
        "--header",
        nargs="+",
        default=None,
        metavar="KEY=VALUE",
        help="Extra HTTP headers, e.g. --header Authorization=Bearer_TOKEN.",
    )
    parser.add_argument(
        "--admin-api-key",
        default=None,
        help="Bearer key for /flush_cache; defaults to SGLANG_ADMIN_API_KEY.",
    )
    parser.add_argument(
        "--apply-chat-template",
        action="store_true",
        help="Accepted for compatibility; ignored (the in-tree random dataset ignores it too).",
    )

    # Corpus / prompt generation
    parser.add_argument(
        "--corpus-path",
        "--dataset-path",
        dest="corpus_path",
        default=None,
        help=(
            "Corpus file: plain text (random token windows), ShareGPT-style "
            "JSON/JSONL (documents repeated/truncated), or omitted for a built-in corpus."
        ),
    )
    parser.add_argument("--num-prompts", type=int, default=1000, help="Number of prompts.")
    parser.add_argument(
        "--input-len",
        "--random-input-len",
        dest="input_len",
        type=int,
        default=1024,
        help="Target input tokens per prompt.",
    )
    parser.add_argument(
        "--output-len",
        "--random-output-len",
        dest="output_len",
        type=int,
        default=1024,
        help="Target max_new_tokens per prompt.",
    )
    parser.add_argument(
        "--range-ratio",
        "--random-range-ratio",
        dest="range_ratio",
        type=_parse_range_ratio,
        default=1.0,
        help=(
            "Sample lengths in [int(full*ratio), full]; 1.0 keeps them fixed. "
            "The in-tree benchmark defaults to 0.0."
        ),
    )
    parser.add_argument(
        "--gsp-ratio",
        type=_parse_gsp_ratio,
        default=None,
        help=(
            "Enable simple generated-shared-prefix mode. The shared prefix is "
            "floor(--input-len * gsp-ratio) tokens; every request uses that "
            "same prefix and a different suffix from the corpus. Must be in "
            "[0, 1). 0 disables GSP."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--tokenize-prompt",
        "--use-ids",
        "--input-ids",
        dest="tokenize_prompt",
        action="store_true",
        help=(
            "Send input_ids instead of decoded text. Gives exact prompt lengths "
            "and skips special-token reservation. Aliases: --use-ids, --input-ids."
        ),
    )
    parser.add_argument(
        "--input-cache-dir",
        default="temp",
        metavar="DIR",
        help=(
            "Directory for cached generated prompts (measured rows + warmup "
            "row). Cache filenames encode --input-len, --output-len, "
            "--num-prompts, --seed, --gsp-ratio, --range-ratio, "
            "--tokenize-prompt, --warmup-requests, corpus name and a hash of "
            "the full generation config (including corpus content and "
            "tokenizer)."
        ),
    )
    parser.add_argument(
        "--refresh-input-cache",
        action="store_true",
        help="Ignore an existing input cache and regenerate/write it.",
    )
    parser.add_argument(
        "--no-input-cache",
        action="store_true",
        help="Disable reading and writing generated-prompt cache files.",
    )

    # Load control
    parser.add_argument(
        "--request-rate",
        type=_parse_request_rate,
        default=float("inf"),
        help="Requests/second; 'inf' creates all prompt tasks up front.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum in-flight HTTP requests (asyncio.Semaphore). 0/None = unlimited.",
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=1,
        help=(
            "Unmeasured warmup requests. Uses one dedicated generated prompt "
            "(never a measured prompt) and max 32 output tokens. With "
            "--gsp-ratio the warmup prompt is the GSP shared prefix plus an "
            "independent suffix; the same warmup prompt is reused for all "
            "warmup rounds."
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top_p.")
    parser.add_argument(
        "--disable-ignore-eos",
        action="store_true",
        help="Do not send ignore_eos=true.",
    )
    parser.add_argument(
        "--disable-stream",
        action="store_true",
        help="Send stream=false. TTFT/ITL then reflect the final response only.",
    )
    parser.add_argument(
        "--extra-request-body",
        type=str,
        default=None,
        help='JSON object merged into the request payload, e.g. \'{"foo": 1}\'.',
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(BENCH_AIOHTTP_TIMEOUT_SECONDS),
        help="Per-request timeout in seconds.",
    )
    parser.add_argument("--lora-name", default=None, help="Value sent as lora_path.")
    parser.add_argument("--return-logprob", action="store_true", help="Send return_logprob=true.")
    parser.add_argument(
        "--return-routed-experts",
        action="store_true",
        help="Send return_routed_experts=true.",
    )
    parser.add_argument("--logprob-start-len", type=int, default=-1, help="Value sent as logprob_start_len.")
    parser.add_argument("--top-logprobs-num", type=int, default=0, help="Value sent as top_logprobs_num when > 0.")
    parser.add_argument(
        "--token-ids-logprob",
        type=int,
        nargs="+",
        default=None,
        help="Value sent as token_ids_logprob.",
    )

    # Cache / probing
    parser.add_argument(
        "--flush-cache",
        action="store_true",
        help=(
            "POST /flush_cache before warmup, so warmup's prefix/cache state "
            "survives into the measured run. Also triggered by "
            "SGLANG_IS_IN_CI=1."
        ),
    )
    parser.add_argument(
        "--flush-cache-timeout",
        type=float,
        default=60.0,
        help="Timeout query parameter for /flush_cache.",
    )

    # Output
    parser.add_argument("--output-file", default=None, help="JSONL result file (appended).")
    parser.add_argument(
        "--output-details",
        action="store_true",
        help="Include per-request details in the JSONL result.",
    )
    parser.add_argument(
        "--dump-path",
        default=None,
        metavar="DIR",
        help=(
            "Directory for one raw server-response dump per benchmark run. "
            "The JSON file is named by the benchmark start time and contains "
            "every SSE chunk (generated text, meta_info, server e2e_latency, "
            "speculative-decoding fields) plus client timing."
        ),
    )
    parser.add_argument(
        "--cache-report",
        action="store_true",
        help="Collect cached_tokens from meta_info and print a cache report.",
    )
    parser.add_argument("--tag", default=None, help="Tag written into the result.")
    parser.add_argument(
        "--disable-tqdm",
        action="store_true",
        help="Disable the progress bar.",
    )

    args = parser.parse_args(argv)

    if args.num_prompts <= 0:
        parser.error("--num-prompts must be > 0")
    if args.input_len <= 0:
        parser.error("--input-len must be > 0")
    if args.output_len <= 0:
        parser.error("--output-len must be > 0")
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be >= 0")
    if args.max_concurrency is not None and args.max_concurrency < 0:
        parser.error("--max-concurrency must be >= 0")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.flush_cache_timeout <= 0:
        parser.error("--flush-cache-timeout must be > 0")
    if args.top_logprobs_num < 0:
        parser.error("--top-logprobs-num must be >= 0")
    if args.dataset_name in ("generated-shared-prefix", "gsp") and (
        args.gsp_ratio is None or args.gsp_ratio <= 0
    ):
        parser.error(
            "--dataset-name generated-shared-prefix/gsp requires "
            "--gsp-ratio in (0, 1)"
        )
    if args.apply_chat_template:
        print(
            "WARNING: --apply-chat-template is ignored; this benchmark builds "
            "prompts directly from the corpus, like the in-tree random dataset.",
            flush=True,
        )
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    raise_nofile_limit()
    random.seed(args.seed)
    np.random.seed(args.seed)
    print(f"benchmark_args={args}", flush=True)

    if args.dump_path:
        if os.path.exists(args.dump_path) and not os.path.isdir(args.dump_path):
            print(
                f"--dump-path is not a directory: {args.dump_path}",
                file=sys.stderr,
            )
            return 1
        try:
            os.makedirs(args.dump_path, exist_ok=True)
        except Exception as error:
            print(
                f"Failed to create dump directory {args.dump_path}: {error}",
                file=sys.stderr,
            )
            return 1

    headers = get_auth_headers(args)
    base_url = resolve_base_url(args)
    api_url = base_url + "/generate"

    if args.ready_check_timeout_sec > 0:
        if not wait_for_endpoint(
            base_url + "/v1/models",
            args.ready_check_timeout_sec,
            headers,
        ):
            return 1

    model_id = args.model
    if not model_id:
        try:
            status, body = _http_get(base_url + "/v1/models", headers, timeout=10.0)
            if status == 200:
                data = json.loads(body)
                items = data.get("data") or []
                if items:
                    model_id = items[0].get("id")
        except Exception as error:
            print(f"Failed to fetch /v1/models: {error}", file=sys.stderr)
    if not model_id and not args.tokenizer:
        print(
            "No model specified or found. Pass --model or --tokenizer.",
            file=sys.stderr,
        )
        return 1

    tokenizer_id = args.tokenizer
    if tokenizer_id is None:
        try:
            status, body = _http_get(
                base_url + "/model_info", headers, timeout=5.0
            )
            if status == 200:
                info = json.loads(body)
                tokenizer_id = info.get("tokenizer_path") or info.get("model_path")
        except Exception:
            pass
    if tokenizer_id is None:
        tokenizer_id = model_id
    if tokenizer_id is None:
        print("Could not resolve a tokenizer. Pass --tokenizer.", file=sys.stderr)
        return 1

    print(f"Loading tokenizer from {tokenizer_id} ...", flush=True)
    try:
        tokenizer = load_tokenizer(tokenizer_id)
    except Exception as error:
        print(f"Failed to load tokenizer: {error}", file=sys.stderr)
        return 1

    extra_request_body: Dict[str, Any] = {}
    if args.extra_request_body:
        try:
            extra_request_body = json.loads(args.extra_request_body)
        except json.JSONDecodeError as error:
            print(
                f"--extra-request-body is not valid JSON: {error}",
                file=sys.stderr,
            )
            return 1
        if not isinstance(extra_request_body, dict):
            print("--extra-request-body must be a JSON object", file=sys.stderr)
            return 1

    try:
        rows, num_special, gsp_prefix_len, warmup_row = load_or_build_dataset(
            args, tokenizer, tokenizer_id
        )
    except Exception as error:
        print(f"Failed to build dataset: {error}", file=sys.stderr)
        return 1

    bench_started_at = datetime.now().astimezone()
    try:
        outputs, duration = asyncio.run(
            run_benchmark_async(
                args,
                rows,
                warmup_row,
                api_url,
                base_url,
                headers,
                extra_request_body,
            )
        )
    except Exception as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    bench_finished_at = datetime.now().astimezone()

    server_info = get_server_info(base_url, headers)
    accept_length = server_accept_length(server_info)
    if accept_length is None:
        per_request = [
            output.spec_accept_length
            for output in outputs
            if output.success and output.spec_accept_length > 0
        ]
        if per_request:
            accept_length = sum(per_request) / len(per_request)

    metrics, output_lens = calculate_metrics(rows, outputs, duration, tokenizer)
    cache_report = calculate_cache_report(outputs) if args.cache_report else None

    print_benchmark_result(
        args,
        metrics,
        duration,
        accept_length,
        cache_report,
    )

    result, details = build_result(
        args,
        rows,
        outputs,
        output_lens,
        metrics,
        duration,
        server_info,
        accept_length,
        cache_report,
        num_special,
        gsp_prefix_len,
    )

    if args.output_file:
        output_file_name = args.output_file
    else:
        now = datetime.now().strftime("%m%d")
        output_file_name = (
            f"{args.backend}_{now}_{args.num_prompts}_"
            f"{args.input_len}_{args.output_len}.jsonl"
        )

    try:
        with open(output_file_name, "a", encoding="utf-8") as file:
            dump = result | details if args.output_details else result
            file.write(json.dumps(dump, ensure_ascii=False) + "\n")
    except Exception as error:
        print(f"Failed to write result file {output_file_name}: {error}", file=sys.stderr)
        return 1

    print(f"\nResult written to {output_file_name}", flush=True)

    if args.dump_path:
        dump_payload = build_dump_payload(
            args,
            rows,
            outputs,
            result,
            server_info,
            bench_started_at,
            bench_finished_at,
        )
        try:
            dump_file = write_dump_file(
                args.dump_path,
                bench_started_at,
                dump_payload,
            )
        except Exception as error:
            print(
                f"Failed to write raw dump under {args.dump_path}: {error}",
                file=sys.stderr,
            )
            return 1
        print(f"Raw dump written to {dump_file}", flush=True)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
