#!/usr/bin/env python3
"""
N6 Natural-Text WorldStream package builder (`nt-wiki`).

Converts WikiText-103 (`Salesforce/wikitext`, `wikitext-103-raw-v1`)—or any local
WikiText-formatted text file via `--input-txt`—into a WorldStream v1 binary package
that plugs directly into `ahlm-bench train` and `ahlm-bench online` (`Flat`, `B-det`,
`FastMem`, `B0 OGD`, `B2 replay`, `retrieve`, and `consolidate`) with ZERO code changes.

Key design guarantees:
  1. 100% authentic, unmodified natural English Wikipedia articles (only WikiText
     token-spacing artifacts ` @-@ `, ` @,@ `, ` @.@ ` are cleaned).
  2. Strict article-level disjoint splits (train / val / stream-seed1 / stream-seed2 /
     controls / fillers never share an article).
  3. Zero exact-likelihood assumption: `*.nll` is all 0.0f32 so every Δ is raw BPB;
     every paired difference metric (G4 gain/share, η(d), F_j, η̄, ctxD, drf, Π) is
     exact because the unknown true entropy p* cancels identically on identical test bytes.
  4. Linguistic byte classes (`*.cls`):
     - `tag` (0): 8-byte `#NNNNNN\\n` world tag (same bijection as WorldStream).
     - `header_world` (2): opening title + lead paragraph of `doc 0` (enables `retrieve intros`
       and `β_hdr / β_body` diagnostics).
     - `body_first` (4): first occurrence in a later/test chunk of an article-specific word
       (length >= 4, present in `doc 0`, outside the top-500 common English words).
     - `body_recur` (5): subsequent occurrences of those article-specific words in the same chunk.
     - `body_shared` (3): all remaining English prose, punctuation, and whitespace.
"""

import argparse
import collections
import json
import math
import os
import random
import re
import struct
import time
import urllib.request
from pathlib import Path

TAG_LEN = 8
TAG_SPACE = 1_000_000
TAG_MUL = 654_321
SET_SIZE = TAG_SPACE // 5  # train=0, val=1, test=2, stream=3, control=4

# Exact enum values from src/synth/worldstream.zig
CLS_TAG = 0
CLS_HEADER_KNOWN = 1
CLS_HEADER_WORLD = 2
CLS_BODY_SHARED = 3
CLS_BODY_FIRST = 4
CLS_BODY_RECUR = 5

ROLE_PREFIX = 0
ROLE_CTX = 1
ROLE_NEVER = 2
ROLE_AFTER = 3
ROLE_STREAM_INTRO = 4
ROLE_STREAM_LATER = 5

DELAYS = [1, 2, 4, 8, 16, 32, 64]

WORD_RE = re.compile(rb"[A-Za-z]+")
TITLE_RE = re.compile(r"^\s*=\s+([^=\n]+?)\s+=\s*$")


def mix64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return x


def world_id(wset: int, index: int) -> int:
    assert 0 <= index < SET_SIZE
    return wset * SET_SIZE + index


def world_tag(wid: int, data_seed: int) -> int:
    off = mix64(data_seed ^ 0x5441_4753) % TAG_SPACE
    return (wid * TAG_MUL + off) % TAG_SPACE


def format_tag(tag: int) -> bytes:
    return f"#{tag:06d}\n".encode("ascii")


def clean_text(raw: str) -> bytes:
    s = raw.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = s.strip() + "\n"
    return s.encode("utf-8", errors="ignore")


def parse_wikitext_lines(lines_iter) -> list[tuple[str, bytes]]:
    """Split a stream of WikiText-formatted lines into (title, cleaned_utf8_bytes) articles."""
    articles: list[tuple[str, bytes]] = []
    cur_title: str | None = None
    cur_lines: list[str] = []
    for line in lines_iter:
        m = TITLE_RE.match(line)
        if m:
            if cur_title is not None and cur_lines:
                body = clean_text("".join(cur_lines))
                if len(body) >= 4200:
                    articles.append((cur_title, body))
            cur_title = m.group(1).strip()
            cur_lines = [f"{cur_title}\n"]
        else:
            if cur_title is not None:
                cur_lines.append(line)
    if cur_title is not None and cur_lines:
        body = clean_text("".join(cur_lines))
        if len(body) >= 4200:
            articles.append((cur_title, body))
    return articles


def load_wikitext103(cache_dir: Path) -> list[tuple[str, bytes]]:
    """Download/load WikiText-103 raw via HuggingFace `datasets` or direct Parquet HTTP."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Try `datasets` first if installed
    try:
        from datasets import load_dataset  # type: ignore

        print("Loading Salesforce/wikitext (wikitext-103-raw-v1) via `datasets`...")
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

        def line_gen():
            for split in ("train", "validation", "test"):
                for row in ds[split]:
                    t = row["text"]
                    yield t if t.endswith("\n") else (t + "\n")

        return parse_wikitext_lines(line_gen())
    except Exception as e:
        print(f"`datasets` unavailable or failed ({e}); falling back to direct Parquet download...")

    # Direct HuggingFace Parquet API + pyarrow (pre-installed on Colab)
    import pyarrow.parquet as pq  # type: ignore

    api_url = "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1"
    with urllib.request.urlopen(api_url) as resp:
        info = json.loads(resp.read().decode("utf-8"))

    urls: list[str] = []
    for split in ("train", "validation", "test"):
        urls.extend(info.get(split, []))
    if not urls:
        raise RuntimeError(f"No parquet URLs found in {api_url}")

    local_files: list[Path] = []
    for idx, url in enumerate(urls):
        dst = cache_dir / f"wt103_{idx}.parquet"
        if not dst.exists():
            print(f"Downloading {url} -> {dst}...")
            urllib.request.urlretrieve(url, dst)
        local_files.append(dst)

    def pq_line_gen():
        for pf in local_files:
            table = pq.read_table(pf, columns=["text"])
            for val in table.column("text").to_pylist():
                if val is None:
                    continue
                yield val if val.endswith("\n") else (val + "\n")

    return parse_wikitext_lines(pq_line_gen())


def slice_chunks(article_bytes: bytes, payload_len: int, max_chunks: int | None = None) -> list[bytes]:
    """Slice an article into non-overlapping `payload_len`-byte chunks aligned at whitespace."""
    chunks: list[bytes] = []
    n = len(article_bytes)
    pos = 0
    while pos + payload_len <= n:
        if max_chunks is not None and len(chunks) >= max_chunks:
            break
        if pos > 0:
            # Snap forward up to 32 bytes to avoid starting mid-word
            snap = pos
            limit = min(pos + 32, n - payload_len)
            while snap < limit and article_bytes[snap - 1 : snap] not in (b" ", b"\n", b"\t"):
                snap += 1
            pos = snap
        if pos + payload_len > n:
            break
        chunks.append(article_bytes[pos : pos + payload_len])
        pos += payload_len
    return chunks


def _download_with_retry(url: str, dst: Path, retries: int = 3) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dst)
            return
        except Exception as e:
            last_err = e
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                wait_s = 5 * attempt
                print(f"Download failed (attempt {attempt}/{retries}: {e}); retrying in {wait_s}s...")
                time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def load_enwiki_chunked(
    cache_dir: Path,
    payload_len: int,
    need_rec: int,
    target_articles: int,
    input_parquet_dir: Path | None = None,
    shard_offset: int = 0,
    min_long_needed: int = 1024,
) -> list[tuple[str, list[bytes]]]:
    """Stream authentic English Wikipedia (`wikimedia/wikipedia`, `20231101.en`) Parquet shards
    into memory-bounded `(title, chunks)` tuples until `target_articles` unique articles are collected.

    Uses a deterministic coprime-strided shard order across all 41 shards so eval, val, and train
    draw from the exact same article distribution while downloading only the shards needed.
    `shard_offset` shifts the starting position in the coprime permutation so large zero-retraining
    stress streams (e.g., 1,024 worlds) can draw from strictly unseen Parquet shards.
    """
    import pyarrow.parquet as pq  # type: ignore

    n_shards = 41
    # Coprime stride 7 visits all 41 shards uniformly across the dump.
    shard_order = [((i + shard_offset) * 7) % n_shards for i in range(n_shards)]
    if input_parquet_dir is not None:
        local_files = sorted(input_parquet_dir.glob("*.parquet"))
        if not local_files:
            raise RuntimeError(f"No .parquet files found in {input_parquet_dir}")
        shard_sources: list[tuple[str, Path | None, str | None]] = [
            (pf.name, pf, None) for pf in local_files
        ]
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        shard_sources = [
            (
                f"shard {s:02d}/41",
                cache_dir / f"enwiki_20231101_{s:05d}_of_00041.parquet",
                f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{s:05d}-of-00041.parquet",
            )
            for s in shard_order
        ]

    keep_long_chunks = max(12, need_rec)
    keep_short_chunks = 4
    long_cap = max(4096, min_long_needed + 1024)

    chunked: list[tuple[str, list[bytes]]] = []
    seen_titles: set[str] = set()
    n_long = 0
    t_start = time.time()

    for idx, (label, pf_path, url) in enumerate(shard_sources):
        if len(chunked) >= target_articles and n_long >= min_long_needed:
            break
        assert pf_path is not None
        if not pf_path.exists():
            assert url is not None
            print(f"[{idx + 1}/{len(shard_sources)}] Downloading {label} -> {pf_path.name}...")
            _download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=4096, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, text in zip(titles, texts):
                if not title or not text:
                    continue
                t_clean = title.strip()
                if not t_clean or "(disambiguation)" in t_clean or t_clean.startswith("List of "):
                    continue
                t_key = t_clean.lower()
                if t_key in seen_titles:
                    continue
                # Quick length pre-filter before UTF-8 cleaning
                if len(text) < 4200 or len(text) > 250_000:
                    continue
                raw = clean_text(f"{t_clean}\n{text}")
                if len(raw) < 4200 or len(raw) > 250_000:
                    continue
                # Reject bullet/table-heavy stub pages
                if raw.count(b"\n") > len(raw) // 12:
                    continue
                max_ch = keep_long_chunks if n_long < long_cap else keep_short_chunks
                ch = slice_chunks(raw, payload_len, max_chunks=max_ch)
                if len(ch) < 2:
                    continue
                if len(ch) >= need_rec:
                    n_long += 1
                seen_titles.add(t_key)
                chunked.append((t_clean, ch))
                if len(chunked) >= target_articles and n_long >= min_long_needed:
                    break
            if len(chunked) >= target_articles and n_long >= min_long_needed:
                break
        print(
            f"  enwiki {label}: {len(chunked)}/{target_articles} articles, "
            f"{n_long} long (>={need_rec} chunks) [{time.time() - t_start:.1f}s]"
        )
    return chunked


def _hf_parquet_urls(dataset_id: str, split: str = "train") -> list[tuple[str, str]]:
    """Query HuggingFace datasets-server Parquet inventory for an ungated public dataset."""
    api = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_id}"
    with urllib.request.urlopen(api, timeout=30) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    files = [f for f in info.get("parquet_files", []) if f.get("split") == split]
    if not files:
        files = info.get("parquet_files", [])
    if not files:
        raise RuntimeError(f"No parquet files returned by {api}")
    return [(f["filename"], f["url"]) for f in files]


def load_hf_ood_chunked(
    source: str,
    cache_dir: Path,
    payload_len: int,
    need_rec: int,
    target_articles: int,
    shard_offset: int = 0,
    min_long_needed: int = 600,
) -> list[tuple[str, list[bytes]]]:
    """Stream authentic out-of-domain corpora (`arxiv`, `code`, `books`) from ungated
    HuggingFace Parquet shards into `(title, chunks)` tuples compatible with WorldStream.
    """
    import pyarrow.parquet as pq  # type: ignore

    cfg = {
        "arxiv": {
            "dataset": "common-pile/arxiv_papers",
            "cols": ["id", "text"],
            "min_len": 4200,
            "max_len": 500_000,
            "min_alpha": 0.45,
        },
        "code": {
            "dataset": "codeparrot/codeparrot-clean",
            "cols": ["repo_name", "path", "content"],
            "min_len": 4200,
            "max_len": 250_000,
            "min_alpha": 0.35,
        },
        "books": {
            "dataset": "emozilla/pg19",
            "cols": ["short_book_title", "text"],
            "min_len": 4200,
            "max_len": 5_000_000,
            "min_alpha": 0.60,
        },
    }[source]

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = _hf_parquet_urls(cfg["dataset"], split="train")
    n_sh = len(pq_list)
    if shard_offset > 0 and n_sh > 1:
        off = shard_offset % n_sh
        pq_list = pq_list[off:] + pq_list[:off]

    keep_long_chunks = max(12, need_rec)
    keep_short_chunks = 4
    long_cap = max(2048, min_long_needed + 512)

    chunked: list[tuple[str, list[bytes]]] = []
    seen_keys: set[str] = set()
    n_long = 0
    t_start = time.time()

    for idx, (fname, url) in enumerate(pq_list):
        if len(chunked) >= target_articles and n_long >= min_long_needed:
            break
        pf_path = cache_dir / f"{source}_{idx:03d}_{fname}"
        if not pf_path.exists():
            print(f"[{idx + 1}/{n_sh}] Downloading {source} ({cfg['dataset']}) {fname}...")
            _download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        cols = cfg["cols"]
        for batch in pf.iter_batches(batch_size=1024, columns=cols):
            col_lists = [batch.column(c).to_pylist() for c in cols]
            for row in zip(*col_lists):
                if source == "arxiv":
                    doc_id, text = row
                    if not text or len(text) < cfg["min_len"] or len(text) > cfg["max_len"]:
                        continue
                    lines = [ln.strip() for ln in text[:600].splitlines() if ln.strip()]
                    title = (lines[0][:120] if lines else str(doc_id or "arxiv")).strip()
                    key = str(doc_id or title).lower()
                    body_str = text if text.lstrip().startswith(title[:24]) else f"{title}\n{text}"
                elif source == "code":
                    repo, path, content = row
                    if not content or len(content) < cfg["min_len"] or len(content) > cfg["max_len"]:
                        continue
                    title = f"# {repo}/{path}".strip()
                    key = f"{repo}/{path}".lower()
                    body_str = f"{title}\n{content}"
                else:  # books (pg19)
                    title_raw, text = row
                    if not text or len(text) < cfg["min_len"]:
                        continue
                    title = (title_raw or "Untitled Book").strip()
                    key = title.lower()
                    # Skip Project Gutenberg boilerplate header if book is long enough
                    start_pos = 2048 if len(text) > 36_000 else 0
                    if start_pos > 0:
                        nl = text.find("\n\n", start_pos)
                        if nl != -1 and nl < start_pos + 2048:
                            start_pos = nl + 2
                    # Bound slice to enough text for keep_long_chunks (~40 KiB) so clean_text stays fast
                    slice_lim = start_pos + (keep_long_chunks + 2) * payload_len + 4096
                    body_str = f"{title}\n{text[start_pos:slice_lim]}"

                if not key or key in seen_keys:
                    continue
                if source == "code":
                    raw = (body_str.replace("\r\n", "\n").strip() + "\n").encode("utf-8", errors="ignore")
                else:
                    raw = clean_text(body_str)
                if len(raw) < cfg["min_len"]:
                    continue
                # Quick ASCII-letter fraction check on a sample to reject binary/numeric dumps
                sample = raw[:4096]
                alpha_cnt = sum(1 for b in sample if (65 <= b <= 90) or (97 <= b <= 122))
                if alpha_cnt / max(1, len(sample)) < cfg["min_alpha"]:
                    continue
                if source in ("arxiv", "books") and raw.count(b"\n") > len(raw) // 10:
                    continue
                max_ch = keep_long_chunks if n_long < long_cap else keep_short_chunks
                ch = slice_chunks(raw, payload_len, max_chunks=max_ch)
                if len(ch) < 2:
                    continue
                if len(ch) >= need_rec:
                    n_long += 1
                seen_keys.add(key)
                chunked.append((title, ch))
                if len(chunked) >= target_articles and n_long >= min_long_needed:
                    break
            if len(chunked) >= target_articles and n_long >= min_long_needed:
                break
        print(
            f"  {source} shard {idx + 1}/{n_sh}: {len(chunked)}/{target_articles} docs, "
            f"{n_long} long (>={need_rec} chunks) [{time.time() - t_start:.1f}s]"
        )
    return chunked


def extract_intro_vocab(intro_payload: bytes, stopwords: set[bytes]) -> set[bytes]:
    vocab: set[bytes] = set()
    for m in WORD_RE.finditer(intro_payload):
        w = m.group(0).lower()
        if len(w) >= 4 and w not in stopwords:
            vocab.add(w)
    return vocab


def make_intro_doc(tag: int, payload: bytes, role: int) -> tuple[bytes, bytes]:
    """Build an introduction document (tag + payload) and its byte classes."""
    doc = format_tag(tag) + payload
    cls = bytearray(len(doc))
    rshift = role << 4
    for i in range(TAG_LEN):
        cls[i] = CLS_TAG | rshift
    # Mark title + opening lead paragraph (clamped to [128, 512] B) as header_world
    nl2 = payload.find(b"\n\n", 64)
    if nl2 != -1 and 128 <= nl2 <= 512:
        hdr_len = nl2 + 2
    else:
        nl1 = payload.find(b"\n", 128)
        hdr_len = min(512, nl1 + 1) if (nl1 != -1 and nl1 <= 512) else min(384, len(payload))
    for i in range(TAG_LEN, TAG_LEN + hdr_len):
        cls[i] = CLS_HEADER_WORLD | rshift
    for i in range(TAG_LEN + hdr_len, len(doc)):
        cls[i] = CLS_BODY_SHARED | rshift
    return doc, bytes(cls)


def make_later_doc(tag: int, payload: bytes, intro_vocab: set[bytes], role: int) -> tuple[bytes, bytes]:
    """Build a later/test document (tag + payload) and classify entity/term first vs recur bytes."""
    doc = format_tag(tag) + payload
    cls = bytearray(len(doc))
    rshift = role << 4
    for i in range(TAG_LEN):
        cls[i] = CLS_TAG | rshift
    for i in range(TAG_LEN, len(doc)):
        cls[i] = CLS_BODY_SHARED | rshift
    seen: set[bytes] = set()
    for m in WORD_RE.finditer(payload):
        w = m.group(0).lower()
        if w in intro_vocab:
            c = CLS_BODY_RECUR if w in seen else CLS_BODY_FIRST
            seen.add(w)
            s0 = TAG_LEN + m.start()
            s1 = TAG_LEN + m.end()
            for i in range(s0, s1):
                cls[i] = c | rshift
    return doc, bytes(cls)


def build_schedule(
    schedule: str,
    K: int,
    n: int,
    E: int,
    C: int,
    tests_per_world: int,
    checkpoints: int,
    spacing: int,
    data_seed: int,
    blocked_cp_every: int = 1,
):
    """Exact port of `buildStream` from src/synth/worldstream.zig."""
    slots = [[0, w, k] for w in range(K) for k in range(n)]
    if schedule == "interleaved":
        # Deterministic shuffle keeping per-world k order
        rng = random.Random(mix64(data_seed ^ 0x5753_5348))
        rng.shuffle(slots)
        nxt = [0] * K
        for s in slots:
            s[2] = nxt[s[1]]
            nxt[s[1]] += 1
    elif schedule == "spaced":
        g = max(1, spacing)
        for s in slots:
            s[0] = s[1] * g + g * ((1 << min(s[2], 40)) - 1)
        slots.sort(key=lambda s: (s[0], s[1], s[2]))
    elif schedule != "blocked":
        raise ValueError(f"Unknown schedule: {schedule}")

    S0 = len(slots)
    dmax = max(DELAYS)
    span = (S0 - dmax) if S0 > dmax else S0
    docs = []
    e = 0
    for b in range(S0 + 1):
        while e < E and (2 * e + 1) * span // (2 * E) <= b:
            docs.append({
                "world": world_id(3, K + e),
                "widx": K + e,
                "world_kind": "episodic",
                "k": 0,
                "intro_doc": len(docs),
                "gap": 0,
            })
            e += 1
        if b == S0:
            break
        _, w, k = slots[b]
        docs.append({
            "world": world_id(3, w),
            "widx": w,
            "world_kind": "recurring",
            "k": k,
            "intro_doc": 0,
            "gap": 0,
        })

    intro_of: dict[int, int] = {}
    last_of: dict[int, int] = {}
    for i, d in enumerate(docs):
        wid = d["world"]
        if d["k"] == 0:
            intro_of[wid] = i
        d["intro_doc"] = intro_of[wid]
        if wid in last_of:
            d["gap"] = i - last_of[wid]
        last_of[wid] = i

    S = len(docs)
    events = []
    if schedule == "blocked":
        w_done = 0
        cp_every = max(1, blocked_cp_every)
        for i, d in enumerate(docs):
            is_w_end = (d["world_kind"] == "recurring" and d["k"] + 1 == n)
            if is_w_end:
                w_done += 1
            if i + 1 == S or (is_w_end and w_done % cp_every == 0):
                events.append((i, 0, "checkpoint", None, 0))
    else:
        n_cp = max(1, checkpoints)
        for c in range(n_cp):
            events.append(((c + 1) * S // n_cp - 1, 0, "checkpoint", None, 0))
    for i, d in enumerate(docs):
        if d["world_kind"] != "episodic":
            continue
        if i > 0:
            events.append((i - 1, 2, "pre", d["world"], 0))
        for dl in DELAYS:
            if i + dl < S:
                events.append((i + dl, 1, "delay", d["world"], dl))
    # Sort order matches EventKind enum in worldstream.zig: checkpoint=0, delay=1, pre=2
    events.sort(key=lambda x: (x[0], x[1]))
    dedup = []
    for ev in events:
        if dedup and ev[2] == "checkpoint" and dedup[-1][2] == "checkpoint" and dedup[-1][0] == ev[0]:
            continue
        dedup.append(ev)

    probes = []
    filler = C
    for i, d in enumerate(docs):
        if d["k"] != 0:
            continue
        for j in range(tests_per_world):
            tk = n + j if d["world_kind"] == "recurring" else 1 + j
            probes.append({
                "world": d["world"],
                "widx": d["widx"],
                "world_kind": d["world_kind"],
                "variant": "ctx",
                "test_k": tk,
                "prefix_world": d["world"],
                "prefix_filler": None,
                "intro_doc": i,
            })
            probes.append({
                "world": d["world"],
                "widx": d["widx"],
                "world_kind": d["world_kind"],
                "variant": "after",
                "test_k": tk,
                "prefix_world": world_id(4, filler),
                "prefix_filler": filler - C,
                "intro_doc": i,
            })
            filler += 1
    for c in range(C):
        wid = world_id(4, c)
        for j in range(tests_per_world):
            tk = 1 + j
            probes.append({
                "world": wid,
                "widx": c,
                "world_kind": "control",
                "variant": "ctx_control",
                "test_k": tk,
                "prefix_world": wid,
                "prefix_filler": None,
                "intro_doc": None,
            })
            probes.append({
                "world": wid,
                "widx": c,
                "world_kind": "control",
                "variant": "never",
                "test_k": tk,
                "prefix_world": world_id(4, filler),
                "prefix_filler": filler - C,
                "intro_doc": None,
            })
            filler += 1
    return docs, dedup, probes


def main():
    ap = argparse.ArgumentParser(description="Build N6/N11 natural-text WorldStream package from WikiText-103 or English Wikipedia.")
    ap.add_argument("--out", required=True, help="Output package directory (e.g. data/nt-wiki)")
    ap.add_argument("--source", choices=["wikitext103", "enwiki", "arxiv", "code", "books"], default="wikitext103", help="Corpus source (default: wikitext103)")
    ap.add_argument("--input-txt", default=None, help="Optional local WikiText-formatted text file (skips download)")
    ap.add_argument("--input-parquet", default=None, help="Optional local directory of Wikipedia parquet shards (for --source enwiki)")
    ap.add_argument("--target-articles", type=int, default=265000, help="Target unique multi-chunk articles for --source enwiki")
    ap.add_argument("--shard-offset", type=int, default=0, help="Starting offset in the 41-shard enwiki permutation (e.g. 20 for disjoint stress streams)")
    ap.add_argument("--unique-train", action="store_true", help="Sample train ctx articles without replacement (auto-enabled for enwiki)")
    ap.add_argument("--cache-dir", default="data/_cache_wt103", help="Parquet download cache directory")
    ap.add_argument("--doc-len", type=int, default=2048, help="Single document length in bytes (window = 2 * doc_len)")
    ap.add_argument("--train-windows", type=int, default=98304, help="Number of 2-doc training windows")
    ap.add_argument("--val-pairs", type=int, default=128, help="Number of paired (ctx, never) val windows")
    ap.add_argument("--worlds", type=int, default=64, help="Recurring stream worlds")
    ap.add_argument("--docs-per-world", type=int, default=8, help="Stream docs per recurring world")
    ap.add_argument("--episodic", type=int, default=32, help="Episodic stream worlds")
    ap.add_argument("--controls", type=int, default=16, help="Never-introduced control worlds")
    ap.add_argument("--tests-per-world", type=int, default=4, help="Held-out test chunks per stream/control world")
    ap.add_argument("--blocked-cp-every", type=int, default=1, help="Emit blocked checkpoint every N recurring worlds")
    ap.add_argument("--schedules", default="blocked,interleaved,spaced", help="Comma-separated stream schedules")
    ap.add_argument("--data-seed", type=int, default=1, help="Eval stream partition seed (1 = main eval, 2 = tuning)")
    ap.add_argument("--stream-only", action="store_true", help="Write tiny train/val stubs (for tuning stream)")
    ap.add_argument("--stopwords", type=int, default=500, help="Top-N frequent English words treated as body_shared")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    N = args.doc_len
    T = 2 * N
    payload_len = N - TAG_LEN

    need_rec = args.docs_per_world + args.tests_per_world  # 12 chunks (~24.5 KiB)
    need_ep = 1 + args.tests_per_world  # 5 chunks (~10.2 KiB)

    if args.source == "enwiki":
        in_pq = Path(args.input_parquet) if args.input_parquet else None
        chunked = load_enwiki_chunked(
            Path(args.cache_dir),
            payload_len=payload_len,
            need_rec=need_rec,
            target_articles=args.target_articles,
            input_parquet_dir=in_pq,
            shard_offset=args.shard_offset,
            min_long_needed=max(1024, 2 * args.worlds),
        )
        print(f"Loaded & chunked {len(chunked)} unique enwiki articles in {time.time() - t0:.1f}s (payload {payload_len} B)")
    elif args.source in ("arxiv", "code", "books"):
        chunked = load_hf_ood_chunked(
            args.source,
            Path(args.cache_dir),
            payload_len=payload_len,
            need_rec=need_rec,
            target_articles=args.target_articles,
            shard_offset=args.shard_offset,
            min_long_needed=max(600, 2 * args.worlds + 64),
        )
        print(f"Loaded & chunked {len(chunked)} unique {args.source} documents in {time.time() - t0:.1f}s (payload {payload_len} B)")
    else:
        if args.input_txt:
            print(f"Reading local WikiText file: {args.input_txt}")
            with open(args.input_txt, "r", encoding="utf-8", errors="ignore") as f:
                articles = parse_wikitext_lines(f)
        else:
            articles = load_wikitext103(Path(args.cache_dir))

        print(f"Parsed {len(articles)} articles (>= 4.2 KiB) in {time.time() - t0:.1f}s")

        # Pre-chunk every article cleanly (zero padding!)
        chunked = []
        for title, raw in articles:
            ch = slice_chunks(raw, payload_len)
            if len(ch) >= 2:
                chunked.append((title, ch))
        print(f"Chunked {len(chunked)} multi-chunk articles (payload {payload_len} B)")

    # Deterministic master partition (fixed seed 42): strictly disjoint pools across train, val, and eval seeds
    master_rng = random.Random(42)
    master_rng.shuffle(chunked)

    long_arts = [a for a in chunked if len(a[1]) >= need_rec]
    used_ids: set[int] = set()

    # Reserve 2 disjoint eval slots (data_seed=1 and data_seed=2) so tune and eval never overlap train OR each other
    n_eval_slots = 2
    slot_idx = (args.data_seed - 1) % n_eval_slots
    if len(long_arts) < n_eval_slots * args.worlds:
        raise RuntimeError(f"Need {n_eval_slots * args.worlds} articles with >= {need_rec} chunks, found {len(long_arts)}")

    eval_rec_slots = [long_arts[s * args.worlds : (s + 1) * args.worlds] for s in range(n_eval_slots)]
    for grp in eval_rec_slots:
        for a in grp:
            used_ids.add(id(a))

    med_arts = [a for a in chunked if id(a) not in used_ids and len(a[1]) >= need_ep]
    per_slot_med = args.episodic + args.controls
    if len(med_arts) < n_eval_slots * per_slot_med:
        raise RuntimeError(f"Need {n_eval_slots * per_slot_med} articles with >= {need_ep} chunks, found {len(med_arts)}")

    eval_ep_slots = []
    eval_ctrl_slots = []
    for s in range(n_eval_slots):
        base_m = s * per_slot_med
        ep_s = med_arts[base_m : base_m + args.episodic]
        ct_s = med_arts[base_m + args.episodic : base_m + per_slot_med]
        eval_ep_slots.append(ep_s)
        eval_ctrl_slots.append(ct_s)
        for a in ep_s + ct_s:
            used_ids.add(id(a))

    # Reserve filler prefixes for eval slots + val pool
    n_fillers_needed = (args.worlds + args.episodic + args.controls) * args.tests_per_world
    rem_arts = [a for a in chunked if id(a) not in used_ids]
    n_val_needed = args.val_pairs * 2
    total_reserved = n_eval_slots * n_fillers_needed + n_val_needed
    if len(rem_arts) < total_reserved + 16:
        raise RuntimeError(f"Not enough remaining articles for fillers + val + train: {len(rem_arts)} < {total_reserved + 16}")

    eval_filler_slots = [rem_arts[s * n_fillers_needed : (s + 1) * n_fillers_needed] for s in range(n_eval_slots)]
    off = n_eval_slots * n_fillers_needed
    val_pool = rem_arts[off : off + n_val_needed]
    train_pool = rem_arts[off + n_val_needed :]

    rec_arts = eval_rec_slots[slot_idx]
    ep_arts = eval_ep_slots[slot_idx]
    ctrl_arts = eval_ctrl_slots[slot_idx]
    filler_arts = eval_filler_slots[slot_idx]

    print(
        f"Disjoint partition (slot {slot_idx + 1}/{n_eval_slots}): "
        f"train={len(train_pool)} arts, val={len(val_pool)} arts, "
        f"stream={len(rec_arts)} rec + {len(ep_arts)} ep + {len(ctrl_arts)} ctrl + {len(filler_arts)} fillers"
    )

    # Compute top-N common English stopwords strictly from train_pool (zero eval leakage!)
    wc: collections.Counter[bytes] = collections.Counter()
    for _, chs in train_pool[: min(4000, len(train_pool))]:
        for c in chs[:3]:
            for m in WORD_RE.finditer(c):
                w = m.group(0).lower()
                if len(w) >= 4:
                    wc[w] += 1
    stopwords = {w for w, _ in wc.most_common(args.stopwords)}
    print(f"Computed {len(stopwords)} stopwords from train_pool (e.g. {[w.decode() for w, _ in wc.most_common(8)]})")

    # ---- Write train.bytes ----
    n_train_win = 8 if args.stream_only else args.train_windows
    tr_rng = random.Random(mix64(args.data_seed ^ 0x747261696E))
    use_unique = args.unique_train or (args.source == "enwiki")
    ctx_count = 0
    ctx_articles_used: set[int] = set()
    if use_unique:
        ctx_perm = list(range(len(train_pool)))
        tr_rng.shuffle(ctx_perm)
        ctx_cur = 0
        non_perm = list(range(len(train_pool)))
        tr_rng.shuffle(non_perm)
        non_cur = 0
    with open(out_dir / "train.bytes", "wb") as f_tr:
        for wi in range(n_train_win):
            if not use_unique:
                a_idx = tr_rng.randrange(len(train_pool))
                is_ctx = tr_rng.random() < 0.5
            else:
                is_ctx = tr_rng.random() < 0.5
                if is_ctx:
                    if ctx_cur >= len(ctx_perm):
                        tr_rng.shuffle(ctx_perm)
                        ctx_cur = 0
                    a_idx = ctx_perm[ctx_cur]
                    ctx_cur += 1
                else:
                    if non_cur >= len(non_perm):
                        tr_rng.shuffle(non_perm)
                        non_cur = 0
                    a_idx = non_perm[non_cur]
                    non_cur += 1
            _, ch_a = train_pool[a_idx]
            if is_ctx:
                ctx_count += 1
                ctx_articles_used.add(a_idx)
                tag_a = world_tag(world_id(0, wi % SET_SIZE), args.data_seed)
                k_test = 1 + tr_rng.randrange(len(ch_a) - 1)
                f_tr.write(format_tag(tag_a) + ch_a[0])
                f_tr.write(format_tag(tag_a) + ch_a[k_test])
            else:
                b_idx = tr_rng.randrange(len(train_pool))
                if b_idx == a_idx:
                    b_idx = (b_idx + 1) % len(train_pool)
                _, ch_b = train_pool[b_idx]
                tag_a = world_tag(world_id(0, (2 * wi) % SET_SIZE), args.data_seed)
                tag_b = world_tag(world_id(0, (2 * wi + 1) % SET_SIZE), args.data_seed)
                k_test = 1 + tr_rng.randrange(len(ch_b) - 1)
                f_tr.write(format_tag(tag_a) + ch_a[0])
                f_tr.write(format_tag(tag_b) + ch_b[k_test])
    if not args.stream_only:
        print(
            f"train: {n_train_win} windows ({ctx_count} ctx, "
            f"{len(ctx_articles_used)} unique ctx articles / {len(train_pool)} pool)"
        )

    # ---- Write paired val.{bytes,cls,nll} ----
    n_val_pairs = 4 if args.stream_only else args.val_pairs
    val_bytes = bytearray()
    val_cls = bytearray()
    first_bytes_tot = 0
    recur_bytes_tot = 0
    body_bytes_tot = 0
    for j in range(n_val_pairs):
        _, ch_v = val_pool[j]
        _, ch_f = val_pool[args.val_pairs + j]
        tag_v = world_tag(world_id(1, 2 * j), args.data_seed)
        tag_f = world_tag(world_id(1, 2 * j + 1), args.data_seed)
        iv = extract_intro_vocab(ch_v[0], stopwords)
        test_payload = ch_v[1]
        # Window 2j: ctx [intro_v, test_v]
        p_b, p_c = make_intro_doc(tag_v, ch_v[0], ROLE_PREFIX)
        t_b, t_c = make_later_doc(tag_v, test_payload, iv, ROLE_CTX)
        val_bytes.extend(p_b)
        val_bytes.extend(t_b)
        val_cls.extend(p_c)
        val_cls.extend(t_c)
        # Window 2j+1: never [intro_f, IDENTICAL test_v]
        pf_b, pf_c = make_intro_doc(tag_f, ch_f[0], ROLE_PREFIX)
        tn_b, tn_c = make_later_doc(tag_v, test_payload, iv, ROLE_NEVER)
        val_bytes.extend(pf_b)
        val_bytes.extend(tn_b)
        val_cls.extend(pf_c)
        val_cls.extend(tn_c)
        for cbyte in t_c[TAG_LEN:]:
            ck = cbyte & 15
            body_bytes_tot += 1
            if ck == CLS_BODY_FIRST:
                first_bytes_tot += 1
            elif ck == CLS_BODY_RECUR:
                recur_bytes_tot += 1

    (out_dir / "val.bytes").write_bytes(val_bytes)
    (out_dir / "val.cls").write_bytes(val_cls)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(val_bytes)))
    print(
        f"val: {2 * n_val_pairs} paired windows; test body share: "
        f"body_first={100 * first_bytes_tot / max(1, body_bytes_tot):.2f}%, "
        f"body_recur={100 * recur_bytes_tot / max(1, body_bytes_tot):.2f}%"
    )

    # Precompute intro vocab for all stream & control worlds
    stream_arts = rec_arts + ep_arts
    stream_vocabs = [extract_intro_vocab(a[1][0], stopwords) for a in stream_arts]
    ctrl_vocabs = [extract_intro_vocab(a[1][0], stopwords) for a in ctrl_arts]

    # ---- Write evaluation streams, probes, and events ----
    schedules = [s.strip() for s in args.schedules.split(",") if s.strip()]
    stream_meta = {}
    for sch in schedules:
        docs, events, probes = build_schedule(
            sch,
            args.worlds,
            args.docs_per_world,
            args.episodic,
            args.controls,
            args.tests_per_world,
            checkpoints=16,
            spacing=4,
            data_seed=args.data_seed,
            blocked_cp_every=args.blocked_cp_every,
        )
        s_bytes = bytearray()
        s_cls = bytearray()
        doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,bits\n"]
        for i, d in enumerate(docs):
            widx = d["widx"]
            wid = d["world"]
            tg = world_tag(wid, args.data_seed)
            _, chs = stream_arts[widx]
            k = d["k"]
            if k == 0:
                db, dc = make_intro_doc(tg, chs[0], ROLE_STREAM_INTRO)
            else:
                db, dc = make_later_doc(tg, chs[k], stream_vocabs[widx], ROLE_STREAM_LATER)
            s_bytes.extend(db)
            s_cls.extend(dc)
            doc_csv.append(f"{i},{wid},{d['world_kind']},{k},{d['intro_doc']},{d['gap']},{tg:06d},0.000000\n")

        (out_dir / f"stream_{sch}.bytes").write_bytes(s_bytes)
        (out_dir / f"stream_{sch}.cls").write_bytes(s_cls)
        (out_dir / f"stream_{sch}.nll").write_bytes(b"\x00" * (4 * len(s_bytes)))
        (out_dir / f"stream_{sch}.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

        p_bytes = bytearray()
        p_cls = bytearray()
        p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
        for pi, p in enumerate(probes):
            wid = p["world"]
            widx = p["widx"]
            tg = world_tag(wid, args.data_seed)
            pwid = p["prefix_world"]
            ptg = world_tag(pwid, args.data_seed)
            var = p["variant"]
            if p["world_kind"] == "control":
                _, test_chs = ctrl_arts[widx]
                iv = ctrl_vocabs[widx]
            else:
                _, test_chs = stream_arts[widx]
                iv = stream_vocabs[widx]
            test_payload = test_chs[p["test_k"]]
            if p["prefix_filler"] is None:
                pref_payload = test_chs[0]
            else:
                _, f_chs = filler_arts[p["prefix_filler"]]
                pref_payload = f_chs[0]

            role = ROLE_CTX if var in ("ctx", "ctx_control") else (ROLE_AFTER if var == "after" else ROLE_NEVER)
            pb, pc = make_intro_doc(ptg, pref_payload, ROLE_PREFIX)
            tb, tc = make_later_doc(tg, test_payload, iv, role)
            p_bytes.extend(pb)
            p_bytes.extend(tb)
            p_cls.extend(pc)
            p_cls.extend(tc)
            intro_str = "" if p["intro_doc"] is None else str(p["intro_doc"])
            p_csv.append(
                f"{pi},{wid},{p['world_kind']},{var},{p['test_k']},{pwid},{intro_str},{tg:06d},{ptg:06d},0.000000,0.000000\n"
            )

        (out_dir / f"probe_{sch}.bytes").write_bytes(p_bytes)
        (out_dir / f"probe_{sch}.cls").write_bytes(p_cls)
        (out_dir / f"probe_{sch}.nll").write_bytes(b"\x00" * (4 * len(p_bytes)))
        (out_dir / f"probe_{sch}.csv").write_text("".join(p_csv), encoding="utf-8", newline="\n")

        ev_csv = ["event,after_doc,kind,world,delay\n"]
        for ei, (after_doc, _, kind, wid, delay) in enumerate(events):
            w_s = "" if wid is None else str(wid)
            d_s = "" if kind != "delay" else str(delay)
            ev_csv.append(f"{ei},{after_doc},{kind},{w_s},{d_s}\n")
        (out_dir / f"events_{sch}.csv").write_text("".join(ev_csv), encoding="utf-8", newline="\n")
        stream_meta[sch] = {"docs": len(docs), "probes": len(probes), "events": len(events)}

    # ---- Write summary.json compatible with train.zig & online.zig ----
    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": {"enwiki": "enwiki2023", "wikitext103": "wikitext103", "arxiv": "arxiv", "code": "code_py", "books": "pg19_books"}[args.source],
        "model_seed": 1,
        "data_seed": args.data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": 0.5,
        "unique_train_pool": len(train_pool),
        "unique_ctx_articles": len(ctx_articles_used),
        "tag_len": TAG_LEN,
        "stopwords": args.stopwords,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "splits": {
            "train": {
                "docs": n_train_win,
                "windows": n_train_win,
                "ctx_windows": ctx_count,
                "paired": False,
                "bytes": n_train_win * T,
                "true_bpb": 0.0,
            },
            "val": {
                "docs": 2 * n_val_pairs,
                "windows": 2 * n_val_pairs,
                "paired": True,
                "bytes": len(val_bytes),
                "true_bpb": 0.0,
                "body_first_share": first_bytes_tot / max(1, body_bytes_tot),
                "body_recur_share": recur_bytes_tot / max(1, body_bytes_tot),
            },
        },
        "streams": stream_meta,
        "sample_stream_titles": [a[0] for a in rec_arts[:8]],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote natural-text WorldStream package to {out_dir} in {time.time() - t0:.1f}s")
    print(f"Sample held-out stream articles: {summary['sample_stream_titles'][:5]}")


if __name__ == "__main__":
    main()
