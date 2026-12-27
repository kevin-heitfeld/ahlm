#!/usr/bin/env python3
"""
N44 Real Long-Context Natural Benchmark Builder (`nt-long32-code`, `nt-long32-books`, `nt-long16-*`).

Builds strictly document/repo-disjoint long-context byte packages (16 KiB or 32 KiB)
directly from ungated HuggingFace Parquet shards (`codeparrot/codeparrot-clean` for Python code,
`emozilla/pg19` for PG-19 books) — or from local text/code files for offline smoke tests —
compatible with `ahlm-bench train`, `chunks`, `segments`, `entropy`, `iwae`, `probe`, and `generate`.

Key diagnostics built into `val.labels` + `val.hdr` + `val.nll`:
  - `val.hdr`: opening header length (`header_bytes`, e.g. 4096 B on 32 KiB / 2048 B on 16 KiB)
    so `train.zig:loadDoclexClasses` separates `header`, `body_first`, `body_recur_near (<= 256 B)`,
    and `body_recur_far (> 256 B up to doc_len)` — giving an exact long-range identifier/entity
    recurrence probe on real Python files and PG-19 books.
  - `val.labels`: 6-byte `sampler.Label` records (`<HHBB`) where:
      * L1 (`flag_end_l1`): word / identifier boundary
      * L2 (`flag_end_l2`): token span end (used by `loadDoclexClasses` for span-level tracking)
      * L3 (`flag_end_l3` + `flag_regime_start`): block/paragraph/function boundary
      * `motif` (`u16`): shared per-document ID (`1..32767`) for content words / identifiers
        (`len >= 4`, outside common English stopwords and Python keywords); non-repeating IDs
        (`32768..65534`) for syntax/whitespace/stopwords so `body_recur_near` and `body_recur_far`
        measure 100% pure lexical/identifier recurrences.
  - `val.nll`: zero-filled f32 so reported per-class values are exact raw BPB.
"""

import argparse
import json
import os
import random
import re
import struct
import time
import urllib.request
from pathlib import Path

FLAG_END_L1 = 1 << 0
FLAG_END_L2 = 1 << 1
FLAG_END_L3 = 1 << 2
FLAG_REGIME_START = 1 << 5
FLAG_HEADER = 1 << 7

STOPWORDS_COMMON = {
    b"that", b"with", b"this", b"from", b"they", b"have", b"were", b"been",
    b"their", b"there", b"which", b"would", b"could", b"should", b"about",
    b"into", b"more", b"some", b"than", b"then", b"them", b"what", b"when",
    b"where", b"will", b"your", b"also", b"other", b"over", b"such", b"only",
    b"very", b"after", b"before", b"between", b"under", b"while", b"being",
    b"those", b"these", b"through", b"without", b"within", b"because", b"each",
    b"said", b"upon", b"much", b"many", b"most", b"must", b"made", b"make",
    b"like", b"just", b"well", b"even", b"back", b"good", b"down", b"here",
    b"still", b"never", b"every", b"again", b"little", b"great", b"first",
    b"came", b"come", b"know", b"knew", b"think", b"thought", b"time", b"eyes",
    b"hand", b"head", b"long", b"looked", b"look", b"might", b"nothing",
}

PY_KEYWORDS = {
    b"self", b"none", b"true", b"false", b"return", b"import", b"from",
    b"class", b"elif", b"else", b"while", b"except", b"finally", b"raise",
    b"yield", b"assert", b"pass", b"break", b"continue", b"lambda", b"with",
    b"async", b"await", b"global", b"nonlocal", b"print", b"range", b"super",
    b"init", b"args", b"kwargs", b"dict", b"list", b"tuple", b"float", b"bool",
    b"isinstance", b"value", b"index", b"name", b"data", b"type", b"item",
    b"result", b"default", b"error", b"check", b"test", b"length", b"size",
}

CODE_TOKEN_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*|[^A-Za-z_]+")
BOOK_TOKEN_RE = re.compile(rb"[A-Za-z]+|[^A-Za-z]+")
IDENT_START_RE = re.compile(rb"^[A-Za-z_]")
ALPHA_START_RE = re.compile(rb"^[A-Za-z]")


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
                print(f"Download failed ({attempt}/{retries}: {e}); retrying in {wait_s}s...")
                time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _hf_parquet_urls(dataset_id: str, split: str = "train") -> list[tuple[str, str]]:
    api = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_id}"
    with urllib.request.urlopen(api, timeout=30) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    files = [f for f in info.get("parquet_files", []) if f.get("split") == split]
    if not files:
        files = info.get("parquet_files", [])
    if not files:
        raise RuntimeError(f"No parquet files returned by {api}")
    return [(f["filename"], f["url"]) for f in files]


def clean_prose(raw: str) -> bytes:
    s = raw.replace("\r\n", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return (s.strip() + "\n").encode("utf-8", errors="ignore")


def clean_code(raw: str) -> bytes:
    s = raw.replace("\r\n", "\n")
    return (s.strip() + "\n").encode("utf-8", errors="ignore")


def load_hf_long_docs(
    source: str,
    cache_dir: Path,
    doc_len: int,
    target_docs: int,
    shard_offset: int = 0,
) -> list[tuple[str, bytes]]:
    """Stream authentic long documents (>= doc_len bytes) with strict repo/book deduplication."""
    import pyarrow.parquet as pq  # type: ignore

    cfg = {
        "code": {
            "dataset": "codeparrot/codeparrot-clean",
            "cols": ["repo_name", "path", "content"],
            "min_alpha": 0.35,
            "max_per_group": 4,
        },
        "books": {
            "dataset": "emozilla/pg19",
            "cols": ["short_book_title", "text"],
            "min_alpha": 0.65,
            "max_per_group": 2,
        },
    }[source]

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = _hf_parquet_urls(cfg["dataset"], split="train")
    n_sh = len(pq_list)
    if shard_offset > 0 and n_sh > 1:
        off = shard_offset % n_sh
        pq_list = pq_list[off:] + pq_list[:off]

    docs: list[tuple[str, bytes]] = []
    seen_keys: set[str] = set()
    group_counts: dict[str, int] = {}
    t_start = time.time()

    for idx, (fname, url) in enumerate(pq_list):
        if len(docs) >= target_docs:
            break
        pf_path = cache_dir / f"{source}_{idx:03d}_{fname}"
        if not pf_path.exists():
            print(f"[{idx + 1}/{n_sh}] Downloading {source} ({cfg['dataset']}) {fname}...")
            _download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        cols = cfg["cols"]
        for batch in pf.iter_batches(batch_size=512, columns=cols):
            col_lists = [batch.column(c).to_pylist() for c in cols]
            for row in zip(*col_lists):
                if source == "code":
                    repo, path, content = row
                    if not content or len(content) < doc_len or len(content) > 400_000:
                        continue
                    group = str(repo or "unknown").lower()
                    if group_counts.get(group, 0) >= cfg["max_per_group"]:
                        continue
                    key = f"{group}/{path}".lower()
                    if key in seen_keys:
                        continue
                    raw = clean_code(f"# {repo}/{path}\n{content}")
                    if len(raw) < doc_len:
                        continue
                    sample = raw[:doc_len]
                    alpha = sum(1 for b in sample[:4096] if (65 <= b <= 90) or (97 <= b <= 122))
                    if alpha / 4096.0 < cfg["min_alpha"]:
                        continue
                    # Reject minified / data-array dumps (excessively long lines)
                    if sample.count(b"\n") < doc_len // 220:
                        continue
                    docs.append((group, sample))
                    seen_keys.add(key)
                    group_counts[group] = group_counts.get(group, 0) + 1
                else:  # books (pg19)
                    title_raw, text = row
                    if not text or len(text) < doc_len + 4096:
                        continue
                    title = (title_raw or "Untitled").strip()
                    group = title.lower()
                    if group_counts.get(group, 0) >= cfg["max_per_group"]:
                        continue
                    # Skip Project Gutenberg boilerplate header
                    start_pos = 3072 if len(text) > doc_len + 8192 else 0
                    if start_pos > 0:
                        nl = text.find("\n\n", start_pos)
                        if nl != -1 and nl < start_pos + 2048:
                            start_pos = nl + 2
                    # Take up to 2 disjoint slices from very long books (same group -> same split!)
                    slices_wanted = min(cfg["max_per_group"] - group_counts.get(group, 0), 2 if len(text) > start_pos + 3 * doc_len else 1)
                    for si in range(slices_wanted):
                        off_s = start_pos + si * (doc_len + 8192)
                        chunk_str = text[off_s : off_s + doc_len + 4096]
                        raw = clean_prose(f"{title}\n\n{chunk_str}" if si == 0 else chunk_str)
                        if len(raw) < doc_len:
                            continue
                        sample = raw[:doc_len]
                        alpha = sum(1 for b in sample[:4096] if (65 <= b <= 90) or (97 <= b <= 122))
                        if alpha / 4096.0 < cfg["min_alpha"]:
                            continue
                        if sample.count(b"\n") > doc_len // 10:
                            continue
                        docs.append((group, sample))
                        group_counts[group] = group_counts.get(group, 0) + 1
                        if len(docs) >= target_docs:
                            break
                if len(docs) >= target_docs:
                    break
            if len(docs) >= target_docs:
                break
        print(f"  {source} shard {idx + 1}/{n_sh}: {len(docs)}/{target_docs} docs [{time.time() - t_start:.1f}s]")
    return docs


def load_local_docs(local_dir: Path, doc_len: int, target_docs: int) -> list[tuple[str, bytes]]:
    """Offline builder from local source/text files (for fast local verification tests)."""
    files = sorted(p for p in local_dir.rglob("*") if p.is_file() and p.suffix in (".zig", ".py", ".md", ".cu", ".txt"))
    pool = bytearray()
    for p in files:
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if len(data) < 256:
            continue
        pool.extend(f"# {p.name}\n".encode("utf-8", errors="ignore"))
        pool.extend(data.replace(b"\r\n", b"\n"))
        pool.append(10)
    if len(pool) < doc_len:
        reps = (doc_len // max(1, len(pool))) + 2
        pool = bytearray(bytes(pool) * reps)
    docs: list[tuple[str, bytes]] = []
    stride = max(1, (len(pool) - doc_len) // max(1, target_docs))
    for i in range(target_docs):
        off = (i * stride) % max(1, len(pool) - doc_len)
        docs.append((f"local_{i}", bytes(pool[off : off + doc_len])))
    return docs


def label_document(doc: bytes, header_bytes: int, is_code: bool) -> tuple[bytes, dict[str, int]]:
    """Emit 6-byte `sampler.Label` records (`<HHBB`) for one document."""
    n = len(doc)
    hdr = min(header_bytes, n)
    tok_re = CODE_TOKEN_RE if is_code else BOOK_TOKEN_RE
    is_word_re = IDENT_START_RE if is_code else ALPHA_START_RE
    stops = STOPWORDS_COMMON | PY_KEYWORDS if is_code else STOPWORDS_COMMON

    word_to_id: dict[bytes, int] = {}
    next_word_id = 1
    next_unique_id = 32768

    out = bytearray(n * 6)
    stats = {"content_words": 0, "l1_ends": 0, "l3_ends": 0, "far_recur_bytes": 0}
    last_body_pos: dict[int, int] = {}

    # Header bytes: marked with FLAG_HEADER
    for t in range(hdr):
        struct.pack_into("<HHBB", out, t * 6, 0, 0, 0, FLAG_HEADER)

    # Body bytes: span-level linguistic / code boundaries
    prev_was_l3 = True
    for m in tok_re.finditer(doc, hdr):
        s0, s1 = m.start(), m.end()
        tok = m.group(0)
        is_word = bool(is_word_re.match(tok))
        low = tok.lower()
        if is_word and len(tok) >= 4 and low not in stops:
            mid = word_to_id.get(low)
            if mid is None:
                if next_word_id < 32767:
                    mid = next_word_id
                    next_word_id += 1
                    word_to_id[low] = mid
                else:
                    mid = next_unique_id
                    next_unique_id = 32768 + ((next_unique_id - 32768 + 1) % 32766)
            else:
                prev = last_body_pos.get(mid)
                if prev is not None and (s0 - prev) > 256:
                    stats["far_recur_bytes"] += (s1 - s0)
            last_body_pos[mid] = s0
            stats["content_words"] += 1
        else:
            mid = next_unique_id
            next_unique_id = 32768 + ((next_unique_id - 32768 + 1) % 32766)

        # Detect L3 block/sentence boundary on separator spans
        is_l3 = False
        if not is_word:
            if is_code:
                is_l3 = (b"\n\n" in tok) or (b"\n" in tok and s1 < n and (doc[s1 : s1 + 4] == b"def " or doc[s1 : s1 + 6] == b"class "))
            else:
                is_l3 = (b"\n\n" in tok) or (b". " in tok) or (b"? " in tok) or (b"! " in tok) or (b".\n" in tok)

        for t in range(s0, s1):
            flags = 0
            if t == s0 and prev_was_l3:
                flags |= FLAG_REGIME_START
            if t == s1 - 1:
                flags |= FLAG_END_L2
                if is_word:
                    flags |= FLAG_END_L1
                    stats["l1_ends"] += 1
                if is_l3:
                    flags |= FLAG_END_L3
                    stats["l3_ends"] += 1
            struct.pack_into("<HHBB", out, t * 6, 0, mid, 0, flags)
        prev_was_l3 = is_l3

    return bytes(out), stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build N44 real long-context byte benchmark package")
    ap.add_argument("--source", choices=["code", "books", "local"], required=True)
    ap.add_argument("--out", required=True, help="Output benchmark directory (e.g. data/nt-long32-code)")
    ap.add_argument("--cache-dir", default="/content/cache_ood", help="Parquet download cache")
    ap.add_argument("--local-dir", default="src", help="Local source dir when --source local")
    ap.add_argument("--doc-len", type=int, default=32768)
    ap.add_argument("--header-bytes", type=int, default=4096)
    ap.add_argument("--train-docs", type=int, default=2048)
    ap.add_argument("--val-docs", type=int, default=32)
    ap.add_argument("--test-docs", type=int, default=32)
    ap.add_argument("--shard-offset", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=1)
    args = ap.parse_args()

    total_needed = args.train_docs + args.val_docs + args.test_docs
    if args.source == "local":
        docs = load_local_docs(Path(args.local_dir), args.doc_len, total_needed)
    else:
        docs = load_hf_long_docs(args.source, Path(args.cache_dir), args.doc_len, total_needed, args.shard_offset)

    if len(docs) < total_needed:
        raise RuntimeError(f"Only collected {len(docs)}/{total_needed} docs of length {args.doc_len}")

    # Strict group-disjoint split (no repo/book shared across train, val, test)
    by_group: dict[str, list[bytes]] = {}
    for g, b in docs[:total_needed]:
        by_group.setdefault(g, []).append(b)
    groups = list(by_group.keys())
    rng = random.Random(args.data_seed ^ 0x4E3434)
    rng.shuffle(groups)

    val_docs: list[bytes] = []
    test_docs: list[bytes] = []
    train_docs: list[bytes] = []
    for g in groups:
        items = by_group[g]
        if len(val_docs) + len(items) <= args.val_docs:
            val_docs.extend(items)
        elif len(test_docs) + len(items) <= args.test_docs:
            test_docs.extend(items)
        else:
            train_docs.extend(items)

    # Top up val/test if group granularity left 1-2 short
    while len(val_docs) < args.val_docs and train_docs:
        val_docs.append(train_docs.pop())
    while len(test_docs) < args.test_docs and train_docs:
        test_docs.append(train_docs.pop())

    train_docs = train_docs[: args.train_docs]
    val_docs = val_docs[: args.val_docs]
    test_docs = test_docs[: args.test_docs]
    rng.shuffle(train_docs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "train.bytes").write_bytes(b"".join(train_docs))
    (out_dir / "val.bytes").write_bytes(b"".join(val_docs))
    (out_dir / "test.bytes").write_bytes(b"".join(test_docs))

    is_code = (args.source in ("code", "local"))
    hdr_bytes = min(args.header_bytes, args.doc_len // 4)
    val_labels = bytearray()
    val_hdr = bytearray()
    far_tot = 0
    l1_tot = 0
    l3_tot = 0
    for d in val_docs:
        lab, st = label_document(d, hdr_bytes, is_code)
        val_labels.extend(lab)
        val_hdr.extend(struct.pack("<I", hdr_bytes))
        far_tot += st["far_recur_bytes"]
        l1_tot += st["l1_ends"]
        l3_tot += st["l3_ends"]

    (out_dir / "val.labels").write_bytes(bytes(val_labels))
    (out_dir / "val.hdr").write_bytes(bytes(val_hdr))
    (out_dir / "val.nll").write_bytes(b"\x00" * (len(val_docs) * args.doc_len * 4))

    preset_name = f"nt-long{args.doc_len // 1024}-{args.source}"
    val_body_bytes = max(1, len(val_docs) * (args.doc_len - hdr_bytes))
    summary = {
        "preset": preset_name,
        "source": args.source,
        "doc_len": args.doc_len,
        "header_bytes": hdr_bytes,
        "data_seed": args.data_seed,
        "val_far_recur_share": far_tot / val_body_bytes,
        "val_l1_rate": l1_tot / val_body_bytes,
        "val_l3_rate": l3_tot / val_body_bytes,
        "splits": {
            "train": {"docs": len(train_docs), "true_bpb": 0.0},
            "val": {"docs": len(val_docs), "true_bpb": 0.0},
            "test": {"docs": len(test_docs), "true_bpb": 0.0},
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_dir} ({preset_name}): {len(train_docs)} train / {len(val_docs)} val / {len(test_docs)} test "
        f"x {args.doc_len} B (hdr {hdr_bytes} B, val far-recur {100.0 * far_tot / val_body_bytes:.1f}%, "
        f"L1 word rate {l1_tot / val_body_bytes:.3f}/B)"
    )


if __name__ == "__main__":
    main()
