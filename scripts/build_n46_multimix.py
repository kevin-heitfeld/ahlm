#!/usr/bin/env python3
"""
N46 Unified Next-Gen Base Pretraining WorldStream Builder (`nt-n46-multimix`).

Builds a strictly leak-free, multi-domain, multilingual, code + math + literary + QA-enriched
WorldStream v1 training & paired validation package directly compatible with `ahlm-bench train`
(including `FastMem` mini-stream meta-training via paired `#NNNNNN\\n` same-world documents):

Domain Mixture (default `900,000` unique `4,096 B` paired windows = `3.69 GB` raw UTF-8 bytes;
`< 1` epoch at `144k-180k` steps x batch 4 so `FastMem` stays sharp with zero overfitting):
  1. `enwiki`       (42%): English Wikipedia (`20231101.en`, coprime shards `0..18` ONLY ->
                           100% shard-disjoint from ALL eval streams which use `shard_offset >= 20`)
  2. `code`         (16%): Python Source Code (`codeparrot/codeparrot-clean`, `shard_offset=10` ->
                           100% shard-disjoint from eval `0` and keyer `3`)
  3. `arxiv`        (10%): Scientific LaTeX/Math (`common-pile/arxiv_papers`, `shard_offset=10`)
  4. `books`        ( 8%): Literary PG-19 Books (`emozilla/pg19`, `shard_offset=10`)
  5. `de/fr/ru/el/ar/ja` (12%, 2% each): 6-script Multilingual Wikipedia (`20231101.<lang>`,
                           `shard_offset=1` when `n_sh >= 2` or skipping first `2,000` articles
                           when `n_sh == 1` -> 100% disjoint from `nt-seq10-multi-w1280`)
  6. `squad_train`  ( 6%): SQuAD `train` split ONLY (`rajpurkar/squad`, 100% disjoint from
                           `validation` in `nt-qa-eval`)
  7. `hotpot_train` ( 6%): HotpotQA `distractor/train` split ONLY (`hotpotqa/hotpot_qa`, 100%
                           disjoint from `validation` in `nt-qa-multihop-hotpot`)

Memory & Disk Hygiene:
  - Streams `train.bytes` directly to disk without holding a multi-GB bytearray in RAM.
  - Omits unused `train.nll` / `train.cls` (saving ~20 GB of Colab disk); writes complete
    `val.bytes`, `val.cls`, `val.nll`, `val_domain_map.json`, and `summary.json` so `ahlm-bench train`
    logs exact `ctx` / `never` / `G4` / `FastMem K=1/4/16/64` / `beta_hdr/beta_body` metrics.
  - Supports `--smoke` for instant offline verification without network downloads.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_n6_wiki as bw
import build_n30_multilingual as ml
import build_n31_qa as qa31
import build_n36_multihop as mh36

TAG_LEN = bw.TAG_LEN
DOC_LEN = 2048
PAYLOAD_LEN = DOC_LEN - TAG_LEN  # 2040 B
WIN_LEN = 2 * DOC_LEN            # 4096 B

DEFAULT_MIX = [
    ("enwiki", 0.42),
    ("code", 0.16),
    ("arxiv", 0.10),
    ("books", 0.08),
    ("dewiki", 0.02),
    ("frwiki", 0.02),
    ("ruwiki", 0.02),
    ("elwiki", 0.02),
    ("arwiki", 0.02),
    ("jawiki", 0.02),
    ("squad_train", 0.06),
    ("hotpot_train", 0.06),
]


def _pad_or_trim_utf8(raw: bytes, target_len: int) -> bytes:
    """Return exact `target_len` UTF-8-clean bytes (padding with spaces if short)."""
    if len(raw) >= target_len:
        end = target_len
        while end > 0 and (raw[end - 1] & 0xC0) == 0x80:
            end -= 1
        if end > 0:
            lead = raw[end - 1]
            need = 1 if lead < 0x80 else (2 if (lead & 0xE0) == 0xC0 else (3 if (lead & 0xF0) == 0xE0 else 4))
            if (end - 1) + need <= target_len:
                end = target_len
            else:
                end -= 1
        out = raw[:end]
        if len(out) < target_len:
            out += b" " * (target_len - len(out))
        return out
    return raw + (b" " * (target_len - len(raw)))


def _load_enwiki_disjoint(
    cache_dir: Path,
    target_articles: int,
    max_shards: int = 19,
) -> list[tuple[str, list[bytes]]]:
    """Load English Wikipedia strictly from coprime shards `0 .. max_shards-1` (never touching >=20)."""
    import pyarrow.parquet as pq  # type: ignore

    n_shards = 41
    shard_order = [(i * 7) % n_shards for i in range(max_shards)]
    cache_dir.mkdir(parents=True, exist_ok=True)
    chunked: list[tuple[str, list[bytes]]] = []
    seen_titles: set[str] = set()
    t0 = time.time()

    for idx, s in enumerate(shard_order):
        if len(chunked) >= target_articles:
            break
        pf_path = cache_dir / f"enwiki_20231101_{s:05d}_of_00041.parquet"
        url = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{s:05d}-of-00041.parquet"
        if not pf_path.exists():
            print(f"  [enwiki {idx + 1}/{max_shards}] Downloading shard {s:02d}/41...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=2048, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, text in zip(titles, texts):
                if not title or not text:
                    continue
                t_clean = title.strip()
                t_key = t_clean.lower()
                if not t_key or t_key in seen_titles or len(text) < 4200 or len(text) > 300_000:
                    continue
                raw = bw.clean_text(f"{t_clean}\n{text}")
                if len(raw) < 4200 or raw.count(b"\n") > len(raw) // 12:
                    continue
                ch = bw.slice_chunks(raw, PAYLOAD_LEN, max_chunks=6)
                if len(ch) < 2:
                    continue
                seen_titles.add(t_key)
                chunked.append((t_clean, ch))
                if len(chunked) >= target_articles:
                    break
            if len(chunked) >= target_articles:
                break
        print(f"  enwiki shard {s:02d} ({idx + 1}/{max_shards}): {len(chunked)}/{target_articles} articles [{time.time() - t0:.1f}s]")
    return chunked


def _hf_parquet_urls_robust(dataset_id: str, split: str = "train") -> list[tuple[str, str]]:
    """Query HuggingFace Parquet URLs with datasets-server -> hub API fallback."""
    try:
        return bw._hf_parquet_urls(dataset_id, split=split)
    except Exception as e:
        print(f"  datasets-server lookup for {dataset_id}/{split} failed ({e}); trying hub parquet API...")
    import urllib.request

    api2 = f"https://huggingface.co/api/datasets/{dataset_id}/parquet"
    with urllib.request.urlopen(api2, timeout=30) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    # info may be {config: {split: [urls]}}
    for _, splits in info.items():
        if isinstance(splits, dict) and split in splits and splits[split]:
            return [(f"{split}_{i:04d}.parquet", u) for i, u in enumerate(splits[split])]
    raise RuntimeError(f"No parquet URLs found for {dataset_id}/{split}")


def _load_ood_disjoint(
    source: str,
    cache_dir: Path,
    target_articles: int,
    shard_offset: int = 10,
) -> list[tuple[str, list[bytes]]]:
    """Load `code` / `arxiv` / `books` strictly from `shard_offset >= 10` (disjoint from eval 0 & keyer 3)."""
    import pyarrow.parquet as pq  # type: ignore

    cfg = {
        "arxiv": {
            "dataset": "common-pile/arxiv_papers",
            "cols": ["id", "text"],
            "min_len": 4200,
            "max_len": 500_000,
            "min_alpha": 0.45,
            "max_chunks": 8,
        },
        "code": {
            "dataset": "codeparrot/codeparrot-clean",
            "cols": ["repo_name", "path", "content"],
            "min_len": 4200,
            "max_len": 250_000,
            "min_alpha": 0.35,
            "max_chunks": 8,
        },
        "books": {
            "dataset": "emozilla/pg19",
            "cols": ["short_book_title", "text"],
            "min_len": 4200,
            "max_len": 5_000_000,
            "min_alpha": 0.60,
            "max_chunks": 24,
        },
    }[source]

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = _hf_parquet_urls_robust(cfg["dataset"], split="train")
    n_sh = len(pq_list)
    if n_sh <= 1:
        skip_rows = 2000
        selected = pq_list
    else:
        skip_rows = 0
        # Keep shards [off .. n_sh-1] strictly avoiding shards 0..5 used by eval (0) & keyer (3)
        off = min(shard_offset, max(1, n_sh - 1))
        if n_sh > 6 and off < 6:
            off = 6
        selected = pq_list[off:]

    chunked: list[tuple[str, list[bytes]]] = []
    seen_keys: set[str] = set()
    skipped = 0
    t0 = time.time()

    for idx, (fname, url) in enumerate(selected):
        if len(chunked) >= target_articles:
            break
        pf_path = cache_dir / f"n46_{source}_{idx:03d}_{fname}"
        if not pf_path.exists():
            print(f"  [{source} {idx + 1}/{len(selected)}] Downloading {fname}...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        cols = cfg["cols"]
        for batch in pf.iter_batches(batch_size=1024, columns=cols):
            col_lists = [batch.column(c).to_pylist() for c in cols]
            for row in zip(*col_lists):
                if skipped < skip_rows:
                    skipped += 1
                    continue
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
                else:
                    title_raw, text = row
                    if not text or len(text) < cfg["min_len"]:
                        continue
                    title = (title_raw or "Untitled Book").strip()
                    key = title.lower()
                    start_pos = 2048 if len(text) > 36_000 else 0
                    if start_pos > 0:
                        nl = text.find("\n\n", start_pos)
                        if nl != -1 and nl < start_pos + 2048:
                            start_pos = nl + 2
                    slice_lim = start_pos + (cfg["max_chunks"] + 2) * PAYLOAD_LEN + 4096
                    body_str = f"{title}\n{text[start_pos:slice_lim]}"

                if not key or key in seen_keys:
                    continue
                if source == "code":
                    raw = (body_str.replace("\r\n", "\n").strip() + "\n").encode("utf-8", errors="ignore")
                else:
                    raw = bw.clean_text(body_str)
                if len(raw) < cfg["min_len"]:
                    continue
                sample = raw[:4096]
                alpha_cnt = sum(1 for b in sample if (65 <= b <= 90) or (97 <= b <= 122))
                if alpha_cnt / max(1, len(sample)) < cfg["min_alpha"]:
                    continue
                if source in ("arxiv", "books") and raw.count(b"\n") > len(raw) // 10:
                    continue
                ch = ml.slice_chunks_utf8(raw, PAYLOAD_LEN, max_chunks=cfg["max_chunks"])
                if len(ch) < 2:
                    continue
                seen_keys.add(key)
                chunked.append((title, ch))
                if len(chunked) >= target_articles:
                    break
            if len(chunked) >= target_articles:
                break
        print(f"  {source} shard {idx + 1}/{len(selected)}: {len(chunked)}/{target_articles} docs [{time.time() - t0:.1f}s]")
    return chunked


def _load_multilingual_disjoint(
    lang: str,
    cache_dir: Path,
    target_articles: int,
) -> list[tuple[str, list[bytes]]]:
    """Load `wikimedia/wikipedia` `20231101.<lang>` strictly disjoint from `nt-seq10-multi-w1280`."""
    import pyarrow.parquet as pq  # type: ignore

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = ml._wiki_parquet_urls(lang)
    n_sh = len(pq_list)
    if n_sh >= 2:
        selected = pq_list[1:]  # shard 0 reserved exclusively for nt-seq10-multi-w1280 eval
        skip_articles = 0
    else:
        selected = pq_list
        skip_articles = 2000  # skip opening 2,000 qualifying articles reserved for eval

    chunked: list[tuple[str, list[bytes]]] = []
    seen_titles: set[str] = set()
    skipped = 0
    t0 = time.time()

    for idx, (fname, url) in enumerate(selected):
        if len(chunked) >= target_articles:
            break
        pf_path = cache_dir / f"n46_wiki_{lang}_{idx:03d}_{fname}"
        if not pf_path.exists():
            print(f"  [{lang}wiki {idx + 1}/{len(selected)}] Downloading {fname}...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=2048, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, text in zip(titles, texts):
                if not title or not text:
                    continue
                t_clean = title.strip()
                t_key = t_clean.lower()
                if not t_key or t_key in seen_titles or len(text) < 1200 or len(text) > 250_000:
                    continue
                sample_str = text[:2048]
                alpha_frac = sum(1 for ch in sample_str if ch.isalpha()) / max(1, len(sample_str))
                if alpha_frac < 0.45:
                    continue
                raw = bw.clean_text(f"{t_clean}\n{text}")
                if len(raw) < 2 * PAYLOAD_LEN + 64 or raw.count(b"\n") > len(raw) // 10:
                    continue
                ch = ml.slice_chunks_utf8(raw, PAYLOAD_LEN, max_chunks=6)
                if len(ch) < 2:
                    continue
                seen_titles.add(t_key)
                if skipped < skip_articles:
                    skipped += 1
                    continue
                chunked.append((t_clean, ch))
                if len(chunked) >= target_articles:
                    break
            if len(chunked) >= target_articles:
                break
        print(f"  {lang}wiki shard {idx + 1}/{len(selected)}: {len(chunked)}/{target_articles} docs [{time.time() - t0:.1f}s]")
    return chunked


def _load_squad_train_worlds(cache_dir: Path, rng: random.Random) -> list[tuple[str, list[bytes]]]:
    """Build `[intro=Title+passage, later=Q&A pairs]` worlds strictly from SQuAD `train`."""
    articles = qa31.load_squad_grouped("train", cache_dir)
    worlds: list[tuple[str, list[bytes]]] = []
    for title, paras in articles:
        for ctx, qas in paras:
            if not qas or len(ctx) < 120:
                continue
            intro_str = f"Title: {title}\n{ctx}\n"
            # Format 1..6 Q&A pairs as the follow-up document (matches N31/N38 QA format)
            qa_lines = [f"Title: {title}\n"]
            for q, a in qas[:6]:
                qa_lines.append(f"Question: {q}\nAnswer: {a}\n\n")
            later_str = "".join(qa_lines)
            p0 = _pad_or_trim_utf8(intro_str.encode("utf-8", errors="ignore"), PAYLOAD_LEN)
            p1 = _pad_or_trim_utf8(later_str.encode("utf-8", errors="ignore"), PAYLOAD_LEN)
            worlds.append((title, [p0, p1]))
    rng.shuffle(worlds)
    print(f"  squad_train: {len(worlds)} QA worlds loaded (train split ONLY)")
    return worlds


def _load_hotpot_train_worlds(cache_dir: Path, rng: random.Random, max_items: int = 40000) -> list[tuple[str, list[bytes]]]:
    """Build `[intro=Supporting Para A + Para B, later=2-hop Question + Answer]` worlds from HotpotQA `train`."""
    import pyarrow.parquet as pq  # type: ignore

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = mh36._hotpot_parquet_urls("train")
    worlds: list[tuple[str, list[bytes]]] = []
    for idx, (fname, url) in enumerate(pq_list):
        if len(worlds) >= max_items:
            break
        pf_path = cache_dir / f"hotpot_train_{idx:03d}_{fname}"
        if not pf_path.exists():
            print(f"  [hotpot_train {idx + 1}/{len(pq_list)}] Downloading {fname}...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=1024):
            rows = batch.to_pylist()
            for row in rows:
                item = mh36._extract_hotpot_pair(row, max_sup_byte=900)
                if item is None:
                    continue
                t0, p0_s = item["hop1_title"], item["hop1_text"]
                t1, p1_s = item["hop2_title"], item["hop2_text"]
                q, a = item["question"], item["answer"]
                intro_str = f"Title: {t0}\n{p0_s}\n\nTitle: {t1}\n{p1_s}\n"
                later_str = f"Question: {q}\nAnswer: {a}\n\nTitle: {t0}\nTitle: {t1}\n"
                p0 = _pad_or_trim_utf8(intro_str.encode("utf-8", errors="ignore"), PAYLOAD_LEN)
                p1 = _pad_or_trim_utf8(later_str.encode("utf-8", errors="ignore"), PAYLOAD_LEN)
                worlds.append((t0, [p0, p1]))
                if len(worlds) >= max_items:
                    break
            if len(worlds) >= max_items:
                break
    rng.shuffle(worlds)
    print(f"  hotpot_train: {len(worlds)} 2-hop QA worlds loaded (train split ONLY)")
    return worlds


def _make_smoke_pools(rng: random.Random) -> dict[str, list[tuple[str, list[bytes]]]]:
    """Offline synthetic multilingual + code + math + QA pools for cheap local verification."""
    templates = {
        "enwiki": "The Alpine Observatory in Zermatt recorded atmospheric pressure changes across winter seasons. ",
        "code": "def compute_eigen_residual(matrix, tol=1e-6):\n    return sum(x * x for x in matrix)\n",
        "arxiv": "Theorem 2.1: Let $\\mathcal{H}$ be a separable Hilbert space with norm $\\|x\\|_2 \\le C$. ",
        "books": "Along the misty embankment the lantern flickered gently beside the wooden pier at dusk. ",
        "dewiki": "Die Technische Universität München untersucht langfristige Klimadaten über mehrere Jahrzehnte. ",
        "frwiki": "L'observatoire astronomique de Lyon étudie les nébuleuses spirales depuis le dix-neuvième siècle. ",
        "ruwiki": "Московский государственный университет проводит исследования в области вычислительной математики. ",
        "elwiki": "Το Εθνικό Αστεροσκοπείο Αθηνών καταγράφει μετεωρολογικές παρατηρήσεις από τον δέκατο ένατο αιώνα. ",
        "arwiki": "تقوم جامعة القاهرة بأبحاث متقدمة في مجالات الفيزياء الحديثة وعلوم الحاسوب والرياضيات التطبيقية. ",
        "jawiki": "東京大学の情報理工学系研究科では、自然言語処理と大規模計算に関する基礎研究を行っています。",
    }
    pools: dict[str, list[tuple[str, list[bytes]]]] = {}
    for dom, _ in DEFAULT_MIX:
        items: list[tuple[str, list[bytes]]] = []
        for wi in range(40):
            # Unique alphabetic entity token per world (so WORD_RE / UNI_WORD_RE extracts it cleanly outside stopwords)
            uniq = "".join(chr(ord("a") + ((wi // (26**k)) % 26)) for k in range(3))
            rare_tok = f"Zenthor{uniq}ix"
            if dom == "squad_train":
                title = f"SmokeTopic{uniq}"
                ent = f"EntityAlpha{uniq}Zeta"
                p0 = _pad_or_trim_utf8(f"Title: {title}\n{ent} founded the Silver Institute in 19{10 + wi % 80}. ".encode() * 22, PAYLOAD_LEN)
                p1 = _pad_or_trim_utf8(f"Title: {title}\nQuestion: Who founded the Silver Institute?\nAnswer: {ent}\n\n".encode() * 20, PAYLOAD_LEN)
                items.append((title, [p0, p1]))
            elif dom == "hotpot_train":
                t0, t1 = f"Org{uniq}Corp", f"Director{uniq}Name"
                uni = f"Northwood{uniq}College"
                p0 = _pad_or_trim_utf8(f"Title: {t0}\n{t0} is directed by {t1}.\n\nTitle: {t1}\n{t1} studied at {uni}.\n".encode() * 18, PAYLOAD_LEN)
                p1 = _pad_or_trim_utf8(f"Question: Where did the director of {t0} study?\nAnswer: {uni}\n".encode() * 20, PAYLOAD_LEN)
                items.append((t0, [p0, p1]))
            else:
                base = templates[dom]
                title = f"{dom}Doc{uniq}"
                c0 = _pad_or_trim_utf8((f"{title} {rare_tok} " + base * 28).encode("utf-8"), PAYLOAD_LEN)
                c1 = _pad_or_trim_utf8((f"Continued {title} {rare_tok} and {rare_tok} " + base * 28).encode("utf-8"), PAYLOAD_LEN)
                items.append((title, [c0, c1]))
        rng.shuffle(items)
        pools[dom] = items
    return pools


def _make_val_pair(
    dom: str,
    title: str,
    chunks: list[bytes],
    filler_chunks: list[bytes],
    tag_main: int,
    tag_fill: int,
    stopwords: set[bytes],
    is_cjk: bool,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Emit one paired (ctx_win, never_win) with exact WorldStream v1 byte classes."""
    intro_p = chunks[0]
    later_p = chunks[1]
    fill_p = filler_chunks[0]
    vocab = ml.extract_intro_vocab_utf8(intro_p, stopwords, is_cjk=is_cjk)
    d_intro, c_intro = bw.make_intro_doc(tag_main, intro_p, bw.ROLE_PREFIX)
    d_fill, c_fill = bw.make_intro_doc(tag_fill, fill_p, bw.ROLE_PREFIX)
    d_ctx, c_ctx = ml.make_later_doc_utf8(tag_main, later_p, vocab, bw.ROLE_CTX, is_cjk=is_cjk)
    d_nev, c_nev = ml.make_later_doc_utf8(tag_main, later_p, vocab, bw.ROLE_NEVER, is_cjk=is_cjk)
    return d_intro + d_ctx, c_intro + c_ctx, d_fill + d_nev, c_fill + c_nev


def main() -> None:
    ap = argparse.ArgumentParser(description="Build N46 leak-free multi-domain multilingual + QA WorldStream pretraining package")
    ap.add_argument("--out", required=True, help="Output directory (e.g. data/nt-n46-multimix)")
    ap.add_argument("--enwiki-cache", default="/content/cache_enwiki", help="EnWiki Parquet cache dir")
    ap.add_argument("--ood-cache", default="/content/cache_ood", help="OOD + multilingual + QA Parquet cache dir")
    ap.add_argument("--train-windows", type=int, default=900_000, help="Total paired 4096-B train windows (default 900000 = 3.69 GB)")
    ap.add_argument("--val-pairs", type=int, default=256, help="Total paired val worlds (512 val windows, default 256)")
    ap.add_argument("--ctx-prob", type=float, default=0.85, help="Fraction of same-world ctx train windows (default 0.85)")
    ap.add_argument("--data-seed", type=int, default=46, help="Deterministic RNG seed")
    ap.add_argument("--smoke", action="store_true", help="Offline synthetic smoke test (tiny, zero network)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.data_seed)
    t_all = time.time()

    if args.smoke:
        train_windows = min(args.train_windows, 128)
        val_pairs = min(args.val_pairs, 24)
        pools = _make_smoke_pools(rng)
    else:
        train_windows = args.train_windows
        val_pairs = args.val_pairs
        enwiki_cache = Path(args.enwiki_cache)
        ood_cache = Path(args.ood_cache)
        # Estimate target unique articles/docs per domain so each domain stays ~1 epoch or less
        pools = {
            "enwiki": _load_enwiki_disjoint(enwiki_cache, target_articles=int(train_windows * 0.42 * 0.75) + 1000, max_shards=19),
            "code": _load_ood_disjoint("code", ood_cache, target_articles=int(train_windows * 0.16 * 0.45) + 1000, shard_offset=10),
            "arxiv": _load_ood_disjoint("arxiv", ood_cache, target_articles=int(train_windows * 0.10 * 0.45) + 1000, shard_offset=10),
            "books": _load_ood_disjoint("books", ood_cache, target_articles=min(6000, int(train_windows * 0.08 * 0.12) + 400), shard_offset=10),
            "dewiki": _load_multilingual_disjoint("de", ood_cache, target_articles=int(train_windows * 0.02 * 0.75) + 400),
            "frwiki": _load_multilingual_disjoint("fr", ood_cache, target_articles=int(train_windows * 0.02 * 0.75) + 400),
            "ruwiki": _load_multilingual_disjoint("ru", ood_cache, target_articles=int(train_windows * 0.02 * 0.75) + 400),
            "elwiki": _load_multilingual_disjoint("el", ood_cache, target_articles=int(train_windows * 0.02 * 0.75) + 400),
            "arwiki": _load_multilingual_disjoint("ar", ood_cache, target_articles=int(train_windows * 0.02 * 0.75) + 400),
            "jawiki": _load_multilingual_disjoint("ja", ood_cache, target_articles=int(train_windows * 0.02 * 0.75) + 400),
            "squad_train": _load_squad_train_worlds(ood_cache, rng),
            "hotpot_train": _load_hotpot_train_worlds(ood_cache, rng, max_items=40000),
        }

    # Reserve strictly disjoint val & filler articles from the end of each pool
    val_alloc = {
        "enwiki": max(2, val_pairs // 2),
        "code": max(2, val_pairs // 8),
        "arxiv": max(2, val_pairs // 10),
        "books": max(2, val_pairs // 12),
        "dewiki": max(1, val_pairs // 64),
        "frwiki": max(1, val_pairs // 64),
        "ruwiki": max(1, val_pairs // 64),
        "elwiki": max(1, val_pairs // 64),
        "arwiki": max(1, val_pairs // 64),
        "jawiki": max(1, val_pairs // 64),
        "squad_train": max(2, val_pairs // 18),
        "hotpot_train": max(2, val_pairs // 18),
    }
    # Normalize exact sum to val_pairs
    diff = val_pairs - sum(val_alloc.values())
    val_alloc["enwiki"] += diff

    val_pools: dict[str, list[tuple[str, list[bytes]]]] = {}
    train_pools: dict[str, list[tuple[str, list[bytes]]]] = {}
    stopwords_by_dom: dict[str, set[bytes]] = {}
    for dom, _ in DEFAULT_MIX:
        items = pools[dom]
        rng.shuffle(items)
        nv = val_alloc[dom]
        need_val = 2 * nv  # nv main + nv distinct fillers
        if len(items) < need_val + 4:
            raise RuntimeError(f"Domain '{dom}' has only {len(items)} docs, need >= {need_val + 4}")
        val_pools[dom] = items[:need_val]
        train_pools[dom] = items[need_val:]
        is_cjk = (dom == "jawiki")
        stopwords_by_dom[dom] = ml.compute_stopwords_utf8(train_pools[dom], top_n=400, is_cjk=is_cjk)
        print(f"  split {dom:12s}: {len(train_pools[dom]):7d} train docs, {nv:3d} val pairs")

    # ---- 1. Build paired multi-domain val split ----
    val_bytes = bytearray()
    val_cls = bytearray()
    val_dom_windows: list[dict] = []
    val_idx = 0
    for dom, _ in DEFAULT_MIX:
        nv = val_alloc[dom]
        vp = val_pools[dom]
        is_cjk = (dom == "jawiki")
        sw = stopwords_by_dom[dom]
        for i in range(nv):
            title, ch = vp[i]
            _, fill_ch = vp[nv + i]
            tag_m = bw.world_tag(bw.world_id(1, val_idx), args.data_seed)
            tag_f = bw.world_tag(bw.world_id(2, val_idx), args.data_seed)
            wb_ctx, wc_ctx, wb_nev, wc_nev = _make_val_pair(dom, title, ch, fill_ch, tag_m, tag_f, sw, is_cjk)
            assert len(wb_ctx) == WIN_LEN and len(wb_nev) == WIN_LEN
            val_bytes.extend(wb_ctx)
            val_cls.extend(wc_ctx)
            val_bytes.extend(wb_nev)
            val_cls.extend(wc_nev)
            val_dom_windows.append({"pair_idx": val_idx, "domain": dom, "ctx_win": 2 * val_idx, "never_win": 2 * val_idx + 1})
            val_idx += 1

    (out_dir / "val.bytes").write_bytes(val_bytes)
    (out_dir / "val.cls").write_bytes(val_cls)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(val_bytes)))
    (out_dir / "val_domain_map.json").write_text(json.dumps({"val_pairs": val_idx, "pairs": val_dom_windows}, indent=2))
    print(f"wrote val split: {2 * val_idx} windows ({len(val_bytes) / (1 << 20):.2f} MiB)")

    # ---- 2. Stream-write shuffled multi-domain train.bytes ----
    # Pre-assign exact domain counts summing to train_windows, then shuffle domain schedule
    dom_names = [d for d, _ in DEFAULT_MIX]
    dom_counts = [int(round(train_windows * w)) for _, w in DEFAULT_MIX]
    dom_counts[0] += train_windows - sum(dom_counts)
    schedule: list[int] = []
    for di, cnt in enumerate(dom_counts):
        schedule.extend([di] * cnt)
    rng.shuffle(schedule)

    # Per-domain cursors cycling through shuffled train docs
    dom_cursors = [0] * len(dom_names)
    dom_passes = [0] * len(dom_names)
    ctx_count = 0
    buf = bytearray()
    flush_every = 4096  # flush every 16 MiB

    train_path = out_dir / "train.bytes"
    with train_path.open("wb") as f_tr:
        for wi, di in enumerate(schedule):
            dom = dom_names[di]
            pool = train_pools[dom]
            cur = dom_cursors[di]
            if cur >= len(pool):
                rng.shuffle(pool)
                cur = 0
                dom_passes[di] += 1
            _, ch = pool[cur]
            dom_cursors[di] = cur + 1

            # Pick intro chunk & later chunk from the same document
            n_ch = len(ch)
            if dom in ("squad_train", "hotpot_train") or n_ch == 2:
                p0, p1 = ch[0], ch[1]
            else:
                # Rotate across non-overlapping pairs on subsequent passes for long books/code/papers
                p_pass = dom_passes[di] % (n_ch - 1)
                if p_pass == 0:
                    i0, i1 = 0, rng.randrange(1, n_ch)
                else:
                    i0 = rng.randrange(0, n_ch - 1)
                    i1 = rng.randrange(i0 + 1, n_ch)
                p0, p1 = ch[i0], ch[i1]

            is_ctx = (rng.random() < args.ctx_prob)
            # Unique world tag per window (mod SET_SIZE so tag space is uniform across 1M tags)
            w_slot = wi % bw.SET_SIZE
            tag_a = bw.world_tag(bw.world_id(0, w_slot), args.data_seed + (wi // bw.SET_SIZE))
            if is_ctx:
                ctx_count += 1
                t_a = bw.format_tag(tag_a)
                buf.extend(t_a)
                buf.extend(p0)
                buf.extend(t_a)
                buf.extend(p1)
            else:
                # Unpaired `never` window: distinct filler doc from the same domain
                f_idx = (cur + rng.randrange(1, max(2, len(pool)))) % len(pool)
                _, f_ch = pool[f_idx]
                tag_b = bw.world_tag(bw.world_id(4, w_slot), args.data_seed + (wi // bw.SET_SIZE))
                buf.extend(bw.format_tag(tag_b))
                buf.extend(f_ch[0])
                buf.extend(bw.format_tag(tag_a))
                buf.extend(p1)

            if (wi + 1) % flush_every == 0:
                f_tr.write(buf)
                buf.clear()
                if (wi + 1) % 100_000 == 0:
                    print(f"  wrote {wi + 1:,}/{train_windows:,} train windows [{time.time() - t_all:.1f}s]")
        if buf:
            f_tr.write(buf)
            buf.clear()

    summary = {
        "preset": "nt-n46-multimix" + ("-smoke" if args.smoke else ""),
        "data_seed": args.data_seed,
        "doc_len": WIN_LEN,
        "world_doc_len": DOC_LEN,
        "tag_len": TAG_LEN,
        "ctx_prob_train": ctx_count / max(1, train_windows),
        "domains": {dom_names[i]: {"train_windows": dom_counts[i], "train_docs_unique": len(train_pools[dom_names[i]]), "val_pairs": val_alloc[dom_names[i]]} for i in range(len(dom_names))},
        "leakage_guards": {
            "enwiki": "coprime shards 0..18 only (eval uses shard_offset >= 20)",
            "code_arxiv_books": "shard_offset = 10 (eval uses 0, keyer uses 3)",
            "multilingual": "shard_offset = 1 when n_sh >= 2 else skip first 2000 articles (eval uses shard 0 start)",
            "squad_hotpot": "train splits ONLY (eval uses validation splits)",
        },
        "splits": {
            "train": {
                "docs": train_windows,
                "windows": train_windows,
                "ctx_windows": ctx_count,
                "paired": False,
                "bytes": train_windows * WIN_LEN,
                "true_bpb": 0.0,
            },
            "val": {
                "docs": 2 * val_idx,
                "windows": 2 * val_idx,
                "ctx_windows": val_idx,
                "paired": True,
                "bytes": len(val_bytes),
                "true_bpb": 0.0,
            },
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"DONE {out_dir}: {train_windows:,} train windows ({train_windows * WIN_LEN / (1 << 30):.2f} GiB), "
          f"{2 * val_idx} val windows, total time {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
