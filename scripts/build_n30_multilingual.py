#!/usr/bin/env python3
"""
N30 Sequential 10-Domain Multilingual & Cross-Script Lifelong WorldStream Builder
(`nt-seq10-multi-w1280`).

Exploits AHLM's tokenizer-free raw UTF-8 byte architecture (`V = 256`) by chaining
10 completely distinct authentic domains spanning 6 UTF-8 scripts + technical/literary English:
  1.  enwiki — English Wikipedia      (Latin, in-distribution baseline, shard-offset 20)
  2.  arxiv  — Scientific LaTeX/Math  (`common-pile/arxiv_papers`)
  3.  code   — Python Source Code     (`codeparrot/codeparrot-clean`)
  4.  books  — Literary PG-19 Books   (`emozilla/pg19`)
  5.  dewiki — German Wikipedia       (`wikimedia/wikipedia` 20231101.de, Latin + umlauts/compounds)
  6.  frwiki — French Wikipedia       (`wikimedia/wikipedia` 20231101.fr, Latin + diacritics)
  7.  ruwiki — Russian Wikipedia      (`wikimedia/wikipedia` 20231101.ru, Cyrillic, 2-byte UTF-8)
  8.  elwiki — Greek Wikipedia        (`wikimedia/wikipedia` 20231101.el, Greek, 2-byte UTF-8)
  9.  arwiki — Arabic Wikipedia       (`wikimedia/wikipedia` 20231101.ar, Arabic RTL, 2-byte UTF-8)
  10. jawiki — Japanese Wikipedia     (`wikimedia/wikipedia` 20231101.ja, CJK/Kana, 3-byte UTF-8)

UTF-8 & multi-script guarantees:
  1. `slice_chunks_utf8` never cuts inside a multi-byte UTF-8 codepoint and snaps cleanly to
     whitespace or CJK/Arabic punctuation (`。`, `、`, `،`, `؟`, newline, space).
  2. Unicode-aware entity & stopword extraction (`extract_terms_utf8`) maps exact UTF-8 byte spans
     into `CLS_BODY_FIRST` / `CLS_BODY_RECUR` for Latin, Cyrillic, Greek, Arabic, and Japanese
     Kanji/Katakana spans (no ASCII-only regex blind spots).
  3. Writes exact `domain_map.json` (domains, scripts, recurring/episodic/control maps) for
     automated 10x10 sequential transfer & forgetting analysis via `scripts/eval_domains.py`.
"""

import argparse
import collections
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_n6_wiki as bw


DEFAULT_DOMAINS = [
    "enwiki",
    "arxiv",
    "code",
    "books",
    "dewiki",
    "frwiki",
    "ruwiki",
    "elwiki",
    "arwiki",
    "jawiki",
]

DOMAIN_SCRIPTS = {
    "enwiki": "latin_en",
    "arxiv": "latex_math",
    "code": "python_code",
    "books": "latin_prose",
    "dewiki": "latin_de",
    "frwiki": "latin_fr",
    "ruwiki": "cyrillic",
    "elwiki": "greek",
    "arwiki": "arabic",
    "jawiki": "cjk_kana",
}

WIKI_LANG_MAP = {
    "dewiki": "de",
    "frwiki": "fr",
    "ruwiki": "ru",
    "elwiki": "el",
    "arwiki": "ar",
    "jawiki": "ja",
    "eswiki": "es",
    "zhwiki": "zh",
    "kowiki": "ko",
}

UNI_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
CJK_TERM_RE = re.compile(r"[\u30A0-\u30FF\u4E00-\u9FFF]{2,}|[A-Za-z]{4,}")
# UTF-8 bytes of common boundary delimiters (ASCII whitespace + CJK/Arabic punctuation)
UTF8_BOUNDARY_SEQS = (
    b" ",
    b"\n",
    b"\t",
    "\u3002".encode("utf-8"),  # 。
    "\u3001".encode("utf-8"),  # 、
    "\uFF0C".encode("utf-8"),  # ，
    "\u060C".encode("utf-8"),  # ،
    "\u061F".encode("utf-8"),  # ؟
)


def _align_utf8_lead(buf: bytes, pos: int) -> int:
    """Advance `pos` to the nearest valid UTF-8 codepoint boundary (not a 10xxxxxx continuation byte)."""
    n = len(buf)
    while pos < n and (buf[pos] & 0xC0) == 0x80:
        pos += 1
    return pos


def slice_chunks_utf8(article_bytes: bytes, payload_len: int, max_chunks: int | None = None) -> list[bytes]:
    """Slice an article into exact `payload_len`-byte UTF-8-aligned chunks."""
    chunks: list[bytes] = []
    n = len(article_bytes)
    pos = 0
    while pos + payload_len <= n:
        if max_chunks is not None and len(chunks) >= max_chunks:
            break
        if pos > 0:
            pos = _align_utf8_lead(article_bytes, pos)
            # Snap forward up to 48 bytes to a whitespace / CJK / Arabic sentence delimiter
            limit = min(pos + 48, n - payload_len)
            best = None
            for seq in UTF8_BOUNDARY_SEQS:
                idx = article_bytes.find(seq, pos, limit)
                if idx != -1:
                    cand = idx + len(seq)
                    if best is None or cand < best:
                        best = cand
            if best is not None and best + payload_len <= n:
                pos = _align_utf8_lead(article_bytes, best)
        if pos + payload_len > n:
            break
        raw_chunk = article_bytes[pos : pos + payload_len]
        # Only trim the final UTF-8 codepoint if it was truncated at the chunk boundary
        end = payload_len
        while end > 0 and (raw_chunk[end - 1] & 0xC0) == 0x80:
            end -= 1
        if end > 0:
            lead = raw_chunk[end - 1]
            need = 1 if lead < 0x80 else (2 if (lead & 0xE0) == 0xC0 else (3 if (lead & 0xF0) == 0xE0 else 4))
            if (end - 1) + need <= payload_len:
                end = payload_len
            else:
                end -= 1
        if end < payload_len:
            raw_chunk = raw_chunk[:end] + (b" " * (payload_len - end))
            pos += end
        else:
            pos += payload_len
        chunks.append(raw_chunk)
    return chunks


def extract_terms_utf8(payload: bytes, is_cjk: bool = False) -> list[tuple[bytes, int, int]]:
    """Return `(normalized_term_utf8, byte_start, byte_end)` for Unicode words or CJK/Kana terms."""
    text = payload.decode("utf-8", errors="ignore")
    # Precompute char index -> byte offset map only if non-ASCII bytes are present
    has_non_ascii = any(b >= 0x80 for b in payload)
    if not has_non_ascii:
        out: list[tuple[bytes, int, int]] = []
        for m in bw.WORD_RE.finditer(payload):
            w = m.group(0).lower()
            if len(w) >= 4:
                out.append((w, m.start(), m.end()))
        return out

    # Build exact char->byte offset table from decoded text
    # (Re-encode matches identically when chunks are valid UTF-8 as guaranteed by slice_chunks_utf8)
    offsets = [0] * (len(text) + 1)
    acc = 0
    for i, ch in enumerate(text):
        acc += len(ch.encode("utf-8"))
        offsets[i + 1] = acc
    if acc != len(payload):
        # Fallback safe byte-prefix alignment if invalid bytes were ignored
        return []

    pat = CJK_TERM_RE if is_cjk else UNI_WORD_RE
    out = []
    for m in pat.finditer(text):
        s = m.group(0)
        if is_cjk:
            term_b = s.lower().encode("utf-8")
            if len(term_b) >= 4:
                out.append((term_b, offsets[m.start()], offsets[m.end()]))
        else:
            # Require >= 4 chars for ASCII words, >= 3 chars (>= 4 UTF-8 bytes) for non-ASCII scripts
            is_ascii = s.isascii()
            if (is_ascii and len(s) >= 4) or (not is_ascii and len(s) >= 3):
                term_b = s.lower().encode("utf-8")
                if len(term_b) >= 4:
                    out.append((term_b, offsets[m.start()], offsets[m.end()]))
    return out


def compute_stopwords_utf8(pool: list[tuple[str, list[bytes]]], top_n: int, is_cjk: bool = False) -> set[bytes]:
    wc: collections.Counter[bytes] = collections.Counter()
    for _, chs in pool[: min(2000, len(pool))]:
        for c in chs[:3]:
            for term_b, _, _ in extract_terms_utf8(c, is_cjk=is_cjk):
                wc[term_b] += 1
    return {w for w, _ in wc.most_common(top_n)}


def extract_intro_vocab_utf8(intro_payload: bytes, stopwords: set[bytes], is_cjk: bool = False) -> set[bytes]:
    vocab: set[bytes] = set()
    for term_b, _, _ in extract_terms_utf8(intro_payload, is_cjk=is_cjk):
        if term_b not in stopwords:
            vocab.add(term_b)
    return vocab


def make_later_doc_utf8(
    tag: int,
    payload: bytes,
    intro_vocab: set[bytes],
    role: int,
    is_cjk: bool = False,
) -> tuple[bytes, bytes]:
    doc = bw.format_tag(tag) + payload
    cls = bytearray(len(doc))
    rshift = role << 4
    for i in range(bw.TAG_LEN):
        cls[i] = bw.CLS_TAG | rshift
    for i in range(bw.TAG_LEN, len(doc)):
        cls[i] = bw.CLS_BODY_SHARED | rshift
    seen: set[bytes] = set()
    for term_b, b0, b1 in extract_terms_utf8(payload, is_cjk=is_cjk):
        if term_b in intro_vocab:
            c = bw.CLS_BODY_RECUR if term_b in seen else bw.CLS_BODY_FIRST
            seen.add(term_b)
            s0 = bw.TAG_LEN + b0
            s1 = min(len(doc), bw.TAG_LEN + b1)
            for i in range(s0, s1):
                cls[i] = c | rshift
    return doc, bytes(cls)


def _wiki_parquet_urls(lang: str) -> list[tuple[str, str]]:
    """Fetch ungated `wikimedia/wikipedia` 20231101.<lang> train Parquet URLs with API fallback."""
    cfg = f"20231101.{lang}"
    # Method 1: HuggingFace datasets-server parquet inventory
    try:
        api = f"https://datasets-server.huggingface.co/parquet?dataset=wikimedia/wikipedia&config={cfg}&split=train"
        with urllib.request.urlopen(api, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        files = info.get("parquet_files", [])
        if files:
            return [(f["filename"], f["url"]) for f in files]
    except Exception as e:
        print(f"  datasets-server lookup for {cfg} failed ({e}); trying hub parquet API...")

    # Method 2: Hub parquet API (returns direct list of train URLs)
    api2 = f"https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/{cfg}/train"
    with urllib.request.urlopen(api2, timeout=30) as resp:
        urls = json.loads(resp.read().decode("utf-8"))
    if isinstance(urls, list) and urls:
        return [(f"{lang}_{i:04d}.parquet", u) for i, u in enumerate(urls)]
    raise RuntimeError(f"No parquet URLs found for wikimedia/wikipedia {cfg}")


def load_wiki_lang_chunked(
    lang: str,
    cache_dir: Path,
    payload_len: int,
    need_rec: int,
    target_articles: int,
    shard_offset: int = 0,
    min_long_needed: int = 256,
) -> list[tuple[str, list[bytes]]]:
    """Stream authentic Wikipedia articles in language `lang` from `wikimedia/wikipedia` 20231101.<lang>."""
    import pyarrow.parquet as pq  # type: ignore

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = _wiki_parquet_urls(lang)
    n_sh = len(pq_list)
    if shard_offset > 0 and n_sh > 1:
        off = shard_offset % n_sh
        pq_list = pq_list[off:] + pq_list[:off]

    keep_long_chunks = max(12, need_rec)
    keep_short_chunks = 4
    long_cap = max(1024, min_long_needed + 256)

    chunked: list[tuple[str, list[bytes]]] = []
    seen_titles: set[str] = set()
    n_long = 0
    t_start = time.time()

    for idx, (fname, url) in enumerate(pq_list):
        if len(chunked) >= target_articles and n_long >= min_long_needed:
            break
        pf_path = cache_dir / f"wiki_{lang}_{idx:03d}_{fname}"
        if not pf_path.exists():
            print(f"  [{idx + 1}/{n_sh}] Downloading {lang}wiki {fname}...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=2048, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, text in zip(titles, texts):
                if not title or not text:
                    continue
                t_clean = title.strip()
                if not t_clean:
                    continue
                t_key = t_clean.lower()
                if t_key in seen_titles:
                    continue
                # Multi-byte UTF-8 scripts (ja/ru/el/ar) take 2-3 B/char, so char pre-filter is lower
                if len(text) < 1200 or len(text) > 250_000:
                    continue
                sample_str = text[:2048]
                alpha_frac = sum(1 for ch in sample_str if ch.isalpha()) / max(1, len(sample_str))
                if alpha_frac < 0.45:
                    continue
                raw = bw.clean_text(f"{t_clean}\n{text}")
                if len(raw) < 4200 or len(raw) > 250_000:
                    continue
                if raw.count(b"\n") > len(raw) // 10:
                    continue
                max_ch = keep_long_chunks if n_long < long_cap else keep_short_chunks
                ch = slice_chunks_utf8(raw, payload_len, max_chunks=max_ch)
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
            f"  {lang}wiki shard {idx + 1}/{n_sh}: {len(chunked)}/{target_articles} articles, "
            f"{n_long} long (>={need_rec} chunks) [{time.time() - t_start:.1f}s]"
        )
    return chunked


def make_synthetic_smoke_domain(
    dom: str,
    payload_len: int,
    need_rec: int,
    n_docs: int,
    seed: int,
) -> list[tuple[str, list[bytes]]]:
    """Offline synthetic multi-script generator for fast local unit verification (`--synthetic-smoke`)."""
    rng = random.Random(seed)
    templates = {
        "enwiki": ("History of Valley", "The historical settlement developed trade along the northern valley river basin."),
        "arxiv": ("Theorem on Bounds", "\\begin{theorem} Let $f(x) = \\sum_{i=1}^n \\alpha_i x_i$ converge under norm $\\|x\\|_2$. \\end{theorem}"),
        "code": ("# pkg/solver.py", "def compute_delta(weights, grads, lr=1e-4):\n    return [w - lr * g for w, g in zip(weights, grads)]\n"),
        "books": ("Chapter One", "Upon the windswept headland stood an ancient stone lighthouse watching the quiet sea."),
        "dewiki": ("Geschichte der Stadt", "Die historische Entwicklung der Stadt prägte Wissenschaft, Handel und Architektur über Jahrhunderte."),
        "frwiki": ("Histoire de la région", "L'évolution culturelle et scientifique de la région a transformé l'économie européenne moderne."),
        "ruwiki": ("История науки", "Развитие фундаментальной науки и технологий определило облик современного общества и культуры."),
        "elwiki": ("Ιστορία της επιστήμης", "Η ανάπτυξη της φιλοσοφίας και των μαθηματικών στην αρχαία Ελλάδα επηρέασε τον κόσμο."),
        "arwiki": ("تاريخ العلوم", "ساهم تطور الفلك والرياضيات والطب في ازدهار الحضارة العلمية ونقل المعرفة عبر القرون."),
        "jawiki": ("科学技術の歴史", "量子力学と情報理論の発展は現代の計算機科学および人工知能研究の基礎を築いた。"),
    }
    base_title, base_sent = templates.get(dom, (f"Doc {dom}", "Sample multi-script continual learning text body."))
    out: list[tuple[str, list[bytes]]] = []
    for i in range(n_docs):
        ent = f"{dom}Entity{i:04d}"
        if dom == "jawiki":
            ent = f"研究機関{chr(0x30A2 + (i % 30))}{chr(0x30AB + ((i // 30) % 30))}理論"
        elif dom == "ruwiki":
            ent = f"Институт{chr(0x0410 + (i % 20))}{chr(0x0430 + ((i // 20) % 20))}град"
        elif dom == "elwiki":
            ent = f"Ακαδημία{chr(0x0391 + (i % 18))}{chr(0x03B1 + ((i // 18) % 18))}πολις"
        elif dom == "arwiki":
            ent = f"مؤسسة{chr(0x0627 + (i % 15))}{chr(0x0628 + ((i // 15) % 15))}العلم"
        title = f"{base_title} {ent}"
        paras = [f"{title}\n{ent} {base_sent}"]
        target_bytes = (need_rec + 2) * payload_len
        byte_acc = len(paras[0].encode("utf-8"))
        while byte_acc < target_bytes:
            noise = f" idx{rng.randint(10, 999)} "
            p_str = f"{ent} {base_sent}{noise}{base_sent}"
            paras.append(p_str)
            byte_acc += len(p_str.encode("utf-8")) + 2
        raw = ("\n\n".join(paras) + "\n").encode("utf-8")
        ch = slice_chunks_utf8(raw, payload_len, max_chunks=need_rec + 1)
        out.append((title, ch))
    return out


def partition_domain(
    name: str,
    chunked: list[tuple[str, list[bytes]]],
    w_rec: int,
    w_ep: int,
    w_ctrl: int,
    need_rec: int,
    need_ep: int,
    n_fillers: int,
    stopwords_n: int,
    seed: int,
    is_cjk: bool = False,
):
    rng = random.Random(seed)
    items = list(chunked)
    rng.shuffle(items)

    long_arts = [a for a in items if len(a[1]) >= need_rec]
    if len(long_arts) < w_rec:
        raise RuntimeError(f"[{name}] Need {w_rec} docs with >= {need_rec} chunks, found {len(long_arts)}")
    rec_arts = long_arts[:w_rec]
    used = {id(a) for a in rec_arts}

    med_arts = [a for a in items if id(a) not in used and len(a[1]) >= need_ep]
    if len(med_arts) < w_ep + w_ctrl:
        raise RuntimeError(f"[{name}] Need {w_ep + w_ctrl} docs with >= {need_ep} chunks, found {len(med_arts)}")
    ep_arts = med_arts[:w_ep]
    ctrl_arts = med_arts[w_ep : w_ep + w_ctrl]
    for a in ep_arts + ctrl_arts:
        used.add(id(a))

    rem = [a for a in items if id(a) not in used]
    if len(rem) < n_fillers + 8:
        raise RuntimeError(f"[{name}] Need {n_fillers + 8} filler/stopword docs, found {len(rem)}")
    fillers = rem[:n_fillers]
    sw_pool = rem[n_fillers:]
    sw = compute_stopwords_utf8(sw_pool, stopwords_n, is_cjk=is_cjk)
    print(f"  [{name}] rec={len(rec_arts)}, ep={len(ep_arts)}, ctrl={len(ctrl_arts)}, fillers={len(fillers)}, sw={len(sw)}")
    return rec_arts, ep_arts, ctrl_arts, fillers, sw


def main():
    ap = argparse.ArgumentParser(description="Build N30 10-domain multilingual & cross-script lifelong WorldStream.")
    ap.add_argument("--out", required=True, help="Output package directory (e.g. data/nt-seq10-multi-w1280)")
    ap.add_argument("--domains", default=",".join(DEFAULT_DOMAINS), help="Comma-separated domain order")
    ap.add_argument("--enwiki-cache", default="/content/cache_enwiki", help="EnWiki Parquet cache dir")
    ap.add_argument("--ood-cache", default="/content/cache_ood", help="OOD + multilingual Parquet cache dir")
    ap.add_argument("--doc-len", type=int, default=2048, help="Single document length in bytes")
    ap.add_argument("--worlds-per-domain", type=int, default=128, help="Recurring worlds per domain (x10 = 1,280)")
    ap.add_argument("--docs-per-world", type=int, default=8, help="Stream docs per recurring world")
    ap.add_argument("--episodic-per-domain", type=int, default=4, help="Episodic worlds per domain")
    ap.add_argument("--controls-per-domain", type=int, default=4, help="Control worlds per domain")
    ap.add_argument("--tests-per-world", type=int, default=2, help="Held-out test chunks per world")
    ap.add_argument("--blocked-cp-every", type=int, default=128, help="Blocked checkpoint cadence (128 = 1/domain)")
    ap.add_argument("--schedules", default="blocked", help="Comma-separated schedules")
    ap.add_argument("--data-seed", type=int, default=1)
    ap.add_argument("--stopwords", type=int, default=400)
    ap.add_argument("--enwiki-shard-offset", type=int, default=20)
    ap.add_argument("--ood-shard-offset", type=int, default=0)
    ap.add_argument("--synthetic-smoke", action="store_true", help="Offline synthetic multi-script test build")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    N = args.doc_len
    T = 2 * N
    payload_len = N - bw.TAG_LEN

    W_d = args.worlds_per_domain
    E_d = args.episodic_per_domain
    C_d = args.controls_per_domain
    P_t = args.tests_per_world
    need_rec = args.docs_per_world + P_t
    need_ep = 1 + P_t
    n_fill_d = (W_d + E_d + C_d) * P_t
    target_per_domain = max(600, W_d + E_d + C_d + n_fill_d + 200)

    rec_all: list[tuple[str, list[bytes]]] = []
    rec_dom: list[str] = []
    rec_vocabs: list[set[bytes]] = []
    rec_cjk: list[bool] = []
    ep_all: list[tuple[str, list[bytes]]] = []
    ep_dom: list[str] = []
    ep_vocabs: list[set[bytes]] = []
    ep_cjk: list[bool] = []
    ctrl_all: list[tuple[str, list[bytes]]] = []
    ctrl_dom: list[str] = []
    ctrl_vocabs: list[set[bytes]] = []
    ctrl_cjk: list[bool] = []
    fillers_all: list[tuple[str, list[bytes]]] = []

    for d_idx, dom in enumerate(domains):
        is_cjk = dom in ("jawiki", "zhwiki")
        print(f"Loading domain {d_idx + 1}/{len(domains)}: {dom} (script={DOMAIN_SCRIPTS.get(dom, 'utf8')}, need {W_d} long >= {need_rec} chunks)...")
        if args.synthetic_smoke:
            chunked = make_synthetic_smoke_domain(dom, payload_len, need_rec, target_per_domain, seed=700 + d_idx)
        elif dom == "enwiki":
            chunked = bw.load_enwiki_chunked(
                Path(args.enwiki_cache),
                payload_len=payload_len,
                need_rec=need_rec,
                target_articles=max(target_per_domain, 1500),
                shard_offset=args.enwiki_shard_offset,
                min_long_needed=max(256, W_d + 48),
            )
        elif dom in ("arxiv", "code", "books"):
            chunked = bw.load_hf_ood_chunked(
                dom,
                Path(args.ood_cache),
                payload_len=payload_len,
                need_rec=need_rec,
                target_articles=target_per_domain,
                shard_offset=args.ood_shard_offset,
                min_long_needed=max(256, W_d + 48),
            )
        elif dom in WIKI_LANG_MAP:
            chunked = load_wiki_lang_chunked(
                WIKI_LANG_MAP[dom],
                Path(args.ood_cache),
                payload_len=payload_len,
                need_rec=need_rec,
                target_articles=target_per_domain,
                shard_offset=args.ood_shard_offset,
                min_long_needed=max(256, W_d + 48),
            )
        else:
            raise ValueError(f"Unknown domain: {dom}")

        r_a, e_a, c_a, f_a, sw = partition_domain(
            dom, chunked, W_d, E_d, C_d, need_rec, need_ep, n_fill_d, args.stopwords, seed=300 + d_idx, is_cjk=is_cjk
        )
        for a in r_a:
            rec_all.append(a)
            rec_dom.append(dom)
            rec_vocabs.append(extract_intro_vocab_utf8(a[1][0], sw, is_cjk=is_cjk))
            rec_cjk.append(is_cjk)
        for a in e_a:
            ep_all.append(a)
            ep_dom.append(dom)
            ep_vocabs.append(extract_intro_vocab_utf8(a[1][0], sw, is_cjk=is_cjk))
            ep_cjk.append(is_cjk)
        for a in c_a:
            ctrl_all.append(a)
            ctrl_dom.append(dom)
            ctrl_vocabs.append(extract_intro_vocab_utf8(a[1][0], sw, is_cjk=is_cjk))
            ctrl_cjk.append(is_cjk)
        fillers_all.extend(f_a)

    W_tot = len(rec_all)
    E_tot = len(ep_all)
    C_tot = len(ctrl_all)
    stream_arts = rec_all + ep_all
    stream_vocabs = rec_vocabs + ep_vocabs
    stream_cjk = rec_cjk + ep_cjk

    # Tiny valid train/val stubs (stream-only evaluation package)
    stub_tr = bytearray()
    stub_tr_cls = bytearray()
    for wi in range(8):
        _, ch_a = fillers_all[wi % len(fillers_all)]
        tag_a = bw.world_tag(bw.world_id(0, wi), args.data_seed)
        pb, pc = bw.make_intro_doc(tag_a, ch_a[0], bw.ROLE_PREFIX)
        tb, tc = make_later_doc_utf8(tag_a, ch_a[1], set(), bw.ROLE_CTX, False)
        stub_tr.extend(pb)
        stub_tr.extend(tb)
        stub_tr_cls.extend(pc)
        stub_tr_cls.extend(tc)
    (out_dir / "train.bytes").write_bytes(stub_tr)
    (out_dir / "train.cls").write_bytes(stub_tr_cls)
    (out_dir / "train.nll").write_bytes(b"\x00" * (4 * len(stub_tr)))
    (out_dir / "val.bytes").write_bytes(stub_tr)
    (out_dir / "val.cls").write_bytes(stub_tr_cls)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(stub_tr)))

    schedules = [s.strip() for s in args.schedules.split(",") if s.strip()]
    stream_meta = {}
    for sch in schedules:
        docs, events, probes = bw.build_schedule(
            sch,
            K=W_tot,
            n=args.docs_per_world,
            E=E_tot,
            C=C_tot,
            tests_per_world=P_t,
            checkpoints=len(domains),
            spacing=4,
            data_seed=args.data_seed,
            blocked_cp_every=args.blocked_cp_every,
        )
        s_bytes = bytearray()
        s_cls = bytearray()
        doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
        for i, d in enumerate(docs):
            widx = d["widx"]
            wid = d["world"]
            tg = bw.world_tag(wid, args.data_seed)
            _, chs = stream_arts[widx]
            k = d["k"]
            if k == 0:
                db, dc = bw.make_intro_doc(tg, chs[0], bw.ROLE_STREAM_INTRO)
            else:
                db, dc = make_later_doc_utf8(tg, chs[k], stream_vocabs[widx], bw.ROLE_STREAM_LATER, stream_cjk[widx])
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
            tg = bw.world_tag(wid, args.data_seed)
            pwid = p["prefix_world"]
            ptg = bw.world_tag(pwid, args.data_seed)
            var = p["variant"]
            if p["world_kind"] == "control":
                _, test_chs = ctrl_all[widx]
                iv = ctrl_vocabs[widx]
                cjk = ctrl_cjk[widx]
            else:
                _, test_chs = stream_arts[widx]
                iv = stream_vocabs[widx]
                cjk = stream_cjk[widx]
            test_payload = test_chs[p["test_k"]]
            if p["prefix_filler"] is None:
                pref_payload = test_chs[0]
            else:
                _, f_chs = fillers_all[p["prefix_filler"] % len(fillers_all)]
                pref_payload = f_chs[0]
            role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
            pb, pc = bw.make_intro_doc(ptg, pref_payload, bw.ROLE_PREFIX)
            tb, tc = make_later_doc_utf8(tg, test_payload, iv, role, cjk)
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

    domain_map = {
        "domains": domains,
        "scripts": {d: DOMAIN_SCRIPTS.get(d, "utf8") for d in domains},
        "recurring": {str(bw.world_id(3, i)): rec_dom[i] for i in range(W_tot)},
        "episodic": {str(bw.world_id(3, W_tot + i)): ep_dom[i] for i in range(E_tot)},
        "control": {str(bw.world_id(4, i)): ctrl_dom[i] for i in range(C_tot)},
    }
    (out_dir / "domain_map.json").write_text(json.dumps(domain_map, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": f"seq{len(domains)}_multilingual_cross_script",
        "model_seed": 1,
        "data_seed": args.data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": 0.5,
        "tag_len": bw.TAG_LEN,
        "stopwords": args.stopwords,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "splits": {
            "train": {"docs": 8, "windows": 8, "ctx_windows": 8, "paired": False, "bytes": len(stub_tr), "true_bpb": 0.0},
            "val": {"docs": 8, "windows": 8, "paired": False, "bytes": len(stub_tr), "true_bpb": 0.0},
        },
        "streams": stream_meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"Wrote {len(domains)}-domain multilingual WorldStream ({W_tot} worlds / {stream_meta[schedules[0]]['docs']} docs) "
        f"to {out_dir} in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
