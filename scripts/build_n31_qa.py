#!/usr/bin/env python3
"""
N31 Downstream Continual Factual QA & Paraphrased Belief-Revision WorldStream Builder.

Builds three WorldStream v1 packages compatible with `ahlm-bench train`, `online`, and `recall`:
  1. `--mode sft` (`data/nt-qa-sft`):
       Lightweight QA instruction-formatting SFT dataset from ungated `rajpurkar/squad` (`train`),
       mixing 50% paired `(passage, Q/A)`, 25% closed-book `(other_passage, Q/A)`, and 25% plain
       EnWiki windows (when `--enwiki-cache` is available) to preserve base fluency while teaching
       `Question: ...\\nAnswer: ...` format. Exact gold answer spans are marked `CLS_BODY_FIRST` (4).
  2. `--mode eval` (`data/nt-qa-eval`):
       Strictly disjoint continual factual QA stream from `rajpurkar/squad` (`validation`).
       Each world presents passages + study Q/A notes (`docs_per_world = 4`), while held-out `after`
       and `ctx` probes ask UNSEEN human-written SQuAD questions about those passages, with ONLY
       the exact gold answer bytes marked `CLS_BODY_FIRST` (4) so `bf1_bpb`, `bf1_top1`, and
       `word_exact` directly measure exact continual QA accuracy.
  3. `--mode mutable` (`data/nt-qa-mutable`):
       Paraphrased continual QA belief-revision benchmark (64 mutable v1 -> v2 entities + 64 stable
       entities + 16 unseen controls). Phase 1 introduces v1 dossiers; Phase 2 revises mutable
       entities to v2 dossiers under the same `#tag\\n`. Held-out paraphrased `Question:/Answer:`
       probes evaluate `v2_new` adoption vs `v1_stale` leak and `stable` retention, emitting
       `mutable_map.json` compatible with `ahlm-bench recall` and `scripts/eval_qa.py`.
"""

import argparse
import collections
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_n6_wiki as bw


def _squad_parquet_urls(split: str) -> list[tuple[str, str]]:
    """Fetch ungated `rajpurkar/squad` Parquet URLs with API fallback."""
    try:
        api = f"https://datasets-server.huggingface.co/parquet?dataset=rajpurkar/squad&config=plain_text&split={split}"
        with urllib.request.urlopen(api, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        files = info.get("parquet_files", [])
        if files:
            return [(f["filename"], f["url"]) for f in files]
    except Exception as e:
        print(f"  datasets-server lookup for squad/{split} failed ({e}); trying hub parquet API...")

    api2 = f"https://huggingface.co/api/datasets/rajpurkar/squad/parquet/plain_text/{split}"
    with urllib.request.urlopen(api2, timeout=30) as resp:
        urls = json.loads(resp.read().decode("utf-8"))
    if isinstance(urls, list) and urls:
        return [(f"squad_{split}_{i:04d}.parquet", u) for i, u in enumerate(urls)]
    raise RuntimeError(f"No parquet URLs found for rajpurkar/squad {split}")


def _norm_line(s: str) -> str:
    return " ".join(s.replace("\r", " ").replace("\n", " ").split()).strip()


def load_squad_grouped(split: str, cache_dir: Path) -> list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]]:
    """Return list of `(title, [(context, [(question, answer), ...]), ...])` from SQuAD Parquet."""
    import pyarrow.parquet as pq  # type: ignore

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = _squad_parquet_urls(split)
    by_title: dict[str, dict[str, list[tuple[str, str]]]] = collections.OrderedDict()

    for idx, (fname, url) in enumerate(pq_list):
        pf_path = cache_dir / f"squad_{split}_{idx:02d}_{fname}"
        if not pf_path.exists():
            print(f"  [{idx + 1}/{len(pq_list)}] Downloading squad/{split} {fname}...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=4096, columns=["title", "context", "question", "answers"]):
            titles = batch.column("title").to_pylist()
            contexts = batch.column("context").to_pylist()
            questions = batch.column("question").to_pylist()
            answers = batch.column("answers").to_pylist()
            for title, ctx, q, ans_obj in zip(titles, contexts, questions, answers):
                if not title or not ctx or not q or not ans_obj:
                    continue
                ans_texts = ans_obj.get("text") if isinstance(ans_obj, dict) else None
                if not ans_texts:
                    continue
                t_c = _norm_line(str(title).replace("_", " "))
                c_c = _norm_line(str(ctx))
                q_c = _norm_line(str(q))
                a_c = _norm_line(str(ans_texts[0]))
                if not t_c or not c_c or not q_c or not a_c or len(a_c) > 120:
                    continue
                p_map = by_title.setdefault(t_c, collections.OrderedDict())
                qa_list = p_map.setdefault(c_c, [])
                if all(existing_q != q_c for existing_q, _ in qa_list):
                    qa_list.append((q_c, a_c))

    out: list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]] = []
    for title, p_map in by_title.items():
        paras = [(c, qas) for c, qas in p_map.items() if len(qas) >= 1]
        if paras:
            out.append((title, paras))
    return out


def _utf8_trim_pad(raw: bytes, payload_len: int) -> bytes:
    """Truncate cleanly at a UTF-8 codepoint boundary or pad with ASCII spaces to exact `payload_len`."""
    if len(raw) == payload_len:
        return raw
    if len(raw) < payload_len:
        return raw + (b" " * (payload_len - len(raw)))
    end = payload_len
    while end > 0 and (raw[end - 1] & 0xC0) == 0x80:
        end -= 1
    if end > 0:
        lead = raw[end - 1]
        need = 1 if lead < 0x80 else (2 if (lead & 0xE0) == 0xC0 else (3 if (lead & 0xF0) == 0xE0 else 4))
        if (end - 1) + need <= payload_len:
            end = payload_len
        else:
            end -= 1
    return raw[:end] + (b" " * (payload_len - end))


def make_passage_doc(tag: int, text: str, doc_len: int, role: int) -> tuple[bytes, bytes]:
    """Build an intro/knowledge passage document (`#TAG\\n` + UTF-8 payload, exact `doc_len` bytes)."""
    payload_len = doc_len - bw.TAG_LEN
    raw = text.encode("utf-8", errors="ignore")
    payload = _utf8_trim_pad(raw, payload_len)
    doc = f"#{tag:06d}\n".encode("ascii") + payload
    cls = bytearray(doc_len)
    rshift = (role & 0x0F) << 4
    for i in range(bw.TAG_LEN):
        cls[i] = bw.CLS_TAG | rshift
    nl = payload.find(b"\n")
    hdr_end = bw.TAG_LEN + (nl + 1 if nl != -1 else min(64, payload_len))
    for i in range(bw.TAG_LEN, min(doc_len, hdr_end)):
        cls[i] = bw.CLS_HEADER_WORLD | rshift
    for i in range(min(doc_len, hdr_end), doc_len):
        cls[i] = bw.CLS_BODY_SHARED | rshift
    return doc, bytes(cls)


def make_qa_doc(
    tag: int,
    header_text: str,
    qa_pairs: list[tuple[str, str]],
    doc_len: int,
    role: int,
    mark_answers: bool = True,
) -> tuple[bytes, bytes]:
    """Build a Q/A document where ONLY the exact answer bytes after `Answer: ` are `CLS_BODY_FIRST` (4)."""
    payload_len = doc_len - bw.TAG_LEN
    buf = bytearray()
    ans_spans: list[tuple[int, int]] = []

    if header_text:
        hb = header_text.encode("utf-8", errors="ignore")
        buf.extend(hb)
        if not hb.endswith(b"\n"):
            buf.append(ord("\n"))

    for q, a in qa_pairs:
        q_part = f"Question: {q}\nAnswer: ".encode("utf-8", errors="ignore")
        a_part = a.encode("utf-8", errors="ignore")
        tail = b"\n\n"
        if len(buf) + len(q_part) + len(a_part) + 1 > payload_len:
            break
        buf.extend(q_part)
        s0 = len(buf)
        buf.extend(a_part)
        s1 = len(buf)
        if mark_answers and s1 > s0:
            ans_spans.append((s0, s1))
        if len(buf) + len(tail) <= payload_len:
            buf.extend(tail)
        elif len(buf) < payload_len:
            buf.append(ord("\n"))

    payload = _utf8_trim_pad(bytes(buf), payload_len)
    doc = f"#{tag:06d}\n".encode("ascii") + payload
    cls = bytearray(doc_len)
    rshift = (role & 0x0F) << 4
    for i in range(bw.TAG_LEN):
        cls[i] = bw.CLS_TAG | rshift
    for i in range(bw.TAG_LEN, doc_len):
        cls[i] = bw.CLS_BODY_SHARED | rshift
    for s0, s1 in ans_spans:
        p0 = bw.TAG_LEN + s0
        p1 = min(doc_len, bw.TAG_LEN + s1)
        for i in range(p0, p1):
            cls[i] = bw.CLS_BODY_FIRST | rshift
    return doc, bytes(cls)


# ---------------------------------------------------------------------------
# Mode 1: Lightweight QA SFT Package (`nt-qa-sft`)
# ---------------------------------------------------------------------------

def build_sft_package(
    out_dir: Path,
    squad_train: list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]],
    enwiki_chunked: list[tuple[str, list[bytes]]],
    train_windows: int,
    val_pairs: int,
    enwiki_mix: float,
    doc_len: int,
    data_seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3101)

    # Flatten (title, context, qas) units and split off a clean held-out val slice from the tail
    units: list[tuple[str, str, list[tuple[str, str]]]] = []
    for title, paras in squad_train:
        for ctx, qas in paras:
            if len(qas) >= 2:
                units.append((title, ctx, qas))
    if len(units) < 64:
        raise RuntimeError(f"Need >= 64 SQuAD train units, found {len(units)}")

    rng.shuffle(units)
    n_val_units = max(32, min(len(units) // 10, val_pairs))
    val_units = units[:n_val_units]
    tr_units = units[n_val_units:]

    tr_bytes = bytearray()
    tr_cls = bytearray()
    ctx_count = 0
    qa_count = 0
    enw_count = 0

    for wi in range(train_windows):
        use_enw = (len(enwiki_chunked) >= 4) and (rng.random() < enwiki_mix)
        if use_enw:
            _, chs = enwiki_chunked[rng.randrange(len(enwiki_chunked))]
            tg = bw.world_tag(bw.world_id(0, wi), data_seed)
            pb, pc = bw.make_intro_doc(tg, chs[0], bw.ROLE_PREFIX)
            tb, tc = bw.make_later_doc(tg, chs[1], set(), bw.ROLE_CTX)
            tr_bytes.extend(pb)
            tr_bytes.extend(tb)
            tr_cls.extend(pc)
            tr_cls.extend(tc)
            ctx_count += 1
            enw_count += 1
            continue

        title, ctx, qas = tr_units[wi % len(tr_units)]
        qas_shuf = list(qas)
        rng.shuffle(qas_shuf)
        wid = bw.world_id(0, wi)
        tg = bw.world_tag(wid, data_seed)
        paired = rng.random() < 0.67
        if paired:
            p_text = f"Title: {title}\n{ctx}\n"
            pb, pc = make_passage_doc(tg, p_text, N, bw.ROLE_PREFIX)
            tb, tc = make_qa_doc(tg, f"Title: {title}", qas_shuf, N, bw.ROLE_CTX, mark_answers=True)
            ctx_count += 1
        else:
            ot, oc, _ = tr_units[rng.randrange(len(tr_units))]
            ptg = bw.world_tag(bw.world_id(5, wi), data_seed)
            pb, pc = make_passage_doc(ptg, f"Title: {ot}\n{oc}\n", N, bw.ROLE_PREFIX)
            tb, tc = make_qa_doc(tg, f"Title: {title}", qas_shuf, N, bw.ROLE_NEVER, mark_answers=True)
        tr_bytes.extend(pb)
        tr_bytes.extend(tb)
        tr_cls.extend(pc)
        tr_cls.extend(tc)
        qa_count += 1

    # Paired val split: for each val pair i, emit (ctx window, never window) so train.zig logs ctx vs never!
    val_bytes = bytearray()
    val_cls = bytearray()
    for vi in range(val_pairs):
        title, ctx, qas = val_units[vi % len(val_units)]
        ot, oc, _ = val_units[(vi + 17) % len(val_units)]
        tg = bw.world_tag(bw.world_id(1, vi), data_seed)
        ptg = bw.world_tag(bw.world_id(5, train_windows + vi), data_seed)
        # ctx window
        pb_c, pc_c = make_passage_doc(tg, f"Title: {title}\n{ctx}\n", N, bw.ROLE_PREFIX)
        tb_c, tc_c = make_qa_doc(tg, f"Title: {title}", qas, N, bw.ROLE_CTX, mark_answers=True)
        val_bytes.extend(pb_c)
        val_bytes.extend(tb_c)
        val_cls.extend(pc_c)
        val_cls.extend(tc_c)
        # never window
        pb_n, pc_n = make_passage_doc(ptg, f"Title: {ot}\n{oc}\n", N, bw.ROLE_PREFIX)
        tb_n, tc_n = make_qa_doc(tg, f"Title: {title}", qas, N, bw.ROLE_NEVER, mark_answers=True)
        val_bytes.extend(pb_n)
        val_bytes.extend(tb_n)
        val_cls.extend(pc_n)
        val_cls.extend(tc_n)

    (out_dir / "train.bytes").write_bytes(tr_bytes)
    (out_dir / "train.cls").write_bytes(tr_cls)
    (out_dir / "train.nll").write_bytes(b"\x00" * (4 * len(tr_bytes)))
    (out_dir / "val.bytes").write_bytes(val_bytes)
    (out_dir / "val.cls").write_bytes(val_cls)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(val_bytes)))

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n31_squad_qa_sft",
        "model_seed": 1,
        "data_seed": data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": ctx_count / max(1, train_windows),
        "tag_len": bw.TAG_LEN,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "sft_stats": {"qa_windows": qa_count, "enwiki_windows": enw_count},
        "splits": {
            "train": {
                "docs": train_windows,
                "windows": train_windows,
                "ctx_windows": ctx_count,
                "paired": False,
                "bytes": len(tr_bytes),
                "true_bpb": 0.0,
            },
            "val": {
                "docs": 2 * val_pairs,
                "windows": 2 * val_pairs,
                "paired": True,
                "bytes": len(val_bytes),
                "true_bpb": 0.0,
            },
        },
        "streams": {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return train_windows, 2 * val_pairs


# ---------------------------------------------------------------------------
# Mode 2: Continual Factual QA Eval Stream (`nt-qa-eval`, SQuAD validation)
# ---------------------------------------------------------------------------

def build_eval_package(
    out_dir: Path,
    squad_val: list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]],
    n_worlds: int,
    n_controls: int,
    docs_per_world: int,
    doc_len: int,
    cp_every_worlds: int,
    data_seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3102)

    # Group contiguous paragraphs of each SQuAD validation article into rich topic worlds
    # where each world has >= 6 distinct Q&As (4+ for study docs, >= 2 strictly held-out test Q&As).
    worlds_pool: list[dict] = []
    for title, paras in squad_val:
        cur_ctxs: list[str] = []
        cur_qas: list[tuple[str, str]] = []
        sec_idx = 0
        for ctx, qas in paras:
            cur_ctxs.append(ctx)
            cur_qas.extend(qas)
            if len(cur_ctxs) >= 2 and len(cur_qas) >= 8:
                sec_idx += 1
                worlds_pool.append(
                    {
                        "title": title if sec_idx == 1 else f"{title} (Part {sec_idx})",
                        "base_title": title,
                        "contexts": list(cur_ctxs),
                        "qas": list(cur_qas),
                    }
                )
                cur_ctxs.clear()
                cur_qas.clear()
        if len(cur_qas) >= 6:
            sec_idx += 1
            worlds_pool.append(
                {
                    "title": title if sec_idx == 1 else f"{title} (Part {sec_idx})",
                    "base_title": title,
                    "contexts": list(cur_ctxs),
                    "qas": list(cur_qas),
                }
            )

    need_tot = n_worlds + n_controls + 8
    # N33: when scaling to 512+ SQuAD validation worlds, fall back to single-paragraph worlds (>= 5 Q&As)
    # if 2-paragraph grouping produces fewer than `need_tot` worlds.
    if len(worlds_pool) < need_tot:
        worlds_pool = []
        for title, paras in squad_val:
            sec_idx = 0
            cur_ctxs = []
            cur_qas = []
            for ctx, qas in paras:
                cur_ctxs.append(ctx)
                cur_qas.extend(qas)
                if len(cur_qas) >= 5:
                    sec_idx += 1
                    worlds_pool.append(
                        {
                            "title": title if sec_idx == 1 else f"{title} (Part {sec_idx})",
                            "base_title": title,
                            "contexts": list(cur_ctxs),
                            "qas": list(cur_qas),
                        }
                    )
                    cur_ctxs.clear()
                    cur_qas.clear()
            if len(cur_qas) >= 4:
                sec_idx += 1
                worlds_pool.append(
                    {
                        "title": title if sec_idx == 1 else f"{title} (Part {sec_idx})",
                        "base_title": title,
                        "contexts": list(cur_ctxs),
                        "qas": list(cur_qas),
                    }
                )
    if len(worlds_pool) < need_tot:
        raise RuntimeError(f"Need {need_tot} SQuAD validation worlds, built {len(worlds_pool)}")

    rng.shuffle(worlds_pool)
    rec_worlds = worlds_pool[:n_worlds]
    ctrl_worlds = worlds_pool[n_worlds : n_worlds + n_controls]
    filler_worlds = worlds_pool[n_worlds + n_controls :]

    def split_world_docs(w: dict) -> tuple[list[tuple[str, list[tuple[str, str]]]], list[tuple[str, str]]]:
        qas = list(w["qas"])
        rng.shuffle(qas)
        # Hold out 4 unseen questions (2 probes x 2 Q/As) whenever available, else at least 2
        n_hold = 4 if len(qas) >= 8 else max(2, len(qas) // 3)
        test_qas = qas[:n_hold]
        study_qas = qas[n_hold:]
        ctxs = w["contexts"]
        docs: list[tuple[str, list[tuple[str, str]]]] = []
        # Doc 0: Intro passage (Title + Contexts)
        intro_txt = f"Title: {w['title']}\n" + "\n\n".join(ctxs) + "\n"
        docs.append((intro_txt, []))
        # Docs 1..docs_per_world-1: Follow-up passage excerpts + disjoint study Q&As
        n_later = max(1, docs_per_world - 1)
        for k in range(n_later):
            sub_qas = study_qas[k::n_later]
            if not sub_qas:
                sub_qas = study_qas[:2]
            c_snip = ctxs[k % len(ctxs)][:700]
            hdr = f"Title: {w['title']}\nPassage: {c_snip}\n"
            docs.append((hdr, sub_qas))
        return docs, test_qas

    # Small valid train/val stubs
    stub_b = bytearray()
    stub_c = bytearray()
    for wi in range(8):
        fw = filler_worlds[wi % len(filler_worlds)]
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        pb, pc = make_passage_doc(tg, f"Title: {fw['title']}\n{fw['contexts'][0]}\n", N, bw.ROLE_PREFIX)
        tb, tc = make_qa_doc(tg, f"Title: {fw['title']}", fw["qas"][:3], N, bw.ROLE_CTX, mark_answers=True)
        stub_b.extend(pb)
        stub_b.extend(tb)
        stub_c.extend(pc)
        stub_c.extend(tc)
    (out_dir / "train.bytes").write_bytes(stub_b)
    (out_dir / "train.cls").write_bytes(stub_c)
    (out_dir / "train.nll").write_bytes(b"\x00" * (4 * len(stub_b)))
    (out_dir / "val.bytes").write_bytes(stub_b)
    (out_dir / "val.cls").write_bytes(stub_c)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(stub_b)))

    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    events: list[tuple[int, str]] = []
    intro_docs: dict[int, int] = {}
    world_test_qas: list[list[tuple[str, str]]] = []
    world_intro_texts: list[str] = []

    doc_idx = 0
    for wi, w in enumerate(rec_worlds):
        wid = bw.world_id(3, wi)
        tg = bw.world_tag(wid, data_seed)
        w_docs, test_qas = split_world_docs(w)
        world_test_qas.append(test_qas)
        world_intro_texts.append(w_docs[0][0])
        intro_i = doc_idx
        intro_docs[wi] = intro_i
        for k in range(docs_per_world):
            hdr, qas_k = w_docs[k]
            if k == 0:
                db, dc = make_passage_doc(tg, hdr, N, bw.ROLE_STREAM_INTRO)
            else:
                db, dc = make_qa_doc(tg, hdr, qas_k, N, bw.ROLE_STREAM_LATER, mark_answers=True)
            s_bytes.extend(db)
            s_cls.extend(dc)
            gap = 0 if k == 0 else (doc_idx - intro_i)
            doc_csv.append(f"{doc_idx},{wid},recurring,{k},{intro_i},{gap},{tg:06d},0.000000\n")
            doc_idx += 1
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == n_worlds:
            events.append((doc_idx - 1, "checkpoint"))

    (out_dir / "stream_blocked.bytes").write_bytes(s_bytes)
    (out_dir / "stream_blocked.cls").write_bytes(s_cls)
    (out_dir / "stream_blocked.nll").write_bytes(b"\x00" * (4 * len(s_bytes)))
    (out_dir / "stream_blocked.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

    # Build held-out unseen-question probes (2 per world: ctx + after; controls: ctx_control + never)
    p_bytes = bytearray()
    p_cls = bytearray()
    p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
    qa_probes_meta: list[dict] = []
    pi = 0
    filler_cur = 0

    def add_qa_probe(
        wid: int,
        kind: str,
        var: str,
        test_k: int,
        intro_doc: int | None,
        title: str,
        pref_txt: str,
        pwid: int,
        qas_probe: list[tuple[str, str]],
    ):
        nonlocal pi
        tg = bw.world_tag(wid, data_seed)
        ptg = bw.world_tag(pwid, data_seed)
        role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
        pb, pc = make_passage_doc(ptg, pref_txt, N, bw.ROLE_PREFIX)
        tb, tc = make_qa_doc(tg, f"Title: {title}", qas_probe, N, role, mark_answers=True)
        p_bytes.extend(pb)
        p_bytes.extend(tb)
        p_cls.extend(pc)
        p_cls.extend(tc)
        intro_s = "" if intro_doc is None else str(intro_doc)
        p_csv.append(f"{pi},{wid},{kind},{var},{test_k},{pwid},{intro_s},{tg:06d},{ptg:06d},0.000000,0.000000\n")
        qa_probes_meta.append(
            {
                "probe": pi,
                "world": str(wid),
                "kind": kind,
                "variant": var,
                "title": title,
                "n_qas": len(qas_probe),
                "answers": [a for _, a in qas_probe],
            }
        )
        pi += 1

    for wi, w in enumerate(rec_worlds):
        wid = bw.world_id(3, wi)
        tqas = world_test_qas[wi]
        mid = max(1, len(tqas) // 2)
        groups = [tqas[:mid], tqas[mid:] or tqas[:1]]
        for off, grp in enumerate(groups):
            add_qa_probe(wid, "recurring", "ctx", docs_per_world + off, intro_docs[wi], w["title"], world_intro_texts[wi], wid, grp)
            fw = filler_worlds[filler_cur % len(filler_worlds)]
            fwid = bw.world_id(5, filler_cur)
            filler_cur += 1
            f_txt = f"Title: {fw['title']}\n{fw['contexts'][0]}\n"
            add_qa_probe(wid, "recurring", "after", docs_per_world + off, intro_docs[wi], w["title"], f_txt, fwid, grp)

    for ci, w in enumerate(ctrl_worlds):
        wid = bw.world_id(4, ci)
        intro_txt = f"Title: {w['title']}\n" + "\n\n".join(w["contexts"]) + "\n"
        tqas = w["qas"][:4]
        mid = max(1, len(tqas) // 2)
        groups = [tqas[:mid], tqas[mid:] or tqas[:1]]
        for off, grp in enumerate(groups):
            add_qa_probe(wid, "control", "ctx_control", 1 + off, None, w["title"], intro_txt, wid, grp)
            fw = filler_worlds[filler_cur % len(filler_worlds)]
            fwid = bw.world_id(5, filler_cur)
            filler_cur += 1
            f_txt = f"Title: {fw['title']}\n{fw['contexts'][0]}\n"
            add_qa_probe(wid, "control", "never", 1 + off, None, w["title"], f_txt, fwid, grp)

    (out_dir / "probe_blocked.bytes").write_bytes(p_bytes)
    (out_dir / "probe_blocked.cls").write_bytes(p_cls)
    (out_dir / "probe_blocked.nll").write_bytes(b"\x00" * (4 * len(p_bytes)))
    (out_dir / "probe_blocked.csv").write_text("".join(p_csv), encoding="utf-8", newline="\n")

    ev_csv = ["event,after_doc,kind,world,delay\n"]
    for ei, (after_doc, kind) in enumerate(events):
        ev_csv.append(f"{ei},{after_doc},{kind},,\n")
    (out_dir / "events_blocked.csv").write_text("".join(ev_csv), encoding="utf-8", newline="\n")

    (out_dir / "qa_map.json").write_text(
        json.dumps({"mode": "eval", "n_worlds": n_worlds, "n_controls": n_controls, "probes": qa_probes_meta}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n31_squad_qa_eval",
        "model_seed": 1,
        "data_seed": data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": 0.5,
        "tag_len": bw.TAG_LEN,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "splits": {
            "train": {"docs": 8, "windows": 8, "ctx_windows": 8, "paired": False, "bytes": len(stub_b), "true_bpb": 0.0},
            "val": {"docs": 8, "windows": 8, "paired": False, "bytes": len(stub_b), "true_bpb": 0.0},
        },
        "streams": {"blocked": {"docs": doc_idx, "probes": pi, "events": len(events)}},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return doc_idx, pi, len(events)


# ---------------------------------------------------------------------------
# Mode 3: Paraphrased Continual QA Belief Revision (`nt-qa-mutable`)
# ---------------------------------------------------------------------------

_ENT_PREFIX = [
    "Alderbrook", "Bramwell", "Cairnstone", "Dunmore", "Eldenvale", "Faircrest",
    "Greymoor", "Hartfield", "Ironwood", "Juniper", "Kestrel", "Larkspur",
    "Marrowbay", "Northwatch", "Oakhaven", "Pinecrest", "Quarryhill", "Redcliff",
    "Silverton", "Thornridge", "Uplands", "Vespera", "Windermere", "Yarrow",
]
_ENT_SUFFIX = [
    "Hydrological Institute", "Photonics Observatory", "Geothermal Consortium",
    "Maritime Archive", "Acoustic Laboratory", "Botanical Foundation",
    "Metallurgy Bureau", "Cartographic Trust",
]
_FIRST_NAMES = [
    "Helena", "Marcus", "Soraia", "Henrik", "Nadia", "Tobias", "Camille", "Darius",
    "Amina", "Lukas", "Beatriz", "Kieran", "Yael", "Gideon", "Paloma", "Ronan",
    "Freya", "Mateo", "Ingrid", "Cyrus", "Linnea", "Soren", "Miriam", "Tarek",
]
_LAST_NAMES = [
    "Vance", "Thorne", "Lindholm", "Kovacs", "Delgado", "Okafor", "Richter", "Bhatia",
    "Mercer", "Alvarez", "Halvorsen", "Sato", "Niemann", "Faraday", "Calderon", "Bauer",
    "Choudhury", "Gallagher", "Petrov", "Navarro", "Keller", "Haddad", "Morales", "Sinclair",
]
_CITIES = [
    "Gothenburg", "Ljubljana", "Coimbra", "Bergen", "Innsbruck", "Ghent", "Aarhus", "Trieste",
    "Basel", "Tartu", "Braga", "Uppsala", "Freiburg", "Graz", "Odense", "Padua",
    "Valdivia", "Dunedin", "Halifax", "Kanazawa", "Sendai", "Oaxaca", "Arequipa", "Hobart",
    "Tromso", "Rijeka", "Siena", "Bologna", "Pilsen", "Linz", "Zurich", "Bern",
    "Genoa", "Turin", "Bilbao", "Malaga", "Nantes", "Rennes", "Lille", "Bordeaux",
    "Exeter", "Durham", "York", "Bath", "Cork", "Galway", "Krakow", "Gdansk",
]
_PROJECTS = [
    "Halcyon", "Solstice", "Meridian", "Zephyr", "Aurelia", "Vanguard", "Catalyst", "Helios",
    "Borealis", "Valkyrie", "Echelon", "Aegis", "Calypso", "Hyperion", "Polaris", "Obsidian",
    "veridian", "Sovereign", "Equinox", "Pinnacle", "Albatross", "Labyrinth", "Monolith", "Tempest",
    "Cascade", "Zenith", "Stratos", "Beacon", "Citadel", "Horizon", "Nimbus", "Orchid",
    "Paragon", "Radiance", "Seraph", "Trident", "Umbra", "Vertex", "Wyvern", "Arcturus",
]
_SPECIALTIES = [
    "deep-sea acoustics", "quantum gravimetry", "glacier hydrology", "subsurface radar",
    "atmospheric lidar", "cryogenic optics", "tidal turbine design", "alpine ecology",
    "coastal sediment mapping", "terahertz imaging", "geomagnetic telemetry", "boreal forestry",
    "high-altitude meteorology", "permafrost coring", "isotope geochemistry", "solar spectroscopy",
    "autonomous sonar", "mycological genetics", "volcanic seismology", "estuary chemistry",
    "inertial navigation", "photovoltaic polymers", "thermal desalination", "bioluminescent assays",
]


_ENT_PREFIX_EXTRA = [
    "Ashford", "Bellwood", "Crestview", "Deepwater", "Eastwick", "Foxglove",
    "Glendale", "Highridge", "Ivorygate", "Kingsford", "Longreach", "Meadowbrook",
    "Norwich", "Oakridge", "Pebbleton", "Queensway", "Riverbend", "Stonebridge",
    "Timberline", "Valemont", "Westbrook", "Yewtree", "Brighton", "Clearwater",
]
_ENT_SUFFIX_EXTRA = [
    "Seismic Station", "Atmospheric Center", "Oceanographic Lab", "Cryogenics Society",
    "Astrophysics Guild", "Ecological Reserve", "Glaciology Council", "Mineralogy Works",
]


def _make_entity_facts(idx: int, rng: random.Random, large_pool: bool = False) -> tuple[str, dict[str, str], dict[str, str]]:
    prefixes = (_ENT_PREFIX + _ENT_PREFIX_EXTRA) if large_pool else _ENT_PREFIX
    suffixes = (_ENT_SUFFIX + _ENT_SUFFIX_EXTRA) if large_pool else _ENT_SUFFIX
    name = f"{prefixes[idx % len(prefixes)]} {suffixes[(idx // len(prefixes)) % len(suffixes)]}"
    if idx >= len(prefixes) * len(suffixes):
        name = f"{name} Division {idx}"

    def sample_facts(exclude: dict[str, str] | None = None) -> dict[str, str]:
        while True:
            director = f"Dr. {rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
            city = rng.choice(_CITIES)
            year = str(rng.randint(1962, 2024))
            project = f"Project {rng.choice(_PROJECTS).capitalize()}"
            spec = rng.choice(_SPECIALTIES)
            f = {"director": director, "city": city, "year": year, "project": project, "specialty": spec}
            if exclude is None or all(f[k] != exclude[k] for k in f):
                return f

    v1 = sample_facts(None)
    v2 = sample_facts(v1)
    return name, v1, v2


def _entity_dossier_docs(name: str, facts: dict[str, str], version_tag: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Build 4 stream documents (intro dossier + 3 narrative/study Q&A docs) for one entity state."""
    rev_note = "Updated Official Record" if version_tag == "v2" else "Official Directory Record"
    d0 = (
        f"Title: {name}\n"
        f"{rev_note}: {name} is currently led by {facts['director']} from its headquarters in {facts['city']}. "
        f"The current charter took effect in {facts['year']}. Its flagship program is {facts['project']}, "
        f"focusing primarily on {facts['specialty']}.\n\n"
        f"Operational Profile: Researchers at {name} in {facts['city']} report directly to {facts['director']}. "
        f"All field campaigns under {facts['project']} advance {facts['specialty']} using benchmarks established in {facts['year']}.\n"
    )
    d1_hdr = (
        f"Title: {name}\n"
        f"Leadership Briefing: Under {facts['director']}, {name} coordinates staff across {facts['city']} "
        f"to deliver milestones for {facts['project']} in {facts['specialty']}.\n"
    )
    d1_qas = [
        (f"Who serves as the director of {name}?", facts["director"]),
        (f"In which city is {name} headquartered?", facts["city"]),
    ]
    d2_hdr = (
        f"Title: {name}\n"
        f"Technical Digest: Initiated in {facts['year']}, the modern agenda of {name} centers on "
        f"{facts['specialty']} through its primary initiative {facts['project']}.\n"
    )
    d2_qas = [
        (f"What is the flagship project of {name}?", facts["project"]),
        (f"What scientific specialty defines {name}?", facts["specialty"]),
    ]
    d3_hdr = (
        f"Title: {name}\n"
        f"Annual Summary: {name} ({facts['city']}, charter {facts['year']}) continues {facts['project']} "
        f"under {facts['director']} with emphasis on {facts['specialty']}.\n"
    )
    d3_qas = [
        (f"What year did the current charter of {name} take effect?", facts["year"]),
        (f"Who leads {facts['project']} at {name}?", facts["director"]),
    ]
    return [(d0, []), (d1_hdr, d1_qas), (d2_hdr, d2_qas), (d3_hdr, d3_qas)]


def _paraphrased_probe_qas(name: str, facts: dict[str, str]) -> list[tuple[str, str]]:
    """Strictly paraphrased unseen questions (distinct phrasings from stream Q&As)."""
    return [
        (f"Which individual currently heads {name}?", facts["director"]),
        (f"Where are the main offices of {name} located?", facts["city"]),
        (f"Which headline initiative is operated by {name}?", facts["project"]),
        (f"Which research discipline is the core focus of {name}?", facts["specialty"]),
        (f"In what calendar year was the active charter of {name} enacted?", facts["year"]),
    ]


def build_mutable_qa_package(
    out_dir: Path,
    n_mutable: int,
    n_stable: int,
    n_controls: int,
    docs_per_phase: int,
    doc_len: int,
    cp_every_worlds: int,
    data_seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3103)

    w_tot = n_mutable + n_stable
    n_total_ent = w_tot + n_controls + 16
    use_large = (w_tot + n_controls) > 160
    entities = [_make_entity_facts(i, rng, large_pool=use_large) for i in range(n_total_ent)]
    rec_ents = entities[:w_tot]
    ctrl_ents = entities[w_tot : w_tot + n_controls]
    filler_ents = entities[w_tot + n_controls :]

    # Stub train/val
    stub_b = bytearray()
    stub_c = bytearray()
    for wi in range(8):
        name, v1, _ = filler_ents[wi % len(filler_ents)]
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        d_docs = _entity_dossier_docs(name, v1, "v1")
        pb, pc = make_passage_doc(tg, d_docs[0][0], N, bw.ROLE_PREFIX)
        tb, tc = make_qa_doc(tg, f"Title: {name}", _paraphrased_probe_qas(name, v1), N, bw.ROLE_CTX, mark_answers=True)
        stub_b.extend(pb)
        stub_b.extend(tb)
        stub_c.extend(pc)
        stub_c.extend(tc)
    (out_dir / "train.bytes").write_bytes(stub_b)
    (out_dir / "train.cls").write_bytes(stub_c)
    (out_dir / "train.nll").write_bytes(b"\x00" * (4 * len(stub_b)))
    (out_dir / "val.bytes").write_bytes(stub_b)
    (out_dir / "val.cls").write_bytes(stub_c)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(stub_b)))

    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    events: list[tuple[int, str]] = []
    first_intro_doc: dict[int, int] = {}
    rev_intro_doc: dict[int, int] = {}
    doc_idx = 0

    # Phase 1: all w_tot entities (v1)
    for wi in range(w_tot):
        wid = bw.world_id(3, wi)
        tg = bw.world_tag(wid, data_seed)
        name, v1, _ = rec_ents[wi]
        d_docs = _entity_dossier_docs(name, v1, "v1")
        intro_i = doc_idx
        first_intro_doc[wi] = intro_i
        for k in range(docs_per_phase):
            hdr, qas_k = d_docs[k % len(d_docs)]
            if k == 0:
                db, dc = make_passage_doc(tg, hdr, N, bw.ROLE_STREAM_INTRO)
            else:
                db, dc = make_qa_doc(tg, hdr, qas_k, N, bw.ROLE_STREAM_LATER, mark_answers=True)
            s_bytes.extend(db)
            s_cls.extend(dc)
            gap = 0 if k == 0 else (doc_idx - intro_i)
            doc_csv.append(f"{doc_idx},{wid},recurring,{k},{intro_i},{gap},{tg:06d},0.000000\n")
            doc_idx += 1
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == w_tot:
            events.append((doc_idx - 1, "checkpoint"))

    phase1_end_doc = doc_idx - 1

    # Phase 2: belief revision for mutable worlds 0..n_mutable-1 (v1 -> v2 under SAME #tag\n!)
    for wi in range(n_mutable):
        wid = bw.world_id(3, wi)
        tg = bw.world_tag(wid, data_seed)
        name, _, v2 = rec_ents[wi]
        d_docs = _entity_dossier_docs(name, v2, "v2")
        intro_i = doc_idx
        rev_intro_doc[wi] = intro_i
        for k in range(docs_per_phase):
            hdr, qas_k = d_docs[k % len(d_docs)]
            if k == 0:
                db, dc = make_passage_doc(tg, hdr, N, bw.ROLE_STREAM_INTRO)
            else:
                db, dc = make_qa_doc(tg, hdr, qas_k, N, bw.ROLE_STREAM_LATER, mark_answers=True)
            s_bytes.extend(db)
            s_cls.extend(dc)
            gap = 0 if k == 0 else (doc_idx - intro_i)
            doc_csv.append(f"{doc_idx},{wid},recurring,{k},{intro_i},{gap},{tg:06d},0.000000\n")
            doc_idx += 1
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == n_mutable:
            events.append((doc_idx - 1, "checkpoint"))

    (out_dir / "stream_blocked.bytes").write_bytes(s_bytes)
    (out_dir / "stream_blocked.cls").write_bytes(s_cls)
    (out_dir / "stream_blocked.nll").write_bytes(b"\x00" * (4 * len(s_bytes)))
    (out_dir / "stream_blocked.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

    # Build paraphrased QA probes matching build_n21_mutable.py `mutable_map.json` schema!
    p_bytes = bytearray()
    p_cls = bytearray()
    p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
    probe_roles: dict[str, str] = {}
    pi = 0
    filler_cur = 0

    def add_mut_probe(
        wid: int,
        kind: str,
        var: str,
        test_k: int,
        intro_doc: int | None,
        name: str,
        pref_txt: str,
        pwid: int,
        qas_probe: list[tuple[str, str]],
        role_label: str,
    ):
        nonlocal pi
        tg = bw.world_tag(wid, data_seed)
        ptg = bw.world_tag(pwid, data_seed)
        role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
        pb, pc = make_passage_doc(ptg, pref_txt, N, bw.ROLE_PREFIX)
        tb, tc = make_qa_doc(tg, f"Title: {name}", qas_probe, N, role, mark_answers=True)
        p_bytes.extend(pb)
        p_bytes.extend(tb)
        p_cls.extend(pc)
        p_cls.extend(tc)
        intro_s = "" if intro_doc is None else str(intro_doc)
        p_csv.append(f"{pi},{wid},{kind},{var},{test_k},{pwid},{intro_s},{tg:06d},{ptg:06d},0.000000,0.000000\n")
        probe_roles[str(pi)] = role_label
        pi += 1

    # Mutable worlds: v1_stale + v2_new paraphrased QA probes
    for wi in range(n_mutable):
        wid = bw.world_id(3, wi)
        name, v1, v2 = rec_ents[wi]
        v1_intro = _entity_dossier_docs(name, v1, "v1")[0][0]
        v2_intro = _entity_dossier_docs(name, v2, "v2")[0][0]
        qas_v1 = _paraphrased_probe_qas(name, v1)
        qas_v2 = _paraphrased_probe_qas(name, v2)

        add_mut_probe(wid, "recurring", "ctx", docs_per_phase, first_intro_doc[wi], name, v1_intro, wid, qas_v1, "mutable_v1_ctx")
        fn, fv1, _ = filler_ents[filler_cur % len(filler_ents)]
        fwid = bw.world_id(5, filler_cur)
        filler_cur += 1
        add_mut_probe(wid, "recurring", "after", docs_per_phase, first_intro_doc[wi], name, _entity_dossier_docs(fn, fv1, "v1")[0][0], fwid, qas_v1, "mutable_v1_stale")

        add_mut_probe(wid, "recurring", "ctx", docs_per_phase + 1, first_intro_doc[wi], name, v2_intro, wid, qas_v2, "mutable_v2_ctx")
        fn, fv1, _ = filler_ents[filler_cur % len(filler_ents)]
        fwid = bw.world_id(5, filler_cur)
        filler_cur += 1
        add_mut_probe(wid, "recurring", "after", docs_per_phase + 1, first_intro_doc[wi], name, _entity_dossier_docs(fn, fv1, "v1")[0][0], fwid, qas_v2, "mutable_v2_new")

    # Stable worlds: 2 paraphrased QA probes (same unchanging v1 facts)
    for wi in range(n_mutable, w_tot):
        wid = bw.world_id(3, wi)
        name, v1, _ = rec_ents[wi]
        v1_intro = _entity_dossier_docs(name, v1, "v1")[0][0]
        qas_v1 = _paraphrased_probe_qas(name, v1)
        for off, sub_qas in enumerate([qas_v1[:3], qas_v1[2:]]):
            add_mut_probe(wid, "recurring", "ctx", docs_per_phase + off, first_intro_doc[wi], name, v1_intro, wid, sub_qas, "stable_ctx")
            fn, fv1, _ = filler_ents[filler_cur % len(filler_ents)]
            fwid = bw.world_id(5, filler_cur)
            filler_cur += 1
            add_mut_probe(wid, "recurring", "after", docs_per_phase + off, first_intro_doc[wi], name, _entity_dossier_docs(fn, fv1, "v1")[0][0], fwid, sub_qas, "stable_after")

    # Controls
    for ci in range(n_controls):
        wid = bw.world_id(4, ci)
        name, v1, _ = ctrl_ents[ci]
        v1_intro = _entity_dossier_docs(name, v1, "v1")[0][0]
        qas_v1 = _paraphrased_probe_qas(name, v1)
        for off, sub_qas in enumerate([qas_v1[:3], qas_v1[2:]]):
            add_mut_probe(wid, "control", "ctx_control", 1 + off, None, name, v1_intro, wid, sub_qas, "control_ctx")
            fn, fv1, _ = filler_ents[filler_cur % len(filler_ents)]
            fwid = bw.world_id(5, filler_cur)
            filler_cur += 1
            add_mut_probe(wid, "control", "never", 1 + off, None, name, _entity_dossier_docs(fn, fv1, "v1")[0][0], fwid, sub_qas, "control_never")

    (out_dir / "probe_blocked.bytes").write_bytes(p_bytes)
    (out_dir / "probe_blocked.cls").write_bytes(p_cls)
    (out_dir / "probe_blocked.nll").write_bytes(b"\x00" * (4 * len(p_bytes)))
    (out_dir / "probe_blocked.csv").write_text("".join(p_csv), encoding="utf-8", newline="\n")

    ev_csv = ["event,after_doc,kind,world,delay\n"]
    for ei, (after_doc, kind) in enumerate(events):
        ev_csv.append(f"{ei},{after_doc},{kind},,\n")
    (out_dir / "events_blocked.csv").write_text("".join(ev_csv), encoding="utf-8", newline="\n")

    mutable_map = {
        "phase1_end_doc": phase1_end_doc,
        "phase2_end_doc": doc_idx - 1,
        "n_mutable": n_mutable,
        "n_stable": n_stable,
        "n_controls": n_controls,
        "mutable_worlds": [str(bw.world_id(3, wi)) for wi in range(n_mutable)],
        "stable_worlds": [str(bw.world_id(3, wi)) for wi in range(n_mutable, w_tot)],
        "probe_roles": probe_roles,
    }
    (out_dir / "mutable_map.json").write_text(json.dumps(mutable_map, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n31_qa_mutable_belief_revision",
        "model_seed": 1,
        "data_seed": data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": 0.5,
        "tag_len": bw.TAG_LEN,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "splits": {
            "train": {"docs": 8, "windows": 8, "ctx_windows": 8, "paired": False, "bytes": len(stub_b), "true_bpb": 0.0},
            "val": {"docs": 8, "windows": 8, "paired": False, "bytes": len(stub_b), "true_bpb": 0.0},
        },
        "streams": {"blocked": {"docs": doc_idx, "probes": pi, "events": len(events)}},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return doc_idx, pi, len(events)


# ---------------------------------------------------------------------------
# Mode 4 (N35): QA-Aware Keyer Training Stream (`nt-qa-keyer-train`, SQuAD train ONLY!)
# ---------------------------------------------------------------------------

def build_keyer_qa_package(
    out_dir: Path,
    squad_tr: list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]],
    n_worlds: int,
    docs_per_world: int,
    doc_len: int,
    data_seed: int,
):
    """Build a strictly disjoint SQuAD-train WorldStream for N35 QA-aware `keyer-train`.

    Each world has:
      - k == 0: passage intro doc (`Title: <title>\\n<context>\\n`) matching Task B stored episodes
      - k >= 1: pure QA probe docs (`Title: <title>\\nQuestion: <q>\\nAnswer: <a>\\n`) with NO
        leaked passage excerpt, so `keyer-train`'s causal pre-answer slicer aligns 1:1 with Task B!
    Up to 6 paragraphs per SQuAD train article are included so mini-batches contain hard
    same-article distractors (forcing question-to-passage semantic matching, not just Title copying).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3501)

    need_qas = max(3, docs_per_world - 1)
    worlds_pool: list[dict] = []
    for title, paras in squad_tr:
        sec_idx = 0
        for ctx, qas in paras:
            if len(qas) < need_qas or len(ctx) < 120:
                continue
            sec_idx += 1
            if sec_idx > 6:
                break
            worlds_pool.append(
                {
                    "title": title if sec_idx == 1 else f"{title} (Part {sec_idx})",
                    "context": ctx,
                    "qas": list(qas),
                }
            )
    if len(worlds_pool) < n_worlds:
        raise RuntimeError(f"Need {n_worlds} SQuAD train keyer worlds, built {len(worlds_pool)}")

    rng.shuffle(worlds_pool)
    rec_worlds = worlds_pool[:n_worlds]

    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    doc_idx = 0
    for wi, w in enumerate(rec_worlds):
        wid = bw.world_id(3, wi)
        tg = bw.world_tag(wid, data_seed)
        qas = list(w["qas"])
        rng.shuffle(qas)
        intro_i = doc_idx
        intro_txt = f"Title: {w['title']}\n{w['context']}\n"
        db0, dc0 = make_passage_doc(tg, intro_txt, N, bw.ROLE_STREAM_INTRO)
        s_bytes.extend(db0)
        s_cls.extend(dc0)
        doc_csv.append(f"{doc_idx},{wid},recurring,0,{intro_i},0,{tg:06d},0.000000\n")
        doc_idx += 1

        n_later = max(1, docs_per_world - 1)
        for k in range(1, n_later + 1):
            q_k = [qas[(k - 1) % len(qas)]]
            dbk, dck = make_qa_doc(tg, f"Title: {w['title']}", q_k, N, bw.ROLE_STREAM_LATER, mark_answers=True)
            s_bytes.extend(dbk)
            s_cls.extend(dck)
            gap = doc_idx - intro_i
            doc_csv.append(f"{doc_idx},{wid},recurring,{k},{intro_i},{gap},{tg:06d},0.000000\n")
            doc_idx += 1

    (out_dir / "stream_blocked.bytes").write_bytes(s_bytes)
    (out_dir / "stream_blocked.cls").write_bytes(s_cls)
    (out_dir / "stream_blocked.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n35_squad_qa_keyer_train",
        "model_seed": 1,
        "data_seed": data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": 0.5,
        "tag_len": bw.TAG_LEN,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "streams": {"blocked": {"docs": doc_idx, "worlds": n_worlds}},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return doc_idx, n_worlds


# ---------------------------------------------------------------------------
# Offline Synthetic Smoke Test
# ---------------------------------------------------------------------------

def _make_synthetic_squad(n_articles: int = 40) -> list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]]:
    rng = random.Random(31415)
    out = []
    for ai in range(n_articles):
        title = f"Synthetic Topic {ai}"
        paras = []
        for pi in range(4):
            city = _CITIES[(ai * 3 + pi) % len(_CITIES)]
            lead = f"Dr. {_FIRST_NAMES[(ai + pi) % len(_FIRST_NAMES)]} {_LAST_NAMES[(ai * 2 + pi) % len(_LAST_NAMES)]}"
            yr = str(1970 + (ai * 7 + pi) % 50)
            proj = f"Project {_PROJECTS[(ai + pi * 2) % len(_PROJECTS)].capitalize()}"
            ctx = (
                f"{title} section {pi} describes {proj} directed by {lead} in {city} since {yr}. "
                f"It studies {_SPECIALTIES[(ai + pi) % len(_SPECIALTIES)]} with public archival telemetry."
            )
            qas = [
                (f"Who directs {proj} in {title} section {pi}?", lead),
                (f"Where is {proj} located in {title} section {pi}?", city),
                (f"When did {proj} start in {title} section {pi}?", yr),
                (f"Which initiative is covered in {title} section {pi}?", proj),
                (f"What field does {proj} study in section {pi}?", _SPECIALTIES[(ai + pi) % len(_SPECIALTIES)]),
            ]
            paras.append((ctx, qas))
        out.append((title, paras))
    return out


def run_synthetic_smoke(out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    syn_squad = _make_synthetic_squad(60)
    # 1. SFT mode
    sft_dir = out_root / "smoke_sft"
    n_tr, n_val = build_sft_package(sft_dir, syn_squad, [], train_windows=64, val_pairs=16, enwiki_mix=0.0, doc_len=2048, data_seed=1)
    assert (sft_dir / "train.bytes").stat().st_size == n_tr * 4096
    assert (sft_dir / "val.bytes").stat().st_size == n_val * 4096
    cls_tr = (sft_dir / "train.cls").read_bytes()
    n_bf1_tr = sum(1 for b in cls_tr if (b & 0x0F) == bw.CLS_BODY_FIRST)
    assert n_bf1_tr > 0, "SFT train.cls must contain CLS_BODY_FIRST gold answer spans"

    # 2. Eval mode
    ev_dir = out_root / "smoke_eval"
    n_docs, n_probes, n_ev = build_eval_package(ev_dir, syn_squad, n_worlds=32, n_controls=8, docs_per_world=4, doc_len=2048, cp_every_worlds=16, data_seed=1)
    assert (ev_dir / "stream_blocked.bytes").stat().st_size == n_docs * 2048
    assert (ev_dir / "probe_blocked.bytes").stat().st_size == n_probes * 4096
    cls_ev = (ev_dir / "probe_blocked.cls").read_bytes()
    n_bf1_ev = sum(1 for b in cls_ev if (b & 0x0F) == bw.CLS_BODY_FIRST)
    assert n_bf1_ev > 0, "Eval probe_blocked.cls must contain CLS_BODY_FIRST gold answer spans"
    # Verify strict UTF-8 validity
    (ev_dir / "stream_blocked.bytes").read_bytes().decode("utf-8")
    (ev_dir / "probe_blocked.bytes").read_bytes().decode("utf-8")

    # 3. Mutable QA mode
    mut_dir = out_root / "smoke_mutable"
    m_docs, m_probes, m_ev = build_mutable_qa_package(mut_dir, n_mutable=16, n_stable=16, n_controls=4, docs_per_phase=4, doc_len=2048, cp_every_worlds=8, data_seed=1)
    assert (mut_dir / "stream_blocked.bytes").stat().st_size == m_docs * 2048
    assert (mut_dir / "probe_blocked.bytes").stat().st_size == m_probes * 4096
    mmap = json.loads((mut_dir / "mutable_map.json").read_text(encoding="utf-8"))
    assert mmap["n_mutable"] == 16 and mmap["n_stable"] == 16
    assert "mutable_v1_stale" in mmap["probe_roles"].values()
    assert "mutable_v2_new" in mmap["probe_roles"].values()
    (mut_dir / "stream_blocked.bytes").read_bytes().decode("utf-8")
    (mut_dir / "probe_blocked.bytes").read_bytes().decode("utf-8")

    # 4. N35 QA Keyer training stream mode
    key_dir = out_root / "smoke_keyer"
    k_docs, k_worlds = build_keyer_qa_package(key_dir, syn_squad, n_worlds=40, docs_per_world=4, doc_len=2048, data_seed=35)
    assert (key_dir / "stream_blocked.bytes").stat().st_size == k_docs * 2048
    k_txt = (key_dir / "stream_blocked.bytes").read_bytes().decode("utf-8")
    assert "\nQuestion: " in k_txt and "\nAnswer: " in k_txt
    assert "Passage:" not in k_txt, "Keyer QA later docs must NOT leak Passage: excerpts before Question:"

    print(
        f"N31/N35 QA smoke test PASSED: "
        f"sft({n_tr} tr, {n_val} val, bf1={n_bf1_tr} B), "
        f"eval({n_docs} docs, {n_probes} probes, {n_ev} cps, bf1={n_bf1_ev} B), "
        f"mutable({m_docs} docs, {m_probes} probes, {m_ev} cps), "
        f"keyer({k_docs} docs, {k_worlds} worlds)"
    )


def main():
    ap = argparse.ArgumentParser(description="Build N31/N35 Continual Factual QA, Keyer & Paraphrased Belief-Revision packages.")
    ap.add_argument("--mode", choices=["sft", "eval", "mutable", "keyer"], default="eval")
    ap.add_argument("--out", default="", help="Output package directory")
    ap.add_argument("--qa-cache", default="/content/cache_qa", help="SQuAD Parquet cache directory")
    ap.add_argument("--enwiki-cache", default="/content/cache_enwiki", help="Optional EnWiki Parquet cache dir (for sft fluency mix)")
    ap.add_argument("--enwiki-mix", type=float, default=0.25, help="Fraction of EnWiki fluency windows in sft mode (default 0.25)")
    ap.add_argument("--train-windows", type=int, default=24000, help="SFT train windows (default 24000)")
    ap.add_argument("--val-pairs", type=int, default=128, help="SFT paired val windows (default 128)")
    ap.add_argument("--worlds", type=int, default=128, help="Recurring worlds for eval mode (default 128)")
    ap.add_argument("--mutable-worlds", type=int, default=64, help="Mutable v1->v2 worlds for mutable mode (default 64)")
    ap.add_argument("--stable-worlds", type=int, default=64, help="Stable worlds for mutable mode (default 64)")
    ap.add_argument("--controls", type=int, default=16, help="Unseen control worlds (default 16)")
    ap.add_argument("--docs-per-world", type=int, default=4, help="Stream docs per world/phase (default 4)")
    ap.add_argument("--cp-every", type=int, default=32, help="Checkpoint cadence in worlds (default 32)")
    ap.add_argument("--doc-len", type=int, default=2048, help="Single document length in bytes (default 2048)")
    ap.add_argument("--data-seed", type=int, default=1)
    ap.add_argument("--split", choices=["train", "validation"], default="validation", help="SQuAD split for eval mode (default validation)")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run fast offline self-test of all 3 modes (no download)")
    args = ap.parse_args()

    t0 = time.time()
    if args.synthetic_smoke:
        out_root = Path(args.out) if args.out else Path("data/n31-qa-smoke")
        run_synthetic_smoke(out_root)
        return

    if not args.out:
        ap.error("--out is required unless --synthetic-smoke is set")
    out_dir = Path(args.out)
    qa_cache = Path(args.qa_cache)

    if args.mode == "sft":
        print(f"Loading rajpurkar/squad train split into {qa_cache}...")
        squad_tr = load_squad_grouped("train", qa_cache)
        print(f"  loaded {len(squad_tr)} SQuAD train articles")
        enw_chunked: list[tuple[str, list[bytes]]] = []
        if args.enwiki_mix > 0 and args.enwiki_cache:
            try:
                enw_chunked = bw.load_enwiki_chunked(
                    Path(args.enwiki_cache),
                    payload_len=args.doc_len - bw.TAG_LEN,
                    need_rec=2,
                    target_articles=4000,
                    shard_offset=10,
                )
                print(f"  loaded {len(enw_chunked)} EnWiki fluency articles for {args.enwiki_mix:.0%} mix")
            except Exception as e:
                print(f"  warning: EnWiki fluency mix unavailable ({e}); proceeding with pure SQuAD SFT")
        n_tr, n_val = build_sft_package(
            out_dir, squad_tr, enw_chunked, args.train_windows, args.val_pairs, args.enwiki_mix, args.doc_len, args.data_seed
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {n_tr} train windows, {n_val} val windows")
    elif args.mode == "eval":
        print(f"Loading rajpurkar/squad {args.split} split into {qa_cache}...")
        squad_va = load_squad_grouped(args.split, qa_cache)
        print(f"  loaded {len(squad_va)} SQuAD {args.split} articles")
        n_docs, n_probes, n_ev = build_eval_package(
            out_dir, squad_va, args.worlds, args.controls, args.docs_per_world, args.doc_len, args.cp_every, args.data_seed
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {n_docs} stream docs, {n_probes} probes, {n_ev} checkpoints")
    elif args.mode == "keyer":
        print(f"Loading rajpurkar/squad train split into {qa_cache} (strictly disjoint from validation)...")
        squad_tr = load_squad_grouped("train", qa_cache)
        print(f"  loaded {len(squad_tr)} SQuAD train articles")
        n_docs, n_w = build_keyer_qa_package(
            out_dir, squad_tr, args.worlds, args.docs_per_world, args.doc_len, args.data_seed
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {n_docs} stream docs across {n_w} QA keyer worlds")
    else:
        n_docs, n_probes, n_ev = build_mutable_qa_package(
            out_dir,
            args.mutable_worlds,
            args.stable_worlds,
            args.controls,
            args.docs_per_world,
            args.doc_len,
            args.cp_every,
            args.data_seed,
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {n_docs} stream docs, {n_probes} probes, {n_ev} checkpoints")


if __name__ == "__main__":
    main()
