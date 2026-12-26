#!/usr/bin/env python3
"""
N40 10K+-Episode Continual Episodic Retrieval & Multi-Hop Stress-Test Builder (`nt-scale10k-eval`).

Builds a strictly disjoint `10,240`-episode WorldStream v1 package combining:
  - `512` real human-written SQuAD `val` worlds (`recurring`, with unseen `after` Q/A probes)
  - `192` real human-written HotpotQA `val` 2-hop worlds (`192` Hop-1 `recurring` + `192` Hop-2 `episodic`
    articles + `multihop_map.json` + unseen 2-hop `after` Q/A probes)
  - `9,344` real unseen English Wikipedia background distractor episodes (`episodic`, strictly disjoint
    from `n28` train shards `0..19` and `n17` eval shards `20..25`, `docs_per_world = 1`)
  - `64` unseen control worlds (`32` SQuAD `val` + `32` EnWiki, for precise control FP% at `10K+` scale)

Because background distractors are marked `world_kind = episodic` with `k = 0` (`1` doc each):
  - `EpisodicStore` (`--epi-cap 10240`) ingests ALL `10,240` authentic episodes (`20.9 MB` stream).
  - `recall --task-d-only` embeds all `10,240` slots and evaluates Task D (`literal_cue` + `cross_para`,
    plus per-query latency `ms/q`) across all `704` recurring queries + `64` unseen controls against
    the full `10,240`-episode memory — cleanly comparing exact linear scan vs 2-level spherical IVF
    and `z_mv_sem` vs EVT `--epi-rerank` in ~1 minute on Colab L4!
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_n6_wiki as bw
import build_n31_qa as qa31
import build_n36_multihop as mh36


def _load_enwiki_distractors(
    cache_dir: Path,
    n_needed: int,
    shard_offset: int,
    exclude_titles: set[str],
    doc_len: int,
) -> list[tuple[str, str]]:
    """Stream `n_needed` unique EnWiki articles (title, lead_text) from unseen Parquet shards."""
    import pyarrow.parquet as pq  # type: ignore

    n_shards = 41
    shard_order = [((i + shard_offset) * 7) % n_shards for i in range(n_shards)]
    cache_dir.mkdir(parents=True, exist_ok=True)

    out: list[tuple[str, str]] = []
    seen = set(exclude_titles)
    t0 = time.time()
    for idx, s in enumerate(shard_order):
        if len(out) >= n_needed:
            break
        pf_path = cache_dir / f"enwiki_20231101_{s:05d}_of_00041.parquet"
        url = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{s:05d}-of-00041.parquet"
        if not pf_path.exists():
            print(f"  [{idx + 1}/{n_shards}] Downloading enwiki shard {s:02d}/41 -> {pf_path.name}...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=4096, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, text in zip(titles, texts):
                if not title or not text:
                    continue
                t_clean = qa31._norm_line(str(title))
                if len(t_clean) < 4 or "(disambiguation)" in t_clean or t_clean.startswith("List of "):
                    continue
                t_key = t_clean.lower()
                if t_key in seen:
                    continue
                if len(text) < 400:
                    continue
                body = qa31._norm_line(str(text)[: doc_len * 2])
                if len(body) < 200:
                    continue
                seen.add(t_key)
                out.append((t_clean, body))
                if len(out) >= n_needed:
                    break
            if len(out) >= n_needed:
                break
        print(f"  enwiki shard {s:02d}: {len(out)}/{n_needed} distractors [{time.time() - t0:.1f}s]")
    if len(out) < n_needed:
        raise RuntimeError(f"Only found {len(out)} EnWiki distractors, needed {n_needed}")
    return out


def build_scale10k(
    out_dir: Path,
    squad_cache: Path,
    hotpot_cache: Path,
    enwiki_cache: Path,
    total_episodes: int = 10240,
    n_squad: int = 512,
    n_hotpot: int = 192,
    n_controls: int = 64,
    enwiki_shard_offset: int = 30,
    doc_len: int = 2048,
    data_seed: int = 40,
    split: str = "validation",
) -> tuple[int, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 4001)

    # 1. Load SQuAD worlds (`split` = validation for eval, train for disjoint controller calibration)
    squad_val = qa31.load_squad_grouped(split, squad_cache)
    squad_pool: list[dict] = []
    for title, paras in squad_val:
        if len(paras) >= 2:
            for pi_p, (ctx, qas) in enumerate(paras):
                if len(qas) >= 2 and len(ctx) >= 200:
                    part_t = f"{title} (Part {pi_p + 1})" if len(paras) > 1 else title
                    squad_pool.append({"title": part_t, "base_title": title.lower(), "ctx": ctx, "qas": qas})
    rng.shuffle(squad_pool)

    # Keep article-disjoint controls from SQuAD!
    n_ctrl_squad = n_controls // 2
    n_ctrl_enw = n_controls - n_ctrl_squad
    ctrl_squad: list[dict] = []
    ctrl_base_titles: set[str] = set()
    rec_squad: list[dict] = []
    for item in squad_pool:
        if len(ctrl_squad) < n_ctrl_squad and item["base_title"] not in ctrl_base_titles:
            ctrl_squad.append(item)
            ctrl_base_titles.add(item["base_title"])
    for item in squad_pool:
        if item["base_title"] in ctrl_base_titles:
            continue
        rec_squad.append(item)
        if len(rec_squad) >= n_squad:
            break
    if len(rec_squad) < n_squad:
        raise RuntimeError(f"Only found {len(rec_squad)} SQuAD worlds, needed {n_squad}")

    # 2. Load HotpotQA 2-hop items (disjoint titles from controls)
    hp_raw = mh36.load_hotpot_items(split, hotpot_cache, max_items=4000)
    rng.shuffle(hp_raw)
    used_hp_titles: set[str] = set(ctrl_base_titles)
    for w in rec_squad:
        used_hp_titles.add(w["base_title"])
    rec_hotpot: list[dict] = []
    for ex in hp_raw:
        t1k = ex["hop1_title"].lower()
        t2k = ex["hop2_title"].lower()
        if t1k == t2k or t1k in used_hp_titles or t2k in used_hp_titles:
            continue
        used_hp_titles.add(t1k)
        used_hp_titles.add(t2k)
        rec_hotpot.append(ex)
        if len(rec_hotpot) >= n_hotpot:
            break
    if len(rec_hotpot) < n_hotpot:
        raise RuntimeError(f"Only found {len(rec_hotpot)} HotpotQA items, needed {n_hotpot}")

    # 3. Load unseen EnWiki distractors + EnWiki controls + filler prefixes
    n_bg_need = max(0, total_episodes - n_squad - 2 * n_hotpot)
    n_enw_total = n_bg_need + n_ctrl_enw + 16
    enw_articles = _load_enwiki_distractors(enwiki_cache, n_enw_total, enwiki_shard_offset, used_hp_titles, N)
    bg_enw = enw_articles[:n_bg_need]
    ctrl_enw = enw_articles[n_bg_need : n_bg_need + n_ctrl_enw]
    filler_enw = enw_articles[n_bg_need + n_ctrl_enw :]

    # Small valid train/val stubs
    stub_b = bytearray()
    stub_c = bytearray()
    for wi in range(8):
        ft, fb = filler_enw[wi % len(filler_enw)]
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        pb, pc = qa31.make_passage_doc(tg, f"Title: {ft}\n{fb}\n", N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_passage_doc(tg, f"Title: {ft}\n{fb[256:]}\n", N, bw.ROLE_CTX)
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

    # 4. Build unified 10,240-episode stream (interleaved positions across the 10K timeline!)
    # Each entry: (kind_tag, payload_dict)
    #   - SQuAD worlds: recurring (`wid = world_id(3, 0..n_squad-1)`)
    #   - HotpotQA Hop-1: recurring (`wid = world_id(3, n_squad..n_squad+n_hotpot-1)`)
    #   - HotpotQA Hop-2: episodic (`wid = world_id(2, 0..n_hotpot-1)`)
    #   - EnWiki distractors: episodic (`wid = world_id(2, n_hotpot..n_hotpot+n_bg_need-1)`)
    stream_entries: list[tuple[int, str, str]] = []  # (wid, world_kind, text)
    squad_meta: list[tuple[int, int, dict]] = []  # (wid, tag, item)
    for si, item in enumerate(rec_squad):
        wid = bw.world_id(3, si)
        tg = bw.world_tag(wid, data_seed)
        txt = f"Title: {item['title']}\n{item['ctx']}\n"
        stream_entries.append((wid, "recurring", txt))
        squad_meta.append((wid, tg, item))

    hp_meta: list[tuple[int, int, int, int, dict]] = []  # (wid1, tag1, wid2, tag2, ex)
    for hi, ex in enumerate(rec_hotpot):
        wid1 = bw.world_id(3, n_squad + hi)
        wid2 = bw.world_id(2, hi)
        tg1 = bw.world_tag(wid1, data_seed)
        tg2 = bw.world_tag(wid2, data_seed)
        stream_entries.append((wid2, "episodic", f"Title: {ex['hop2_title']}\n{ex['hop2_text']}\n"))
        stream_entries.append((wid1, "recurring", f"Title: {ex['hop1_title']}\n{ex['hop1_text']}\n"))
        hp_meta.append((wid1, tg1, wid2, tg2, ex))

    for bi, (bt, bb) in enumerate(bg_enw):
        wid = bw.world_id(2, n_hotpot + bi)
        stream_entries.append((wid, "episodic", f"Title: {bt}\n{bb}\n"))

    rng.shuffle(stream_entries)

    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    wid_to_intro_doc: dict[int, int] = {}
    for doc_idx, (wid, wkind, txt) in enumerate(stream_entries):
        tg = bw.world_tag(wid, data_seed)
        db, dc = qa31.make_passage_doc(tg, txt, N, bw.ROLE_STREAM_INTRO)
        s_bytes.extend(db)
        s_cls.extend(dc)
        wid_to_intro_doc[wid] = doc_idx
        doc_csv.append(f"{doc_idx},{wid},{wkind},0,{doc_idx},0,{tg:06d},0.000000\n")

    n_docs = len(stream_entries)
    (out_dir / "stream_blocked.bytes").write_bytes(s_bytes)
    (out_dir / "stream_blocked.cls").write_bytes(s_cls)
    (out_dir / "stream_blocked.nll").write_bytes(b"\x00" * (4 * len(s_bytes)))
    (out_dir / "stream_blocked.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

    # 5. Build held-out probes (1 ctx + 1 after per SQuAD & HotpotQA world; 1 ctx_control + 1 never per control)
    p_bytes = bytearray()
    p_cls = bytearray()
    p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
    qa_probes_meta: list[dict] = []
    mh_probes_meta: list[dict] = []
    pi = 0
    filler_cur = 0

    def add_probe(wid: int, kind: str, var: str, intro_doc: int | None, pref_txt: str, pwid: int, test_bytes: bytes, test_cls: bytes, title: str, answers: list[str], hop_tags: list[int] | None = None):
        nonlocal pi
        tg = bw.world_tag(wid, data_seed)
        ptg = bw.world_tag(pwid, data_seed)
        pb, pc = qa31.make_passage_doc(ptg, pref_txt, N, bw.ROLE_PREFIX)
        p_bytes.extend(pb)
        p_bytes.extend(test_bytes)
        p_cls.extend(pc)
        p_cls.extend(test_cls)
        intro_s = "" if intro_doc is None else str(intro_doc)
        p_csv.append(f"{pi},{wid},{kind},{var},1,{pwid},{intro_s},{tg:06d},{ptg:06d},0.000000,0.000000\n")
        qa_probes_meta.append({"probe": pi, "world": str(wid), "kind": kind, "variant": var, "title": title, "n_qas": len(answers), "answers": answers})
        if hop_tags is not None:
            mh_probes_meta.append({"probe": pi, "hop_tags": hop_tags})
        pi += 1

    # SQuAD probes (unseen human-written question; NO title hint in question body to stress semantic retrieval!)
    for wid, tg, item in squad_meta:
        intro_i = wid_to_intro_doc[wid]
        q_use = item["qas"][:2]
        pref_ctx = f"Title: {item['title']}\n{item['ctx']}\n"
        tb_ctx, tc_ctx = qa31.make_qa_doc(tg, f"Title: {item['title']}", q_use, N, bw.ROLE_CTX, mark_answers=True)
        add_probe(wid, "recurring", "ctx", intro_i, pref_ctx, wid, tb_ctx, tc_ctx, item["title"], [a for _, a in q_use])

        ft, fb = filler_enw[filler_cur % len(filler_enw)]
        fwid = bw.world_id(4, n_controls + filler_cur)
        filler_cur += 1
        tb_aft, tc_aft = qa31.make_qa_doc(tg, f"Title: {item['title']}", q_use, N, bw.ROLE_AFTER, mark_answers=True)
        add_probe(wid, "recurring", "after", intro_i, f"Title: {ft}\n{fb}\n", fwid, tb_aft, tc_aft, item["title"], [a for _, a in q_use])

    # HotpotQA 2-hop probes
    for wid1, tg1, wid2, tg2, ex in hp_meta:
        intro_i = wid_to_intro_doc[wid1]
        qa_pair = [(ex["question"], ex["answer"])]
        pref_ctx = f"Title: {ex['hop1_title']}\n{ex['hop1_text'][:750]}\n\nTitle: {ex['hop2_title']}\n{ex['hop2_text'][:750]}\n"
        tb_ctx, tc_ctx = qa31.make_qa_doc(tg1, "", qa_pair, N, bw.ROLE_CTX, mark_answers=True)
        add_probe(wid1, "recurring", "ctx", intro_i, pref_ctx, wid1, tb_ctx, tc_ctx, ex["hop1_title"], [ex["answer"]])

        ft, fb = filler_enw[filler_cur % len(filler_enw)]
        fwid = bw.world_id(4, n_controls + filler_cur)
        filler_cur += 1
        tb_aft, tc_aft = qa31.make_qa_doc(tg1, "", qa_pair, N, bw.ROLE_AFTER, mark_answers=True)
        add_probe(wid1, "recurring", "after", intro_i, f"Title: {ft}\n{fb}\n", fwid, tb_aft, tc_aft, ex["hop1_title"], [ex["answer"]], hop_tags=[tg1, tg2])

    # Unseen controls (32 SQuAD + 32 EnWiki)
    for ci, item in enumerate(ctrl_squad):
        wid = bw.world_id(4, ci)
        tg = bw.world_tag(wid, data_seed)
        q_use = item["qas"][:2]
        pref_ctx = f"Title: {item['title']}\n{item['ctx']}\n"
        tb_c, tc_c = qa31.make_qa_doc(tg, f"Title: {item['title']}", q_use, N, bw.ROLE_CTX, mark_answers=True)
        add_probe(wid, "control", "ctx_control", None, pref_ctx, wid, tb_c, tc_c, item["title"], [a for _, a in q_use])

        ft, fb = filler_enw[filler_cur % len(filler_enw)]
        fwid = bw.world_id(4, n_controls + filler_cur)
        filler_cur += 1
        tb_n, tc_n = qa31.make_qa_doc(tg, f"Title: {item['title']}", q_use, N, bw.ROLE_NEVER, mark_answers=True)
        add_probe(wid, "control", "never", None, f"Title: {ft}\n{fb}\n", fwid, tb_n, tc_n, item["title"], [a for _, a in q_use])

    for ci_e, (ct, cb) in enumerate(ctrl_enw):
        wid = bw.world_id(4, n_ctrl_squad + ci_e)
        tg = bw.world_tag(wid, data_seed)
        pref_ctx = f"Title: {ct}\n{cb[:1200]}\n"
        body_tail = cb[300:] if len(cb) > 450 else cb
        tb_c, tc_c = qa31.make_passage_doc(tg, f"Title: {ct}\n{body_tail}\n", N, bw.ROLE_CTX)
        add_probe(wid, "control", "ctx_control", None, pref_ctx, wid, tb_c, tc_c, ct, [])

        ft, fb = filler_enw[filler_cur % len(filler_enw)]
        fwid = bw.world_id(4, n_controls + filler_cur)
        filler_cur += 1
        tb_n, tc_n = qa31.make_passage_doc(tg, f"{body_tail}\n", N, bw.ROLE_NEVER)
        add_probe(wid, "control", "never", None, f"Title: {ft}\n{fb}\n", fwid, tb_n, tc_n, ct, [])

    (out_dir / "probe_blocked.bytes").write_bytes(p_bytes)
    (out_dir / "probe_blocked.cls").write_bytes(p_cls)
    (out_dir / "probe_blocked.nll").write_bytes(b"\x00" * (4 * len(p_bytes)))
    (out_dir / "probe_blocked.csv").write_text("".join(p_csv), encoding="utf-8", newline="\n")

    # Single final checkpoint event (fast frozen pass!)
    ev_csv = f"event,after_doc,kind,world,delay\n0,{n_docs - 1},checkpoint,,\n"
    (out_dir / "events_blocked.csv").write_text(ev_csv, encoding="utf-8", newline="\n")

    (out_dir / "qa_map.json").write_text(
        json.dumps({"mode": "scale10k", "total_episodes": n_docs, "n_squad": n_squad, "n_hotpot": n_hotpot, "n_bg_enwiki": n_bg_need, "n_controls": n_controls, "probes": qa_probes_meta}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "multihop_map.json").write_text(
        json.dumps({"mode": "scale10k", "probes": mh_probes_meta}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n40_scale10k_eval",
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
        "streams": {"blocked": {"docs": n_docs, "probes": pi, "events": 1}},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Built {out_dir}: {n_docs} episodes ({n_squad} SQuAD + {2 * n_hotpot} HotpotQA + {n_bg_need} EnWiki), {pi} probes ({n_controls} controls)")
    return n_docs, pi, 1


def main():
    ap = argparse.ArgumentParser(description="N40 10K+-episode retrieval stress-test builder")
    ap.add_argument("--out", type=Path, default=Path("data/nt-scale10k-eval"))
    ap.add_argument("--qa-cache", type=Path, default=Path("/content/cache_qa"))
    ap.add_argument("--hotpot-cache", type=Path, default=Path("/content/cache_hotpot"))
    ap.add_argument("--enwiki-cache", type=Path, default=Path("/content/cache_enwiki"))
    ap.add_argument("--total-episodes", type=int, default=10240)
    ap.add_argument("--squad-worlds", type=int, default=512)
    ap.add_argument("--hotpot-worlds", type=int, default=192)
    ap.add_argument("--controls", type=int, default=64)
    ap.add_argument("--enwiki-shard-offset", type=int, default=30)
    ap.add_argument("--doc-len", type=int, default=2048)
    ap.add_argument("--data-seed", type=int, default=40)
    ap.add_argument("--split", choices=["train", "validation"], default="validation")
    args = ap.parse_args()
    build_scale10k(
        out_dir=args.out,
        squad_cache=args.qa_cache,
        hotpot_cache=args.hotpot_cache,
        enwiki_cache=args.enwiki_cache,
        total_episodes=args.total_episodes,
        n_squad=args.squad_worlds,
        n_hotpot=args.hotpot_worlds,
        n_controls=args.controls,
        enwiki_shard_offset=args.enwiki_shard_offset,
        doc_len=args.doc_len,
        data_seed=args.data_seed,
        split=args.split,
    )


if __name__ == "__main__":
    main()
