#!/usr/bin/env python3
"""
N18 Sequential 4-Domain Lifelong WorldStream Builder (`nt-seq4-w1024`).

Assembles a single 1,024-world / 8,224-doc (16.8 MB) WorldStream package chaining
4 completely distinct authentic domains in exact quartile order:
  - Q1 (worlds   0..255): Unseen English Wikipedia (`shard-offset 20`, 100% disjoint from n16-144k)
  - Q2 (worlds 256..511): Scientific arXiv Papers (`common-pile/arxiv_papers`)
  - Q3 (worlds 512..767): Python Source Code      (`codeparrot/codeparrot-clean`)
  - Q4 (worlds 768..1023): Literary PG-19 Books   (`emozilla/pg19`)

Also reserves 32 unseen controls (8 per domain) and 32 episodic worlds (8 per domain),
writes both `blocked` (strict sequential EnWiki -> arXiv -> Code -> Books) and `interleaved`
(all 4 domains interleaved) schedules, and saves `domain_map.json` so downstream analysis
extracts the exact 4x4 sequential domain forgetting / transfer matrix across all 16 checkpoints.
"""

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

# Reuse exact WorldStream v1 helpers & Parquet loaders from build_n6_wiki.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_n6_wiki as bw


DOMAINS = ["enwiki", "arxiv", "code", "books"]


def compute_stopwords(pool: list[tuple[str, list[bytes]]], top_n: int) -> set[bytes]:
    wc: collections.Counter[bytes] = collections.Counter()
    for _, chs in pool[: min(2000, len(pool))]:
        for c in chs[:3]:
            for m in bw.WORD_RE.finditer(c):
                w = m.group(0).lower()
                if len(w) >= 4:
                    wc[w] += 1
    return {w for w, _ in wc.most_common(top_n)}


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
    if len(rem) < n_fillers + 16:
        raise RuntimeError(f"[{name}] Need {n_fillers + 16} filler/stopword docs, found {len(rem)}")
    fillers = rem[:n_fillers]
    sw_pool = rem[n_fillers:]
    sw = compute_stopwords(sw_pool, stopwords_n)
    print(f"  [{name}] rec={len(rec_arts)}, ep={len(ep_arts)}, ctrl={len(ctrl_arts)}, fillers={len(fillers)}, sw_pool={len(sw_pool)}")
    return rec_arts, ep_arts, ctrl_arts, fillers, sw


def main():
    ap = argparse.ArgumentParser(description="Build N18 sequential 4-domain 1,024-world lifelong WorldStream package.")
    ap.add_argument("--out", required=True, help="Output package directory (e.g. data/nt-seq4-w1024)")
    ap.add_argument("--enwiki-cache", default="/content/cache_enwiki", help="EnWiki Parquet cache dir")
    ap.add_argument("--ood-cache", default="/content/cache_ood", help="OOD Parquet cache dir")
    ap.add_argument("--doc-len", type=int, default=2048, help="Single document length in bytes")
    ap.add_argument("--worlds-per-domain", type=int, default=256, help="Recurring worlds per domain (x4 total)")
    ap.add_argument("--docs-per-world", type=int, default=8, help="Stream docs per recurring world")
    ap.add_argument("--episodic-per-domain", type=int, default=8, help="Episodic worlds per domain (x4 total)")
    ap.add_argument("--controls-per-domain", type=int, default=8, help="Control worlds per domain (x4 total)")
    ap.add_argument("--tests-per-world", type=int, default=2, help="Held-out test chunks per world")
    ap.add_argument("--blocked-cp-every", type=int, default=64, help="Blocked checkpoint cadence (64 = 4 checkpoints/domain)")
    ap.add_argument("--schedules", default="blocked,interleaved", help="Comma-separated schedules")
    ap.add_argument("--data-seed", type=int, default=1)
    ap.add_argument("--stopwords", type=int, default=500)
    ap.add_argument("--enwiki-shard-offset", type=int, default=20, help="EnWiki Parquet shard offset (default 20)")
    ap.add_argument("--ood-shard-offset", type=int, default=0, help="OOD Parquet shard offset (default 0)")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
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
    target_per_domain = max(1600, W_d + E_d + C_d + n_fill_d + 400)

    # Load all 4 domains (reusing already-cached Parquet shards!)
    rec_all: list[tuple[str, list[bytes]]] = []
    rec_dom: list[str] = []
    rec_vocabs: list[set[bytes]] = []
    ep_all: list[tuple[str, list[bytes]]] = []
    ep_dom: list[str] = []
    ep_vocabs: list[set[bytes]] = []
    ctrl_all: list[tuple[str, list[bytes]]] = []
    ctrl_dom: list[str] = []
    ctrl_vocabs: list[set[bytes]] = []
    fillers_all: list[tuple[str, list[bytes]]] = []

    for d_idx, dom in enumerate(DOMAINS):
        print(f"Loading domain {d_idx + 1}/4: {dom} (target {target_per_domain} docs, need {W_d} long >= {need_rec} chunks)...")
        if dom == "enwiki":
            chunked = bw.load_enwiki_chunked(
                Path(args.enwiki_cache),
                payload_len=payload_len,
                need_rec=need_rec,
                target_articles=max(target_per_domain, 2500),
                shard_offset=args.enwiki_shard_offset,
                min_long_needed=max(512, W_d + 64),
            )
        else:
            chunked = bw.load_hf_ood_chunked(
                dom,
                Path(args.ood_cache),
                payload_len=payload_len,
                need_rec=need_rec,
                target_articles=target_per_domain,
                shard_offset=args.ood_shard_offset,
                min_long_needed=max(512, W_d + 64),
            )
        r_a, e_a, c_a, f_a, sw = partition_domain(
            dom, chunked, W_d, E_d, C_d, need_rec, need_ep, n_fill_d, args.stopwords, seed=100 + d_idx
        )
        for a in r_a:
            rec_all.append(a)
            rec_dom.append(dom)
            rec_vocabs.append(bw.extract_intro_vocab(a[1][0], sw))
        for a in e_a:
            ep_all.append(a)
            ep_dom.append(dom)
            ep_vocabs.append(bw.extract_intro_vocab(a[1][0], sw))
        for a in c_a:
            ctrl_all.append(a)
            ctrl_dom.append(dom)
            ctrl_vocabs.append(bw.extract_intro_vocab(a[1][0], sw))
        fillers_all.extend(f_a)

    W_tot = len(rec_all)
    E_tot = len(ep_all)
    C_tot = len(ctrl_all)
    stream_arts = rec_all + ep_all
    stream_vocabs = rec_vocabs + ep_vocabs

    # Write tiny valid train/val stubs (stream-only package)
    stub_tr = bytearray()
    stub_tr_cls = bytearray()
    for wi in range(8):
        _, ch_a = fillers_all[wi % len(fillers_all)]
        tag_a = bw.world_tag(bw.world_id(0, wi), args.data_seed)
        pb, pc = bw.make_intro_doc(tag_a, ch_a[0], bw.ROLE_PREFIX)
        tb, tc = bw.make_later_doc(tag_a, ch_a[1], set(), bw.ROLE_CTX)
        stub_tr.extend(pb); stub_tr.extend(tb)
        stub_tr_cls.extend(pc); stub_tr_cls.extend(tc)
    (out_dir / "train.bytes").write_bytes(stub_tr)
    (out_dir / "train.cls").write_bytes(stub_tr_cls)
    (out_dir / "train.nll").write_bytes(b"\x00" * (4 * len(stub_tr)))
    (out_dir / "val.bytes").write_bytes(stub_tr)
    (out_dir / "val.cls").write_bytes(stub_tr_cls)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(stub_tr)))

    # Write stream schedules (`blocked` = sequential EnWiki -> arXiv -> Code -> Books; `interleaved` = mixed)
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
            checkpoints=16,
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
                db, dc = bw.make_later_doc(tg, chs[k], stream_vocabs[widx], bw.ROLE_STREAM_LATER)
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
            else:
                _, test_chs = stream_arts[widx]
                iv = stream_vocabs[widx]
            test_payload = test_chs[p["test_k"]]
            if p["prefix_filler"] is None:
                pref_payload = test_chs[0]
            else:
                _, f_chs = fillers_all[p["prefix_filler"] % len(fillers_all)]
                pref_payload = f_chs[0]
            role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
            pb, pc = bw.make_intro_doc(ptg, pref_payload, bw.ROLE_PREFIX)
            tb, tc = bw.make_later_doc(tg, test_payload, iv, role)
            p_bytes.extend(pb); p_bytes.extend(tb)
            p_cls.extend(pc); p_cls.extend(tc)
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

    # Save exact world -> domain map for 4x4 sequential transfer / forgetting analysis
    domain_map = {
        "domains": DOMAINS,
        "recurring": {str(bw.world_id(3, i)): rec_dom[i] for i in range(W_tot)},
        "episodic": {str(bw.world_id(3, W_tot + i)): ep_dom[i] for i in range(E_tot)},
        "control": {str(bw.world_id(4, i)): ctrl_dom[i] for i in range(C_tot)},
    }
    (out_dir / "domain_map.json").write_text(json.dumps(domain_map, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "seq4_enwiki_arxiv_code_books",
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
    print(f"Wrote sequential 4-domain lifelong package ({W_tot} worlds / {stream_meta[schedules[0]]['docs']} docs) to {out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
