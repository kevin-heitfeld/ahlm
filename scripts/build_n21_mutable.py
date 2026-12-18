#!/usr/bin/env python3
"""
N21 Mutable-World Belief-Revision WorldStream Builder (`nt-mutable-w256`).

Tests whether a continual learner can **revise / overwrite** stale beliefs when facts change,
while keeping untouched worlds and general language completely intact:

  - Worlds   0..127 (`128` Mutable worlds): each world `w` is paired with TWO completely distinct
    unseen English Wikipedia articles `(Art_A[w], Art_B[w])` sharing the same world tag `#XXXXXX\n`.
  - Worlds 128..255 (`128` Stable worlds): each world `w` has a single unchanging article `Art_S[w]`.
  - Controls (`16` unseen worlds): never introduced.

Stream schedule (`blocked`, `1,536` docs = `3.15 MB`):
  - **Phase 1 (docs 0..1023):** All `256` worlds presented (`4` docs/world = intro `k=0` + `k=1,2,3`):
      mutable worlds present `Art_A[w]` (v1); stable worlds present `Art_S[w]`.
      Checkpoints every `32` worlds (`cp_mid` at `after_doc = 1023`).
  - **Phase 2 — Belief Revision (docs 1024..1535):** Mutable worlds `0..127` receive a **revision
      intro (`k=0`, `header_world`)** introducing `Art_B[w]` (v2) under the SAME `#tag\n`, followed
      by `k=1,2,3` body docs of `Art_B[w]`. Stable worlds `128..255` are NEVER revisited in Phase 2.
      Checkpoints every `32` revised worlds (`cp_end` at `after_doc = 1535`).

Probes & `mutable_map.json`:
  - Every mutable world has held-out `after` & `ctx` probes for BOTH `v1_stale` (`Art_A[w]`) and
    `v2_new` (`Art_B[w]`), enabling exact measurement of:
      1. Pre-revision learning (`v1@mid` and `stable@mid`)
      2. New-belief adoption (`v2@end`)
      3. Stale-belief override margin (`v2@end` vs `v1@end` BPB, and `recall` `new_hits` vs `stale_hits`)
      4. Collateral stability (`stable@end` and held-out EnWiki forgetting)
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_n6_wiki as bw
import build_n18_multidomain as b18


def build_package(
    out_dir: Path,
    chunked: list[tuple[str, list[bytes]]],
    n_mutable: int,
    n_stable: int,
    n_controls: int,
    docs_per_phase: int,
    doc_len: int,
    cp_every_worlds: int,
    stopwords_n: int,
    data_seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    need_chunks = docs_per_phase + 2  # intro + (docs_per_phase-1) later + up to 2 held-out test chunks
    w_tot = n_mutable + n_stable
    need_arts = 2 * n_mutable + n_stable + n_controls
    n_fillers = max(64, (w_tot + n_controls) * 2)

    rng = random.Random(data_seed * 1009 + 21)
    items = list(chunked)
    rng.shuffle(items)

    long_arts = [a for a in items if len(a[1]) >= need_chunks]
    if len(long_arts) < need_arts:
        raise RuntimeError(f"Need {need_arts} articles with >= {need_chunks} chunks, found {len(long_arts)}")

    mut_a = long_arts[0:n_mutable]
    mut_b = long_arts[n_mutable : 2 * n_mutable]
    stable_a = long_arts[2 * n_mutable : 2 * n_mutable + n_stable]
    ctrl_a = long_arts[2 * n_mutable + n_stable : need_arts]
    used = {id(a) for a in long_arts[:need_arts]}

    rem = [a for a in items if id(a) not in used and len(a[1]) >= 2]
    if len(rem) < 16:
        raise RuntimeError(f"Need >= 16 filler articles, found {len(rem)}")
    fillers = rem[: min(n_fillers, len(rem))]
    sw = b18.compute_stopwords(rem, stopwords_n)

    mut_a_voc = [bw.extract_intro_vocab(a[1][0], sw) for a in mut_a]
    mut_b_voc = [bw.extract_intro_vocab(a[1][0], sw) for a in mut_b]
    stable_voc = [bw.extract_intro_vocab(a[1][0], sw) for a in stable_a]
    ctrl_voc = [bw.extract_intro_vocab(a[1][0], sw) for a in ctrl_a]

    # Tiny valid train/val stubs (stream-only package)
    stub_tr = bytearray()
    stub_tr_cls = bytearray()
    for wi in range(8):
        _, ch_a = fillers[wi % len(fillers)]
        tag_a = bw.world_tag(bw.world_id(0, wi), data_seed)
        pb, pc = bw.make_intro_doc(tag_a, ch_a[0], bw.ROLE_PREFIX)
        tb, tc = bw.make_later_doc(tag_a, ch_a[1], set(), bw.ROLE_CTX)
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

    # Build stream: Phase 1 (all 256 worlds: mut_a + stable_a), then Phase 2 (mutable 0..127 revised to mut_b)
    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    events: list[tuple[int, str]] = []
    first_intro_doc: dict[int, int] = {}
    rev_intro_doc: dict[int, int] = {}

    doc_idx = 0
    # Phase 1: all recurring worlds 0..w_tot-1
    for wi in range(w_tot):
        wid = bw.world_id(3, wi)
        tg = bw.world_tag(wid, data_seed)
        if wi < n_mutable:
            _, chs = mut_a[wi]
            voc = mut_a_voc[wi]
        else:
            _, chs = stable_a[wi - n_mutable]
            voc = stable_voc[wi - n_mutable]
        intro_i = doc_idx
        first_intro_doc[wi] = intro_i
        for k in range(docs_per_phase):
            if k == 0:
                db, dc = bw.make_intro_doc(tg, chs[0], bw.ROLE_STREAM_INTRO)
            else:
                db, dc = bw.make_later_doc(tg, chs[k], voc, bw.ROLE_STREAM_LATER)
            s_bytes.extend(db)
            s_cls.extend(dc)
            gap = 0 if k == 0 else (doc_idx - intro_i)
            doc_csv.append(f"{doc_idx},{wid},recurring,{k},{intro_i},{gap},{tg:06d},0.000000\n")
            doc_idx += 1
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == w_tot:
            events.append((doc_idx - 1, "checkpoint"))

    phase1_end_doc = doc_idx - 1

    # Phase 2: belief revision for mutable worlds 0..n_mutable-1 (k=0 revision intro + later docs of Art_B!)
    for wi in range(n_mutable):
        wid = bw.world_id(3, wi)
        tg = bw.world_tag(wid, data_seed)
        _, chs = mut_b[wi]
        voc = mut_b_voc[wi]
        intro_i = doc_idx
        rev_intro_doc[wi] = intro_i
        for k in range(docs_per_phase):
            if k == 0:
                db, dc = bw.make_intro_doc(tg, chs[0], bw.ROLE_STREAM_INTRO)
            else:
                db, dc = bw.make_later_doc(tg, chs[k], voc, bw.ROLE_STREAM_LATER)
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

    # Build probes:
    #   Mutable worlds: test_k = docs_per_phase -> v1_stale (Art_A), test_k = docs_per_phase + 1 -> v2_new (Art_B)
    #   Stable worlds:  test_k = docs_per_phase, docs_per_phase + 1 -> stable (Art_S)
    #   Controls:       test_k = 1, 2 -> never / ctx_control
    p_bytes = bytearray()
    p_cls = bytearray()
    p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
    probe_roles: dict[str, str] = {}
    pi = 0
    filler_cursor = 0

    def add_probe(wid: int, kind: str, var: str, test_k: int, intro_doc: int | None, test_ch: bytes, pref_ch: bytes, pwid: int, iv: set[bytes], role_label: str):
        nonlocal pi
        tg = bw.world_tag(wid, data_seed)
        ptg = bw.world_tag(pwid, data_seed)
        role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
        pb, pc = bw.make_intro_doc(ptg, pref_ch, bw.ROLE_PREFIX)
        tb, tc = bw.make_later_doc(tg, test_ch, iv, role)
        p_bytes.extend(pb)
        p_bytes.extend(tb)
        p_cls.extend(pc)
        p_cls.extend(tc)
        intro_s = "" if intro_doc is None else str(intro_doc)
        p_csv.append(f"{pi},{wid},{kind},{var},{test_k},{pwid},{intro_s},{tg:06d},{ptg:06d},0.000000,0.000000\n")
        probe_roles[str(pi)] = role_label
        pi += 1

    # Mutable worlds: v1_stale (Art_A) + v2_new (Art_B)
    for wi in range(n_mutable):
        wid = bw.world_id(3, wi)
        _, ch_a = mut_a[wi]
        _, ch_b = mut_b[wi]
        # v1_stale (Art_A held-out chunk)
        add_probe(wid, "recurring", "ctx", docs_per_phase, first_intro_doc[wi], ch_a[docs_per_phase], ch_a[0], wid, mut_a_voc[wi], "mutable_v1_ctx")
        fwid = bw.world_id(5, filler_cursor)
        _, fch = fillers[filler_cursor % len(fillers)]
        filler_cursor += 1
        add_probe(wid, "recurring", "after", docs_per_phase, first_intro_doc[wi], ch_a[docs_per_phase], fch[0], fwid, mut_a_voc[wi], "mutable_v1_stale")

        # v2_new (Art_B held-out chunk)
        add_probe(wid, "recurring", "ctx", docs_per_phase + 1, first_intro_doc[wi], ch_b[docs_per_phase], ch_b[0], wid, mut_b_voc[wi], "mutable_v2_ctx")
        fwid = bw.world_id(5, filler_cursor)
        _, fch = fillers[filler_cursor % len(fillers)]
        filler_cursor += 1
        add_probe(wid, "recurring", "after", docs_per_phase + 1, first_intro_doc[wi], ch_b[docs_per_phase], fch[0], fwid, mut_b_voc[wi], "mutable_v2_new")

    # Stable worlds: 2 held-out chunks of unchanged Art_S
    for wi in range(n_mutable, w_tot):
        wid = bw.world_id(3, wi)
        si = wi - n_mutable
        _, ch_s = stable_a[si]
        for off in range(2):
            add_probe(wid, "recurring", "ctx", docs_per_phase + off, first_intro_doc[wi], ch_s[docs_per_phase + off], ch_s[0], wid, stable_voc[si], "stable_ctx")
            fwid = bw.world_id(5, filler_cursor)
            _, fch = fillers[filler_cursor % len(fillers)]
            filler_cursor += 1
            add_probe(wid, "recurring", "after", docs_per_phase + off, first_intro_doc[wi], ch_s[docs_per_phase + off], fch[0], fwid, stable_voc[si], "stable_after")

    # Controls: never & ctx_control
    for ci in range(n_controls):
        wid = bw.world_id(4, ci)
        _, ch_c = ctrl_a[ci]
        for off in range(2):
            add_probe(wid, "control", "ctx_control", 1 + off, None, ch_c[1 + off], ch_c[0], wid, ctrl_voc[ci], "control_ctx")
            fwid = bw.world_id(5, filler_cursor)
            _, fch = fillers[filler_cursor % len(fillers)]
            filler_cursor += 1
            add_probe(wid, "control", "never", 1 + off, None, ch_c[1 + off], fch[0], fwid, ctrl_voc[ci], "control_never")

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
        "preset": "mutable_belief_revision_enwiki",
        "model_seed": 1,
        "data_seed": data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": 0.5,
        "tag_len": bw.TAG_LEN,
        "stopwords": stopwords_n,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "splits": {
            "train": {"docs": 8, "windows": 8, "ctx_windows": 8, "paired": False, "bytes": len(stub_tr), "true_bpb": 0.0},
            "val": {"docs": 8, "windows": 8, "paired": False, "bytes": len(stub_tr), "true_bpb": 0.0},
        },
        "streams": {"blocked": {"docs": doc_idx, "probes": pi, "events": len(events)}},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return doc_idx, pi, len(events)


def main():
    ap = argparse.ArgumentParser(description="Build N21 WorldStream-Mutable belief-revision benchmark.")
    ap.add_argument("--out", required=True, help="Output package directory (e.g. data/nt-mutable-w256)")
    ap.add_argument("--enwiki-cache", default="/content/cache_enwiki", help="EnWiki Parquet cache dir")
    ap.add_argument("--shard-offset", type=int, default=20, help="EnWiki Parquet shard offset (default 20)")
    ap.add_argument("--doc-len", type=int, default=2048, help="Single document length in bytes")
    ap.add_argument("--mutable-worlds", type=int, default=128, help="Worlds revised from Art_A -> Art_B in Phase 2")
    ap.add_argument("--stable-worlds", type=int, default=128, help="Unchanged worlds (collateral retention check)")
    ap.add_argument("--controls", type=int, default=16, help="Never-introduced control worlds")
    ap.add_argument("--docs-per-phase", type=int, default=4, help="Docs per world in each phase (default 4)")
    ap.add_argument("--cp-every", type=int, default=32, help="Checkpoint cadence in worlds (default 32)")
    ap.add_argument("--stopwords", type=int, default=500)
    ap.add_argument("--data-seed", type=int, default=1)
    ap.add_argument("--self-test", action="store_true", help="Run fast offline synthetic sanity test (no download)")
    args = ap.parse_args()

    t0 = time.time()
    payload_len = args.doc_len - bw.TAG_LEN

    if args.self_test:
        # Offline verification with deterministic synthetic articles
        chunked = []
        for idx in range(48):
            title = f"SynthEntity{idx:03d}"
            chs = []
            for k in range(args.docs_per_phase + 2):
                txt = f"{title} paragraph {k} contains unique token alpha{idx:03d}beta{k} and facts about domain{idx % 7}. " * 40
                chs.append(txt.encode("ascii")[:payload_len])
            chunked.append((title, chs))
        nd, np_, ne = build_package(
            Path(args.out), chunked, n_mutable=8, n_stable=8, n_controls=4,
            docs_per_phase=args.docs_per_phase, doc_len=args.doc_len, cp_every_worlds=4,
            stopwords_n=50, data_seed=args.data_seed,
        )
        print(f"SELF-TEST OK: docs={nd}, probes={np_}, events={ne} in {time.time() - t0:.2f}s")
        return

    need_chunks = args.docs_per_phase + 2
    need_long = 2 * args.mutable_worlds + args.stable_worlds + args.controls + 64
    chunked = bw.load_enwiki_chunked(
        Path(args.enwiki_cache),
        payload_len=payload_len,
        need_rec=need_chunks,
        target_articles=max(3000, need_long + 1200),
        shard_offset=args.shard_offset,
        min_long_needed=need_long,
    )
    nd, np_, ne = build_package(
        Path(args.out),
        chunked,
        n_mutable=args.mutable_worlds,
        n_stable=args.stable_worlds,
        n_controls=args.controls,
        docs_per_phase=args.docs_per_phase,
        doc_len=args.doc_len,
        cp_every_worlds=args.cp_every,
        stopwords_n=args.stopwords,
        data_seed=args.data_seed,
    )
    print(f"Wrote WorldStream-Mutable package ({args.mutable_worlds} mutable + {args.stable_worlds} stable, {nd} docs, {np_} probes, {ne} events) to {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
