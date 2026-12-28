#!/usr/bin/env python3
"""
N44 Summary & Generation Quality Analyzer.

Reads `runs/n44-*/summary.json`, `chunks.json`, `segments.json`, `iwae.json`, and any
`gen_*.bytes` unconditional prior samples, printing clean Markdown tables comparing:
  1. Long-context likelihood, `body_recur_far`, FLOPs/B, throughput, and L1/L2 boundary alignment.
  2. HPGM discrete `--z-cat` ELBO / IWAE K=64 / R_z / codebook entropy & active codes.
  3. Unconditional generation quality on natural UTF-8 text (valid UTF-8 %, H4/H8 n-gram entropy,
     distinct-4 / distinct-8 diversity, and cross-model reference BPB if logged).
"""

import argparse
import collections
import json
import math
import re
from pathlib import Path


def ngram_entropy(data: bytes, n: int) -> tuple[float, float]:
    if len(data) < n:
        return 0.0, 0.0
    total = len(data) - n + 1
    cnt = collections.Counter(data[i : i + n] for i in range(total))
    ent = 0.0
    for c in cnt.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent, len(cnt) / total


def sample_metrics(path: Path, doc_len: int | None = None) -> dict[str, float]:
    raw = path.read_bytes()
    if doc_len is None:
        m = re.search(r"gen_(\d+)\.bytes$", path.name)
        doc_len = int(m.group(1)) if m else 512
    n_docs = max(1, len(raw) // doc_len)
    valid_utf8 = 0
    printable = 0
    for i in range(n_docs):
        chunk = raw[i * doc_len : (i + 1) * doc_len]
        try:
            chunk.decode("utf-8")
            valid_utf8 += 1
        except UnicodeDecodeError:
            pass
    for b in raw:
        if (32 <= b < 127) or b in (9, 10, 13):
            printable += 1
    h4, d4 = ngram_entropy(raw, 4)
    h8, d8 = ngram_entropy(raw, 8)
    return {
        "bytes": len(raw),
        "docs": n_docs,
        "valid_utf8_pct": 100.0 * valid_utf8 / n_docs,
        "printable_pct": 100.0 * printable / max(1, len(raw)),
        "h4": h4,
        "h8": h8,
        "distinct4": d4,
        "distinct8": d8,
    }


def extract_ref_bpb(log_path: Path, gen_name: str) -> float | None:
    if not log_path.exists():
        return None
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(rf"eval\s+\S+\s+on\s+.*{re.escape(gen_name)}.*:\s+BPB\s+([0-9.]+)")
    m = pat.search(txt)
    return float(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze N44 long-context & HPGM runs")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--prefix", default="n44-")
    ap.add_argument("--json", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    run_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith(args.prefix))
    rows = []

    print("| Run | Preset | Arch | Inf MF/B | kB/s | Val BPB | Best | Far Recur | B/c1 (B/c2) | IWAE / R_z / Codebook |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|---|")

    for rd in run_dirs:
        sp = rd / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        m = s.get("model", {})
        tr = s.get("training", {})
        res = s.get("result", {})
        by_cls = res.get("val_bpb_by_class", {})
        far = by_cls.get("body_recur_far", {}).get("model")
        mf = m.get("forward_flops_per_byte", 0.0) * 1e-6
        kbs = tr.get("train_bytes_per_second", 0.0) * 1e-3
        arch = m.get("arch", "?")
        if arch == "bdet":
            if m.get("enc2_layers", 0) > 0:
                arch = "bdet-L2+FM" if (m.get("mem", {}) or {}).get("heads", 0) > 0 else "bdet-L2"
            if m.get("pool_gate", False):
                arch += "+pgate"
            elif m.get("pool_main", False):
                arch += "+pool"
        elif arch == "hpgm":
            arch = "hpgm-cat" if m.get("z_cat", False) else "hpgm-gauss"

        bc_str = "-"
        if "bytes_per_chunk" in m:
            bc1 = m["bytes_per_chunk"]
            if "bytes_per_chunk2" in m:
                bc_str = f"{bc1:.2f} ({m['bytes_per_chunk2']:.1f})"
            else:
                bc_str = f"{bc1:.2f}"
        elif "bytes_per_segment" in res:
            bc_str = f"{res['bytes_per_segment']:.2f}"

        extra_parts = []
        if "pool_alpha1_mean" in m:
            a1 = m["pool_alpha1_mean"]
            if "pool_alpha2_mean" in m:
                extra_parts.append(f"a1={a1:.2f}/a2={m['pool_alpha2_mean']:.2f}")
            else:
                extra_parts.append(f"a1={a1:.2f}")
        iwae_p = rd / "iwae.json"
        if iwae_p.exists():
            iw = json.loads(iwae_p.read_text(encoding="utf-8"))
            iw_rows = iw.get("rows", [])
            if iw_rows:
                last = iw_rows[-1]
                extra_parts.append(f"IWAE({last['k']})={last['bpb']:.4f}")
        if "rate_z" in res:
            extra_parts.append(f"R_z={res['rate_z']:.4f}")
        seg_p = rd / "segments.json"
        if seg_p.exists():
            sg = json.loads(seg_p.read_text(encoding="utf-8"))
            cb = sg.get("codebook")
            if cb:
                hm = cb.get("marg_entropy_bits")
                hm_s = f"/Hm={hm:.2f}b" if isinstance(hm, (int, float)) else ""
                extra_parts.append(f"cb={cb['active_codes']}/{cb['k']} H={cb['entropy_bits']:.2f}b{hm_s}")
        extra_str = ", ".join(extra_parts) if extra_parts else "-"
        far_str = f"{far:.4f}" if isinstance(far, (int, float)) else "-"

        print(
            f"| `{rd.name}` | {s.get('preset', '?')} | {arch} | {mf:.2f} | {kbs:.0f} | "
            f"{res.get('val_bpb', 0.0):.4f} | {res.get('best_val_bpb', 0.0):.4f} | {far_str} | {bc_str} | {extra_str} |"
        )
        gen_stats = {}
        for gp in sorted(rd.glob("gen_*.bytes")):
            gm = sample_metrics(gp)
            ref_bpb = extract_ref_bpb(runs_dir / f"{rd.name}.log", gp.name)
            if ref_bpb is not None:
                gm["ref_bpb"] = ref_bpb
            gen_stats[gp.name] = gm
        rows.append({"run": rd.name, "summary": s, "gen": gen_stats})

    gen_rows = [(r["run"], gname, gm) for r in rows for gname, gm in r["gen"].items()]
    if gen_rows:
        print("\n### Unconditional Generation Quality\n")
        print("| Run | File | Valid UTF-8 | Printable | H4 | H8 | Distinct-4 | Distinct-8 | Ref BPB |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for rname, gname, gm in gen_rows:
            rb = f"{gm['ref_bpb']:.4f}" if "ref_bpb" in gm else "-"
            print(
                f"| `{rname}` | `{gname}` | {gm['valid_utf8_pct']:.1f}% | {gm['printable_pct']:.1f}% | "
                f"{gm['h4']:.3f} | {gm['h8']:.3f} | {gm['distinct4']:.3f} | {gm['distinct8']:.3f} | {rb} |"
            )

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
