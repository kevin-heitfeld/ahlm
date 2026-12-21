#!/usr/bin/env python3
"""
Per-domain sequential transfer, forgetting & rare-entity (`body_first`) summary tool.

Works on any multi-domain WorldStream package with `domain_map.json` (4-domain `nt-seq4-w1024`,
6-phase `nt-revisit6-w768`, or 10-domain multilingual `nt-seq10-multi-w1280`).

Usage:
  python3 scripts/eval_domains.py runs/n30-n28-seq10-zsc-m16-blk data/nt-seq10-multi-w1280
"""

import collections
import csv
import json
import sys
from pathlib import Path


def load_domain_metrics(run_dir: Path, data_dir: Path) -> dict:
    dmap = json.loads((data_dir / "domain_map.json").read_text(encoding="utf-8"))
    domains: list[str] = dmap["domains"]
    rec_map: dict[str, str] = dmap["recurring"]
    ctrl_map: dict[str, str] = dmap.get("control", {})

    # (event_id, domain) -> [bytes, model_bits, bf1_bytes, bf1_bits]
    after_agg: dict[tuple[int, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    never_agg: dict[tuple[int, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    checkpoints: set[int] = set()

    probes_csv = run_dir / "probes.csv"
    with probes_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            ek = row["event_kind"]
            if ek not in ("start", "checkpoint"):
                continue
            ev = int(row["event"])
            if ek == "checkpoint":
                checkpoints.add(ev)
            var = row["variant"]
            wid = row["world"]
            if var == "after" and row["world_kind"] == "recurring":
                dom = rec_map.get(wid)
                if dom is None:
                    continue
                target = after_agg[(ev, dom)]
            elif var == "never" and row["world_kind"] == "control":
                dom = ctrl_map.get(wid)
                if dom is None:
                    continue
                target = never_agg[(ev, dom)]
            else:
                continue

            b_tot = float(row["body_shared_bytes"]) + float(row["body_first_bytes"]) + float(row["body_recur_bytes"])
            m_tot = float(row["body_shared_model"]) + float(row["body_first_model"]) + float(row["body_recur_model"])
            bf_b = float(row["body_first_bytes"])
            bf_m = float(row["body_first_model"])
            target[0] += b_tot
            target[1] += m_tot
            target[2] += bf_b
            target[3] += bf_m

    cps = sorted(checkpoints)
    last_cp = cps[-1] if cps else -1

    def bpb(vals: list[float]) -> float | None:
        return (vals[1] / vals[0]) if vals[0] > 0 else None

    def bf1(vals: list[float]) -> float | None:
        return (vals[3] / vals[2]) if vals[2] > 0 else None

    rows = []
    start_sum = 0.0
    end_sum = 0.0
    delta_sum = 0.0
    n_valid = 0
    for dom in domains:
        st = bpb(after_agg[(-1, dom)])
        en = bpb(after_agg[(last_cp, dom)])
        # Peak = best (lowest) checkpoint BPB observed across the stream for this domain
        cp_vals = [bpb(after_agg[(cp, dom)]) for cp in cps if after_agg[(cp, dom)][0] > 0]
        cp_vals = [v for v in cp_vals if v is not None]
        pk = min(cp_vals) if cp_vals else en
        bf_st = bf1(after_agg[(-1, dom)])
        bf_en = bf1(after_agg[(last_cp, dom)])
        ctrl_st = bpb(never_agg[(-1, dom)])
        ctrl_en = bpb(never_agg[(last_cp, dom)])

        delta = (en - st) if (st is not None and en is not None) else None
        peak_delta = (pk - st) if (st is not None and pk is not None) else None
        ret = (100.0 * delta / peak_delta) if (delta is not None and peak_delta is not None and peak_delta < -1e-4) else None
        if st is not None and en is not None:
            start_sum += st
            end_sum += en
            delta_sum += (en - st)
            n_valid += 1
        rows.append(
            {
                "domain": dom,
                "start": st,
                "peak": pk,
                "end": en,
                "delta": delta,
                "peak_delta": peak_delta,
                "retention_pct": ret,
                "bf1_start": bf_st,
                "bf1_end": bf_en,
                "bf1_delta": (bf_en - bf_st) if (bf_st is not None and bf_en is not None) else None,
                "ctrl_delta": (ctrl_en - ctrl_st) if (ctrl_st is not None and ctrl_en is not None) else None,
            }
        )

    return {
        "n_domains": len(domains),
        "n_checkpoints": len(cps),
        "mean_start": start_sum / max(1, n_valid),
        "mean_end": end_sum / max(1, n_valid),
        "mean_delta": delta_sum / max(1, n_valid),
        "domains": rows,
    }


def main():
    if len(sys.argv) < 3:
        print("usage: python3 scripts/eval_domains.py <RUN_DIR> <DATA_DIR> [--json OUT.json]", file=sys.stderr)
        sys.exit(2)
    run_dir = Path(sys.argv[1])
    data_dir = Path(sys.argv[2])
    out_json = Path(sys.argv[4]) if (len(sys.argv) >= 5 and sys.argv[3] == "--json") else None

    res = load_domain_metrics(run_dir, data_dir)
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"domain-summary {run_dir.name} ({res['n_domains']} domains, {res['n_checkpoints']} cps): "
        f"AbsBPB {res['mean_start']:.4f} -> {res['mean_end']:.4f} (Mean{res['n_domains']} {res['mean_delta']:+.4f})"
    )
    print(f"  {'domain':<10} {'start':>7} {'peak':>7} {'end':>7} {'delta':>8} {'ret%':>7} {'bf1_d':>8} {'ctrl_d':>8}")
    for r in res["domains"]:
        st = f"{r['start']:.4f}" if r["start"] is not None else "   -   "
        pk = f"{r['peak']:.4f}" if r["peak"] is not None else "   -   "
        en = f"{r['end']:.4f}" if r["end"] is not None else "   -   "
        dl = f"{r['delta']:+.4f}" if r["delta"] is not None else "    -   "
        rt = f"{r['retention_pct']:6.1f}%" if r["retention_pct"] is not None else "      -"
        bf = f"{r['bf1_delta']:+.4f}" if r["bf1_delta"] is not None else "    -   "
        cd = f"{r['ctrl_delta']:+.4f}" if r["ctrl_delta"] is not None else "    -   "
        print(f"  {r['domain']:<10} {st:>7} {pk:>7} {en:>7} {dl:>8} {rt:>7} {bf:>8} {cd:>8}")


if __name__ == "__main__":
    main()
