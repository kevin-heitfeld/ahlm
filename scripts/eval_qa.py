#!/usr/bin/env python3
"""
N31 Continual QA & Paraphrased Belief-Revision Summary Tool.

Reads `probes.csv` from an `ahlm-bench online` run on `data/nt-qa-eval` or `data/nt-qa-mutable`
and reports exact gold-answer (`body_first`) BPB across checkpoints:
  - On `nt-qa-eval`: `after` (closed-book / memory-backed), `ctx` (open-book oracle), and `never` (unseen control) answer BPB.
  - On `nt-qa-mutable`: `mutable_v1_stale`, `mutable_v2_new`, `stable_after`, and `control_never` answer BPB
    at `start`, `mid` (end of Phase 1), and `end` (end of Phase 2), plus exact revision override margin (`v1 - v2`).

Usage:
  python3 scripts/eval_qa.py runs/n31-qa-mutable-cls data/nt-qa-mutable [--json runs/.../qa_summary.json]
"""

import collections
import csv
import json
import sys
from pathlib import Path


def _bpb(acc: list[float]) -> float | None:
    return (acc[1] / acc[0]) if acc[0] > 0 else None


def evaluate_qa(run_dir: Path, data_dir: Path) -> dict:
    mut_path = data_dir / "mutable_map.json"
    is_mutable = mut_path.exists()
    probe_roles: dict[str, str] = {}
    if is_mutable:
        mmap = json.loads(mut_path.read_text(encoding="utf-8"))
        probe_roles = mmap.get("probe_roles", {})

    # (event_id, group) -> [bf1_bytes, bf1_bits, all_bytes, all_bits]
    agg: dict[tuple[int, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    ev_after_doc: dict[int, int] = {}
    checkpoints: set[int] = set()

    with (run_dir / "probes.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ek = row["event_kind"]
            if ek not in ("start", "checkpoint"):
                continue
            ev = int(row["event"])
            ev_after_doc[ev] = int(row["after_doc"])
            if ek == "checkpoint":
                checkpoints.add(ev)

            pid = row["probe"]
            if is_mutable:
                grp = probe_roles.get(pid, row["variant"])
            else:
                grp = row["variant"]

            bf_b = float(row["body_first_bytes"])
            bf_m = float(row["body_first_model"])
            all_b = float(row["body_shared_bytes"]) + bf_b + float(row["body_recur_bytes"])
            all_m = float(row["body_shared_model"]) + bf_m + float(row["body_recur_model"])
            st = agg[(ev, grp)]
            st[0] += bf_b
            st[1] += bf_m
            st[2] += all_b
            st[3] += all_m

    cps = sorted(checkpoints)
    last_cp = cps[-1] if cps else -1

    if is_mutable:
        phase1_end = int(mmap.get("phase1_end_doc", -1))
        mid_cp = last_cp
        for cp in cps:
            if ev_after_doc.get(cp, -1) == phase1_end:
                mid_cp = cp
                break
        groups = ["mutable_v1_stale", "mutable_v2_new", "stable_after", "control_never", "mutable_v2_ctx"]
        rows = {}
        for g in groups:
            rows[g] = {
                "start_ans_bpb": _bpb(agg[(-1, g)]),
                "mid_ans_bpb": _bpb(agg[(mid_cp, g)]),
                "end_ans_bpb": _bpb(agg[(last_cp, g)]),
            }
        v1_end = rows["mutable_v1_stale"]["end_ans_bpb"]
        v2_end = rows["mutable_v2_new"]["end_ans_bpb"]
        margin = (v1_end - v2_end) if (v1_end is not None and v2_end is not None) else None
        return {
            "mode": "mutable",
            "n_checkpoints": len(cps),
            "mid_cp": mid_cp,
            "end_cp": last_cp,
            "groups": rows,
            "override_ans_bpb_margin": margin,
        }

    groups = ["after", "ctx", "never", "ctx_control"]
    rows = {}
    for g in groups:
        st_v = _bpb(agg[(-1, g)])
        en_v = _bpb(agg[(last_cp, g)])
        rows[g] = {
            "start_ans_bpb": st_v,
            "end_ans_bpb": en_v,
            "delta_ans_bpb": (en_v - st_v) if (st_v is not None and en_v is not None) else None,
        }
    return {"mode": "eval", "n_checkpoints": len(cps), "end_cp": last_cp, "groups": rows}


def _fmt(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "   -   "


def main():
    if len(sys.argv) < 3:
        print("usage: python3 scripts/eval_qa.py <RUN_DIR> <DATA_DIR> [--json OUT.json]", file=sys.stderr)
        sys.exit(2)
    run_dir = Path(sys.argv[1])
    data_dir = Path(sys.argv[2])
    out_json = Path(sys.argv[4]) if (len(sys.argv) >= 5 and sys.argv[3] == "--json") else None

    res = evaluate_qa(run_dir, data_dir)
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")

    if res["mode"] == "mutable":
        g = res["groups"]
        mg = res["override_ans_bpb_margin"]
        print(
            f"qa-mutable-summary {run_dir.name}: "
            f"v1_stale={_fmt(g['mutable_v1_stale']['end_ans_bpb'])} (mid {_fmt(g['mutable_v1_stale']['mid_ans_bpb'])}), "
            f"v2_new={_fmt(g['mutable_v2_new']['end_ans_bpb'])} (start {_fmt(g['mutable_v2_new']['start_ans_bpb'])}), "
            f"margin(v1-v2)={f'{mg:+.4f}' if mg is not None else '-'}, "
            f"stable={_fmt(g['stable_after']['end_ans_bpb'])} (start {_fmt(g['stable_after']['start_ans_bpb'])}), "
            f"ctrl={_fmt(g['control_never']['end_ans_bpb'])}"
        )
    else:
        g = res["groups"]
        d = g["after"]["delta_ans_bpb"]
        print(
            f"qa-eval-summary {run_dir.name}: "
            f"after_ans={_fmt(g['after']['start_ans_bpb'])}->{_fmt(g['after']['end_ans_bpb'])} ({f'{d:+.4f}' if d is not None else '-'}), "
            f"ctx_oracle={_fmt(g['ctx']['end_ans_bpb'])}, "
            f"ctrl_never={_fmt(g['never']['start_ans_bpb'])}->{_fmt(g['never']['end_ans_bpb'])}"
        )


if __name__ == "__main__":
    main()
