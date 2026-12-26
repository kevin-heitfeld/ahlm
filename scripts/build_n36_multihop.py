#!/usr/bin/env python3
"""
N36 Multi-Hop / Compositional Continual QA & Ripple-Effect Belief Revision Builder.

Builds three WorldStream v1 packages compatible with `ahlm-bench train`, `online`, `recall --epi-hops 2`,
and `scripts/eval_qa.py`:
  1. `--mode ripple` (`data/nt-qa-multihop-ripple`, zero-download procedural):
       Compositional 2-hop continual QA & ripple-effect belief revision (`64` mutable chains +
       `64` stable chains + `16` unseen controls):
       - Phase 1a: `192` independent Director biographical worlds (`B -> alma_mater, instrument, birthplace`).
       - Phase 1b: `128` Organization dossiers `v1` (`Org -> Director_v1`, zero mention of B's facts!).
       - Phase 2 : Revises ONLY the `64` mutable Organization dossiers in-place (`Org -> Director_v2`)
                   under the same `#tag`, NEVER touching `Director_v2`'s biography or stating `Org -> C2`.
       - Held-out compositional 2-hop probes ask about `Org`'s current director's university,
         instrument, and birthplace WITHOUT mentioning any director's name!
  2. `--mode hotpot` (`data/nt-qa-multihop-hotpot`, ungated `hotpotqa/hotpot_qa` `distractor/validation`):
       Real human-written 2-hop bridge & comparison questions (`192` worlds = `384` distinct Wikipedia
       supporting articles stored in separated stream halves: all Hop-2 articles first, then all Hop-1
       articles), with raw `Question: ...\\nAnswer: ...` probes (no `Title:` hint!) and `multihop_map.json`.
  3. `--mode sft` (`data/nt-qa-multihop-sft`, strictly disjoint `hotpotqa/hotpot_qa` `distractor/train`):
       Lightweight 2-hop compositional reading SFT (`[Para A + Para B] -> [Question + Answer]`) mixed
       with EnWiki fluency windows to teach 2-passage composition without degrading base EnWiki BPB.
"""

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_n6_wiki as bw
import build_n31_qa as qa31


# ---------------------------------------------------------------------------
# Ungated HotpotQA Parquet Loader (`hotpotqa/hotpot_qa`, distractor split)
# ---------------------------------------------------------------------------

def _hotpot_parquet_urls(split: str) -> list[tuple[str, str]]:
    """Fetch ungated `hotpotqa/hotpot_qa` (`distractor`) Parquet URLs with API fallback."""
    try:
        api = f"https://datasets-server.huggingface.co/parquet?dataset=hotpotqa/hotpot_qa&config=distractor&split={split}"
        with urllib.request.urlopen(api, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        files = info.get("parquet_files", [])
        if files:
            return [(f["filename"], f["url"]) for f in files]
    except Exception as e:
        print(f"  datasets-server lookup for hotpot_qa/{split} failed ({e}); trying hub parquet API...")

    api2 = f"https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/{split}"
    with urllib.request.urlopen(api2, timeout=30) as resp:
        urls = json.loads(resp.read().decode("utf-8"))
    if isinstance(urls, list) and urls:
        return [(f"hotpot_{split}_{i:04d}.parquet", u) for i, u in enumerate(urls)]
    raise RuntimeError(f"No parquet URLs found for hotpotqa/hotpot_qa {split}")


def _extract_hotpot_pair(row: dict, max_sup_byte: int = 470) -> dict | None:
    """Extract a clean 2-supporting-paragraph item where both supporting facts appear early."""
    q = qa31._norm_line(str(row.get("question") or ""))
    a = qa31._norm_line(str(row.get("answer") or ""))
    qtype = str(row.get("type") or "")
    if qtype not in ("bridge", "comparison"):
        return None
    if not q or len(a) < 4 or len(a) > 64:
        return None
    if a.lower() in ("yes", "no"):
        return None

    sf = row.get("supporting_facts") or {}
    sf_titles = sf.get("title") or []
    sf_sids = sf.get("sent_id") or []
    ctx = row.get("context") or {}
    c_titles = ctx.get("title") or []
    c_sents = ctx.get("sentences") or []
    if not sf_titles or not c_titles:
        return None

    # Map title -> list of cleaned sentences
    by_title: dict[str, list[str]] = {}
    for t_raw, s_list in zip(c_titles, c_sents):
        t = qa31._norm_line(str(t_raw))
        if not t or not s_list:
            continue
        by_title[t] = [qa31._norm_line(str(s)) for s in s_list if s]

    # Collect unique supporting titles in order of appearance + their earliest supporting sentence
    sup_order: list[str] = []
    sup_sids_map: dict[str, list[int]] = {}
    for t_raw, sid in zip(sf_titles, sf_sids):
        t = qa31._norm_line(str(t_raw))
        if t not in by_title or len(t) < 4:
            continue
        if t not in sup_sids_map:
            sup_order.append(t)
            sup_sids_map[t] = []
        sup_sids_map[t].append(int(sid))

    if len(sup_order) != 2:
        return None

    # Order (hop1, hop2): prefer the title NOT containing the answer as hop1 (or mentioned in Q as hop1)
    t0, t1 = sup_order[0], sup_order[1]
    p0 = " ".join(by_title[t0])
    p1 = " ".join(by_title[t1])
    if len(p0) < 60 or len(p1) < 60:
        return None

    q_low = q.lower()
    a_low = a.lower()
    t0_in_q = t0.lower() in q_low
    t1_in_q = t1.lower() in q_low
    a_in_p0 = a_low in p0.lower()
    a_in_p1 = a_low in p1.lower()
    if (t1_in_q and not t0_in_q) or (a_in_p0 and not a_in_p1 and not t0_in_q):
        t0, t1 = t1, t0
        p0, p1 = p1, p0

    # Verify both paragraphs' supporting sentences start well within `max_sup_byte` so 512B episodes capture them
    def fits_early(title: str) -> bool:
        sents = by_title[title]
        sids = sup_sids_map[title]
        prefix_len = len(f"Title: {title}\n".encode("utf-8"))
        # Require at least one supporting sentence to end within max_sup_byte
        pos = prefix_len
        any_fit = False
        for si, s in enumerate(sents):
            slen = len(s.encode("utf-8")) + 1
            if si in sids and (pos + slen) <= max_sup_byte:
                any_fit = True
            pos += slen
        return any_fit

    if not fits_early(t0) or not fits_early(t1):
        return None
    # Ensure gold answer appears within first `max_sup_byte` of at least one supporting doc (for bridge Qs)
    doc0_head = f"Title: {t0}\n{p0}".encode("utf-8")[:max_sup_byte].decode("utf-8", errors="ignore").lower()
    doc1_head = f"Title: {t1}\n{p1}".encode("utf-8")[:max_sup_byte].decode("utf-8", errors="ignore").lower()
    if a_low not in doc0_head and a_low not in doc1_head:
        return None

    return {
        "qtype": qtype,
        "question": q,
        "answer": a,
        "hop1_title": t0,
        "hop1_text": p0,
        "hop2_title": t1,
        "hop2_text": p1,
    }


def load_hotpot_items(split: str, cache_dir: Path, max_items: int = 12000) -> list[dict]:
    import pyarrow.parquet as pq  # type: ignore

    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_list = _hotpot_parquet_urls(split)
    items: list[dict] = []
    for idx, (fname, url) in enumerate(pq_list):
        pf_path = cache_dir / f"hotpot_{split}_{idx:02d}_{fname}"
        if not pf_path.exists():
            print(f"  [{idx + 1}/{len(pq_list)}] Downloading hotpot_qa/{split} {fname}...")
            bw._download_with_retry(url, pf_path)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=2048, columns=["question", "answer", "type", "supporting_facts", "context"]):
            rows = batch.to_pylist()
            for r in rows:
                ex = _extract_hotpot_pair(r)
                if ex is not None:
                    items.append(ex)
                    if len(items) >= max_items:
                        return items
    return items


# ---------------------------------------------------------------------------
# Mode 1: Procedural Compositional 2-Hop QA + Ripple-Effect Belief Revision
# ---------------------------------------------------------------------------

_UNIVERSITIES = [
    "University of Uppsala", "ETH Zurich", "University of Coimbra", "Delft University",
    "University of Bergen", "Leiden University", "University of Padua", "Aarhus University",
    "University of Ghent", "University of Innsbruck", "KTH Stockholm", "University of Basel",
    "University of Tartu", "University of Graz", "University of Freiburg", "University of Bologna",
    "University of Turin", "University of York", "Durham University", "University of Bath",
    "University of Otago", "Dalhousie University", "Tohoku University", "Kanazawa University",
    "University of Helsinki", "University of Oslo", "Charles University", "Jagiellonian University",
    "University of Lisbon", "University of Porto", "University of Geneva", "University of Bern",
    "University of Vienna", "University of Antwerp", "University of Leuven", "University of Groningen",
    "University of Utrecht", "University of Siena", "University of Pisa", "University of Genoa",
    "University of Bristol", "University of Exeter", "University of Leeds", "University of Glasgow",
    "University of Aberdeen", "Trinity College Dublin", "University of Galway", "University of Ljubljana",
    "University of Salamanca", "University of Navarra", "University of Strasbourg", "University of Bordeaux",
    "University of Rennes", "University of Toulouse", "University of Bergenheim", "University of Tampere",
    "University of Turku", "University of Oulu", "University of Vilnius", "University of Latvia",
    "University of Zagreb", "University of Belgrade", "University of Athens", "University of Patras",
]

_UNI_COUNTRIES = [
    "Sweden", "Switzerland", "Portugal", "Netherlands", "Norway", "Italy", "Denmark", "Belgium",
    "Austria", "Estonia", "Germany", "England", "New Zealand", "Canada", "Japan", "Finland",
    "Czechia", "Poland", "Scotland", "Ireland", "Slovenia", "Spain", "France", "Lithuania",
    "Latvia", "Croatia", "Serbia", "Greece", "Iceland", "Hungary", "Slovakia", "Australia",
]

_INSTRUMENTS = [
    "Cryo-Sonar Array", "Quantum Gravimeter", "Lidar Spectrometer", "Muon Interferometer",
    "Neutron Diffractometer", "Terahertz Bolometer", "Acoustic Hydrophone", "Superconducting Magnetometer",
    "Isotope Mass Analyzer", "Polarimetric Radiometer", "Borehole Seismometer", "Helium Cryostat",
    "Subsurface Georadar", "Optical Frequency Comb", "Synchrotron Monochromator", "Atomic Force Probe",
    "Raman Microspectrometer", "Deep-Sea Bathymeter", "Doppler Anemometer", "Plasma Mass Spectrometer",
    "Laser Extensometer", "Cherenkov Photodetector", "Glacial Radar Sounder", "Thermal Ionization Gauge",
    "X-Ray Fluorometer", "Gravitational Gradiometer", "Tidal Pressure Transducer", "Infrared Radiometer",
    "Magnetotelluric Sensor", "Fluorescence Cytometer", "Microseismic Geophone", "Electron Backscatter Detector",
]


def _make_unique_people(n_people: int, rng: random.Random) -> list[dict]:
    names = [f"Dr. {fn} {ln}" for fn in qa31._FIRST_NAMES for ln in qa31._LAST_NAMES]
    rng.shuffle(names)
    if n_people > len(names):
        raise RuntimeError(f"Requested {n_people} unique people, pool has {len(names)}")
    out = []
    for i in range(n_people):
        out.append(
            {
                "name": names[i],
                "alma_mater": rng.choice(_UNIVERSITIES),
                "instrument": rng.choice(_INSTRUMENTS),
                "birthplace": rng.choice(qa31._CITIES),
            }
        )
    return out


def _person_docs(p: dict) -> list[tuple[str, list[tuple[str, str]]]]:
    """Independent Director biographical docs (NEVER mention any organization!)."""
    d0 = (
        f"Title: {p['name']}\n"
        f"Biographical Record: {p['name']} was born in {p['birthplace']} and earned a doctorate at "
        f"{p['alma_mater']}. {p['name']} is renowned for inventing the {p['instrument']}, widely adopted "
        f"in precision field instrumentation.\n\n"
        f"Career Notes: Trained at {p['alma_mater']} after growing up in {p['birthplace']}, "
        f"{p['name']} patented the {p['instrument']} and published reference calibration standards.\n"
    )
    d1_hdr = (
        f"Title: {p['name']}\n"
        f"Profile Summary: Born in {p['birthplace']}, {p['name']} completed doctoral studies at "
        f"{p['alma_mater']} before designing the {p['instrument']}.\n"
    )
    d1_qas = [
        (f"At which university did {p['name']} earn a doctorate?", p["alma_mater"]),
        (f"Which scientific instrument did {p['name']} invent?", p["instrument"]),
        (f"In which city was {p['name']} born?", p["birthplace"]),
    ]
    return [(d0, []), (d1_hdr, d1_qas)]


def _org_docs(org_name: str, org_city: str, director_name: str, version_tag: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Organization dossier mentioning ONLY its director (ZERO mention of director's personal facts!)."""
    note = "Updated Official Record" if version_tag == "v2" else "Official Directory Record"
    lead = (
        f"{org_name} is now directed by {director_name} from its headquarters in {org_city}. "
        f"Executive leadership at {org_name} transferred to {director_name} effective this term."
        if version_tag == "v2"
        else f"{org_name} is currently directed by {director_name} from its headquarters in {org_city}. "
        f"Field teams at {org_name} report directly to {director_name}."
    )
    d0 = (
        f"Title: {org_name}\n"
        f"{note}: {lead}\n\n"
        f"Governance Bulletin: All technical committees at {org_name} in {org_city} operate under "
        f"the supervision of {director_name}.\n"
    )
    d1_hdr = f"Title: {org_name}\nLeadership Notice: {lead}\n"
    d1_qas = [(f"Who serves as the current director of {org_name}?", director_name)]
    return [(d0, []), (d1_hdr, d1_qas)]


def _ripple_2hop_qas(org_name: str, director: dict) -> list[tuple[str, str]]:
    """Strictly compositional 2-hop questions: ZERO mention of the director's name!"""
    return [
        (f"At which university did the current director of {org_name} earn a doctorate?", director["alma_mater"]),
        (f"Which scientific instrument was invented by the current director of {org_name}?", director["instrument"]),
        (f"In which city was the current director of {org_name} born?", director["birthplace"]),
    ]


def build_ripple_package(
    out_dir: Path,
    n_mutable: int,
    n_stable: int,
    n_controls: int,
    doc_len: int,
    cp_every_worlds: int,
    data_seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3601)

    w_orgs = n_mutable + n_stable
    use_large = (w_orgs + n_controls) > 160
    prefixes = (qa31._ENT_PREFIX + qa31._ENT_PREFIX_EXTRA) if use_large else qa31._ENT_PREFIX
    suffixes = (qa31._ENT_SUFFIX + qa31._ENT_SUFFIX_EXTRA) if use_large else qa31._ENT_SUFFIX
    org_names = [f"{prefixes[i % len(prefixes)]} {suffixes[(i // len(prefixes)) % len(suffixes)]}" for i in range(w_orgs + n_controls + 8)]
    org_cities = [rng.choice(qa31._CITIES) for _ in org_names]

    n_people = 2 * n_mutable + n_stable + n_controls + 8
    people = _make_unique_people(n_people, rng)
    # Enforce strictly disjoint (alma_mater, instrument, birthplace) between v1 and v2 directors for every mutable org!
    for i in range(n_mutable):
        p1 = people[i]
        p2 = people[n_mutable + i]
        while p2["alma_mater"] == p1["alma_mater"]:
            p2["alma_mater"] = rng.choice(_UNIVERSITIES)
        while p2["instrument"] == p1["instrument"]:
            p2["instrument"] = rng.choice(_INSTRUMENTS)
        while p2["birthplace"] == p1["birthplace"]:
            p2["birthplace"] = rng.choice(qa31._CITIES)

    # Stub train/val
    stub_b = bytearray()
    stub_c = bytearray()
    for wi in range(8):
        p = people[-1 - (wi % 4)]
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        pb, pc = qa31.make_passage_doc(tg, _person_docs(p)[0][0], N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, f"Title: {p['name']}", _person_docs(p)[1][1], N, bw.ROLE_CTX, mark_answers=True)
        stub_b.extend(pb)
        stub_b.extend(tb)
        stub_c.extend(pc)
        stub_c.extend(tc)
    for split in ("train", "val"):
        (out_dir / f"{split}.bytes").write_bytes(stub_b)
        (out_dir / f"{split}.cls").write_bytes(stub_c)
        (out_dir / f"{split}.nll").write_bytes(b"\x00" * (4 * len(stub_b)))

    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    events: list[tuple[int, str]] = []
    doc_idx = 0

    def emit_world(wid: int, docs_list: list[tuple[str, list[tuple[str, str]]]]):
        nonlocal doc_idx
        tg = bw.world_tag(wid, data_seed)
        intro_i = doc_idx
        for k, (hdr, qas_k) in enumerate(docs_list):
            if k == 0:
                db, dc = qa31.make_passage_doc(tg, hdr, N, bw.ROLE_STREAM_INTRO)
            else:
                db, dc = qa31.make_qa_doc(tg, hdr, qas_k, N, bw.ROLE_STREAM_LATER, mark_answers=True)
            s_bytes.extend(db)
            s_cls.extend(dc)
            gap = 0 if k == 0 else (doc_idx - intro_i)
            doc_csv.append(f"{doc_idx},{wid},recurring,{k},{intro_i},{gap},{tg:06d},0.000000\n")
            doc_idx += 1
        return intro_i, tg

    # Phase 1a: All Director biographies (`2*n_mutable + n_stable` independent worlds)
    n_stream_people = 2 * n_mutable + n_stable
    person_wids: list[int] = []
    person_tags: list[int] = []
    for pi_p in range(n_stream_people):
        pwid = bw.world_id(3, 1000 + pi_p)
        _, ptg = emit_world(pwid, _person_docs(people[pi_p]))
        person_wids.append(pwid)
        person_tags.append(ptg)
    events.append((doc_idx - 1, "checkpoint"))

    # Phase 1b: All Organization dossiers v1 (`n_mutable` pointing to B1 + `n_stable` pointing to B_stable)
    org_intro_doc: dict[int, int] = {}
    org_tags: list[int] = []
    for wi in range(w_orgs):
        owid = bw.world_id(3, wi)
        dir_p = people[wi] if wi < n_mutable else people[2 * n_mutable + (wi - n_mutable)]
        ii, otg = emit_world(owid, _org_docs(org_names[wi], org_cities[wi], dir_p["name"], "v1"))
        org_intro_doc[wi] = ii
        org_tags.append(otg)
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == w_orgs:
            events.append((doc_idx - 1, "checkpoint"))
    phase1_end_doc = doc_idx - 1

    # Phase 2: Ripple Revision — revise ONLY mutable Orgs 0..n_mutable-1 in-place (`B1 -> B2`) under SAME `#tag`!
    for wi in range(n_mutable):
        owid = bw.world_id(3, wi)
        dir_v2 = people[n_mutable + wi]
        emit_world(owid, _org_docs(org_names[wi], org_cities[wi], dir_v2["name"], "v2"))
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == n_mutable:
            events.append((doc_idx - 1, "checkpoint"))

    (out_dir / "stream_blocked.bytes").write_bytes(s_bytes)
    (out_dir / "stream_blocked.cls").write_bytes(s_cls)
    (out_dir / "stream_blocked.nll").write_bytes(b"\x00" * (4 * len(s_bytes)))
    (out_dir / "stream_blocked.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

    # Probes: compositional 2-hop Q&As with `multihop_map.json` + `mutable_map.json`
    p_bytes = bytearray()
    p_cls = bytearray()
    p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
    probe_roles: dict[str, str] = {}
    hop_entries: list[dict] = []
    pi = 0
    filler_cur = 0

    def add_2hop_probe(
        wid: int,
        kind: str,
        var: str,
        test_k: int,
        intro_doc: int | None,
        org_name: str,
        pref_txt: str,
        pwid: int,
        qas_probe: list[tuple[str, str]],
        role_label: str,
        hop1_tag: int | None,
        hop2_tag: int | None,
    ):
        nonlocal pi
        tg = bw.world_tag(wid, data_seed)
        ptg = bw.world_tag(pwid, data_seed)
        role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
        pb, pc = qa31.make_passage_doc(ptg, pref_txt, N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, f"Title: {org_name}", qas_probe, N, role, mark_answers=True)
        p_bytes.extend(pb)
        p_bytes.extend(tb)
        p_cls.extend(pc)
        p_cls.extend(tc)
        intro_s = "" if intro_doc is None else str(intro_doc)
        p_csv.append(f"{pi},{wid},{kind},{var},{test_k},{pwid},{intro_s},{tg:06d},{ptg:06d},0.000000,0.000000\n")
        probe_roles[str(pi)] = role_label
        if hop1_tag is not None and hop2_tag is not None:
            hop_entries.append({"probe": pi, "hop1_tag": hop1_tag, "hop2_tag": hop2_tag, "role": role_label})
        pi += 1

    def next_filler():
        nonlocal filler_cur
        fp = people[-1 - (filler_cur % 4)]
        fwid = bw.world_id(5, filler_cur)
        filler_cur += 1
        return fwid, _person_docs(fp)[0][0]

    for wi in range(n_mutable):
        owid = bw.world_id(3, wi)
        oname = org_names[wi]
        p_v1 = people[wi]
        p_v2 = people[n_mutable + wi]
        otg = org_tags[wi]
        b2_tg = person_tags[n_mutable + wi]
        ctx_v1 = _org_docs(oname, org_cities[wi], p_v1["name"], "v1")[0][0] + "\n" + _person_docs(p_v1)[0][0]
        ctx_v2 = _org_docs(oname, org_cities[wi], p_v2["name"], "v2")[0][0] + "\n" + _person_docs(p_v2)[0][0]
        qas_v1 = _ripple_2hop_qas(oname, p_v1)
        qas_v2 = _ripple_2hop_qas(oname, p_v2)

        add_2hop_probe(owid, "recurring", "ctx", 2, org_intro_doc[wi], oname, ctx_v1, owid, qas_v1, "mutable_v1_ctx", None, None)
        fwid, ftxt = next_filler()
        add_2hop_probe(owid, "recurring", "after", 2, org_intro_doc[wi], oname, ftxt, fwid, qas_v1, "mutable_v1_stale", otg, b2_tg)

        add_2hop_probe(owid, "recurring", "ctx", 3, org_intro_doc[wi], oname, ctx_v2, owid, qas_v2, "mutable_v2_ctx", None, None)
        fwid, ftxt = next_filler()
        add_2hop_probe(owid, "recurring", "after", 3, org_intro_doc[wi], oname, ftxt, fwid, qas_v2, "mutable_v2_new", otg, b2_tg)

    for wi in range(n_mutable, w_orgs):
        owid = bw.world_id(3, wi)
        oname = org_names[wi]
        p_st = people[2 * n_mutable + (wi - n_mutable)]
        otg = org_tags[wi]
        bst_tg = person_tags[2 * n_mutable + (wi - n_mutable)]
        ctx_st = _org_docs(oname, org_cities[wi], p_st["name"], "v1")[0][0] + "\n" + _person_docs(p_st)[0][0]
        qas_st = _ripple_2hop_qas(oname, p_st)
        add_2hop_probe(owid, "recurring", "ctx", 2, org_intro_doc[wi], oname, ctx_st, owid, qas_st, "stable_ctx", None, None)
        fwid, ftxt = next_filler()
        add_2hop_probe(owid, "recurring", "after", 2, org_intro_doc[wi], oname, ftxt, fwid, qas_st, "stable_after", otg, bst_tg)

    for ci in range(n_controls):
        cwid = bw.world_id(4, ci)
        oname = org_names[w_orgs + ci]
        p_c = people[n_stream_people + ci]
        ctx_c = _org_docs(oname, org_cities[w_orgs + ci], p_c["name"], "v1")[0][0] + "\n" + _person_docs(p_c)[0][0]
        qas_c = _ripple_2hop_qas(oname, p_c)
        add_2hop_probe(cwid, "control", "ctx_control", 1, None, oname, ctx_c, cwid, qas_c, "control_ctx", None, None)
        fwid, ftxt = next_filler()
        add_2hop_probe(cwid, "control", "never", 1, None, oname, ftxt, fwid, qas_c, "control_never", None, None)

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
        "stable_worlds": [str(bw.world_id(3, wi)) for wi in range(n_mutable, w_orgs)],
        "probe_roles": probe_roles,
    }
    (out_dir / "mutable_map.json").write_text(json.dumps(mutable_map, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "multihop_map.json").write_text(
        json.dumps({"mode": "ripple", "n_mutable": n_mutable, "n_stable": n_stable, "probes": hop_entries}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n36_multihop_ripple_qa",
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
# Mode 1b (N37): 3-Hop Compositional QA + Ripple-Effect Belief Revision
#   Org (Hop 1) -> Director (Hop 2) -> University (Hop 3: country, chancellor, year)
#   Phase 2 revises ONLY mutable Orgs (Org -> Director_v2); never touches Directors or Universities!
# ---------------------------------------------------------------------------

def _make_unique_universities(n_unis: int, rng: random.Random, exclude_names: set[str]) -> list[dict]:
    if n_unis > len(_UNIVERSITIES):
        raise RuntimeError(f"Requested {n_unis} unique universities, pool has {len(_UNIVERSITIES)}")
    ch_names = [f"Chancellor {fn} {ln}" for fn in qa31._FIRST_NAMES for ln in qa31._LAST_NAMES if f"Dr. {fn} {ln}" not in exclude_names]
    rng.shuffle(ch_names)
    years = [str(1250 + i * 11) for i in range(n_unis + 8)]
    rng.shuffle(years)
    out = []
    for i in range(n_unis):
        out.append(
            {
                "name": _UNIVERSITIES[i],
                "country": _UNI_COUNTRIES[i % len(_UNI_COUNTRIES)],
                "chancellor": ch_names[i],
                "founded": years[i],
            }
        )
    return out


def _uni_docs(u: dict) -> list[tuple[str, list[tuple[str, str]]]]:
    """Independent University archive docs (ZERO mention of any Director or Organization!)."""
    d0 = (
        f"Title: {u['name']}\n"
        f"University Archive: {u['name']} is located in {u['country']}, led by {u['chancellor']}, "
        f"and was founded in {u['founded']}.\n\n"
        f"Charter Summary: Established in {u['founded']} in {u['country']}, {u['name']} currently "
        f"operates under the academic leadership of {u['chancellor']}.\n"
    )
    d1_hdr = (
        f"Title: {u['name']}\n"
        f"Institutional Fact Sheet: Located in {u['country']} since {u['founded']}, "
        f"{u['name']} is headed by {u['chancellor']}.\n"
    )
    d1_qas = [
        (f"In which country is {u['name']} located?", u["country"]),
        (f"Who serves as chancellor of {u['name']}?", u["chancellor"]),
        (f"In what year was {u['name']} founded?", u["founded"]),
    ]
    return [(d0, []), (d1_hdr, d1_qas)]


def _person_docs_3hop(p: dict) -> list[tuple[str, list[tuple[str, str]]]]:
    """Director biography linking ONLY to their University (ZERO mention of Org or University facts!)."""
    d0 = (
        f"Title: {p['name']}\n"
        f"Biographical Record: {p['name']} earned a doctorate at {p['alma_mater']} and invented the "
        f"{p['instrument']}. {p['name']} was born in {p['birthplace']}.\n\n"
        f"Career Notes: Trained at {p['alma_mater']}, {p['name']} patented the {p['instrument']} "
        f"and published calibration monographs.\n"
    )
    d1_hdr = (
        f"Title: {p['name']}\n"
        f"Profile Summary: {p['name']} completed doctoral studies at {p['alma_mater']} "
        f"and designed the {p['instrument']}.\n"
    )
    d1_qas = [
        (f"At which university did {p['name']} earn a doctorate?", p["alma_mater"]),
        (f"Which scientific instrument did {p['name']} invent?", p["instrument"]),
    ]
    return [(d0, []), (d1_hdr, d1_qas)]


def _ripple_3hop_qas(org_name: str, uni: dict) -> list[tuple[str, str]]:
    """Strictly compositional 3-hop questions: ZERO mention of Director OR University!"""
    return [
        (f"In which country is the university where the current director of {org_name} earned a doctorate located?", uni["country"]),
        (f"Who serves as chancellor of the university where the current director of {org_name} earned a doctorate?", uni["chancellor"]),
        (f"In what year was the university where the current director of {org_name} earned a doctorate founded?", uni["founded"]),
    ]


def build_ripple3_package(
    out_dir: Path,
    n_mutable: int,
    n_stable: int,
    n_controls: int,
    doc_len: int,
    cp_every_worlds: int,
    data_seed: int,
):
    """N37 3-hop compositional + ripple belief revision benchmark (`Org -> Director -> University`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3703)

    w_orgs = n_mutable + n_stable
    use_large = (w_orgs + n_controls) > 160
    prefixes = (qa31._ENT_PREFIX + qa31._ENT_PREFIX_EXTRA) if use_large else qa31._ENT_PREFIX
    suffixes = (qa31._ENT_SUFFIX + qa31._ENT_SUFFIX_EXTRA) if use_large else qa31._ENT_SUFFIX
    org_names = [f"{prefixes[i % len(prefixes)]} {suffixes[(i // len(prefixes)) % len(suffixes)]}" for i in range(w_orgs + n_controls + 8)]
    org_cities = [rng.choice(qa31._CITIES) for _ in org_names]

    n_people = 2 * n_mutable + n_stable + n_controls + 8
    people = _make_unique_people(n_people, rng)
    n_unis = min(64, max(24, n_mutable))
    person_name_set = {p["name"] for p in people}
    unis = _make_unique_universities(n_unis, rng, person_name_set)

    # Assign each Director to a University Archive, enforcing strictly disjoint
    # (university, country, chancellor, founded) between v1 and v2 directors for every mutable org!
    person_uni_idx: list[int] = [0] * n_people
    for i in range(n_mutable):
        u1 = i % n_unis
        u2 = (u1 + 1 + rng.randrange(n_unis - 1)) % n_unis
        tries = 0
        while (unis[u2]["country"] == unis[u1]["country"] or unis[u2]["chancellor"] == unis[u1]["chancellor"] or unis[u2]["founded"] == unis[u1]["founded"]) and tries < n_unis * 2:
            u2 = (u2 + 1) % n_unis
            tries += 1
        person_uni_idx[i] = u1
        person_uni_idx[n_mutable + i] = u2
        people[i]["alma_mater"] = unis[u1]["name"]
        people[n_mutable + i]["alma_mater"] = unis[u2]["name"]
    for i in range(2 * n_mutable, n_people):
        ui = i % n_unis
        person_uni_idx[i] = ui
        people[i]["alma_mater"] = unis[ui]["name"]

    # Stub train/val
    stub_b = bytearray()
    stub_c = bytearray()
    for wi in range(8):
        u = unis[wi % n_unis]
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        pb, pc = qa31.make_passage_doc(tg, _uni_docs(u)[0][0], N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, f"Title: {u['name']}", _uni_docs(u)[1][1], N, bw.ROLE_CTX, mark_answers=True)
        stub_b.extend(pb)
        stub_b.extend(tb)
        stub_c.extend(pc)
        stub_c.extend(tc)
    for split in ("train", "val"):
        (out_dir / f"{split}.bytes").write_bytes(stub_b)
        (out_dir / f"{split}.cls").write_bytes(stub_c)
        (out_dir / f"{split}.nll").write_bytes(b"\x00" * (4 * len(stub_b)))

    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    events: list[tuple[int, str]] = []
    doc_idx = 0

    def emit_world(wid: int, docs_list: list[tuple[str, list[tuple[str, str]]]]):
        nonlocal doc_idx
        tg = bw.world_tag(wid, data_seed)
        intro_i = doc_idx
        for k, (hdr, qas_k) in enumerate(docs_list):
            if k == 0:
                db, dc = qa31.make_passage_doc(tg, hdr, N, bw.ROLE_STREAM_INTRO)
            else:
                db, dc = qa31.make_qa_doc(tg, hdr, qas_k, N, bw.ROLE_STREAM_LATER, mark_answers=True)
            s_bytes.extend(db)
            s_cls.extend(dc)
            gap = 0 if k == 0 else (doc_idx - intro_i)
            doc_csv.append(f"{doc_idx},{wid},recurring,{k},{intro_i},{gap},{tg:06d},0.000000\n")
            doc_idx += 1
        return intro_i, tg

    # Phase 1a: University Archives (`n_unis` independent worlds)
    uni_tags: list[int] = []
    for ui in range(n_unis):
        uwid = bw.world_id(3, 2000 + ui)
        _, utg = emit_world(uwid, _uni_docs(unis[ui]))
        uni_tags.append(utg)
    events.append((doc_idx - 1, "checkpoint"))

    # Phase 1b: Director Biographies (`2*n_mutable + n_stable` independent worlds)
    n_stream_people = 2 * n_mutable + n_stable
    person_tags: list[int] = []
    for pi_p in range(n_stream_people):
        pwid = bw.world_id(3, 1000 + pi_p)
        _, ptg = emit_world(pwid, _person_docs_3hop(people[pi_p]))
        person_tags.append(ptg)
    events.append((doc_idx - 1, "checkpoint"))

    # Phase 1c: Organization Dossiers v1 (`n_mutable + n_stable` worlds)
    org_intro_doc: dict[int, int] = {}
    org_tags: list[int] = []
    for wi in range(w_orgs):
        owid = bw.world_id(3, wi)
        dir_p = people[wi] if wi < n_mutable else people[2 * n_mutable + (wi - n_mutable)]
        ii, otg = emit_world(owid, _org_docs(org_names[wi], org_cities[wi], dir_p["name"], "v1"))
        org_intro_doc[wi] = ii
        org_tags.append(otg)
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == w_orgs:
            events.append((doc_idx - 1, "checkpoint"))
    phase1_end_doc = doc_idx - 1

    # Phase 2: Ripple Revision — revise ONLY mutable Orgs 0..n_mutable-1 in-place (`B1 -> B2`) under SAME `#tag`!
    for wi in range(n_mutable):
        owid = bw.world_id(3, wi)
        dir_v2 = people[n_mutable + wi]
        emit_world(owid, _org_docs(org_names[wi], org_cities[wi], dir_v2["name"], "v2"))
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == n_mutable:
            events.append((doc_idx - 1, "checkpoint"))

    (out_dir / "stream_blocked.bytes").write_bytes(s_bytes)
    (out_dir / "stream_blocked.cls").write_bytes(s_cls)
    (out_dir / "stream_blocked.nll").write_bytes(b"\x00" * (4 * len(s_bytes)))
    (out_dir / "stream_blocked.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

    # Probes: compositional 3-hop Q&As with `multihop_map.json` (`hop_tags: [org, dir, uni]`) + `mutable_map.json`
    p_bytes = bytearray()
    p_cls = bytearray()
    p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
    probe_roles: dict[str, str] = {}
    hop_entries: list[dict] = []
    pi = 0
    filler_cur = 0

    def add_3hop_probe(
        wid: int,
        kind: str,
        var: str,
        test_k: int,
        intro_doc: int | None,
        org_name: str,
        pref_txt: str,
        pwid: int,
        qas_probe: list[tuple[str, str]],
        role_label: str,
        hop_tags: list[int] | None,
    ):
        nonlocal pi
        tg = bw.world_tag(wid, data_seed)
        ptg = bw.world_tag(pwid, data_seed)
        role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
        pb, pc = qa31.make_passage_doc(ptg, pref_txt, N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, f"Title: {org_name}", qas_probe, N, role, mark_answers=True)
        p_bytes.extend(pb)
        p_bytes.extend(tb)
        p_cls.extend(pc)
        p_cls.extend(tc)
        intro_s = "" if intro_doc is None else str(intro_doc)
        p_csv.append(f"{pi},{wid},{kind},{var},{test_k},{pwid},{intro_s},{tg:06d},{ptg:06d},0.000000,0.000000\n")
        probe_roles[str(pi)] = role_label
        if hop_tags is not None and len(hop_tags) == 3:
            hop_entries.append(
                {
                    "probe": pi,
                    "hop1_tag": hop_tags[0],
                    "hop2_tag": hop_tags[1],
                    "hop3_tag": hop_tags[2],
                    "hop_tags": hop_tags,
                    "role": role_label,
                }
            )
        pi += 1

    def next_filler():
        nonlocal filler_cur
        fp = people[-1 - (filler_cur % 4)]
        fwid = bw.world_id(5, filler_cur)
        filler_cur += 1
        return fwid, _person_docs_3hop(fp)[0][0]

    for wi in range(n_mutable):
        owid = bw.world_id(3, wi)
        oname = org_names[wi]
        p_v1 = people[wi]
        p_v2 = people[n_mutable + wi]
        u_v1 = unis[person_uni_idx[wi]]
        u_v2 = unis[person_uni_idx[n_mutable + wi]]
        otg = org_tags[wi]
        b2_tg = person_tags[n_mutable + wi]
        u2_tg = uni_tags[person_uni_idx[n_mutable + wi]]
        ctx_v1 = _org_docs(oname, org_cities[wi], p_v1["name"], "v1")[0][0] + "\n" + _person_docs_3hop(p_v1)[0][0] + "\n" + _uni_docs(u_v1)[0][0]
        ctx_v2 = _org_docs(oname, org_cities[wi], p_v2["name"], "v2")[0][0] + "\n" + _person_docs_3hop(p_v2)[0][0] + "\n" + _uni_docs(u_v2)[0][0]
        qas_v1 = _ripple_3hop_qas(oname, u_v1)
        qas_v2 = _ripple_3hop_qas(oname, u_v2)

        add_3hop_probe(owid, "recurring", "ctx", 2, org_intro_doc[wi], oname, ctx_v1, owid, qas_v1, "mutable_v1_ctx", None)
        fwid, ftxt = next_filler()
        add_3hop_probe(owid, "recurring", "after", 2, org_intro_doc[wi], oname, ftxt, fwid, qas_v1, "mutable_v1_stale", [otg, b2_tg, u2_tg])

        add_3hop_probe(owid, "recurring", "ctx", 3, org_intro_doc[wi], oname, ctx_v2, owid, qas_v2, "mutable_v2_ctx", None)
        fwid, ftxt = next_filler()
        add_3hop_probe(owid, "recurring", "after", 3, org_intro_doc[wi], oname, ftxt, fwid, qas_v2, "mutable_v2_new", [otg, b2_tg, u2_tg])

    for wi in range(n_mutable, w_orgs):
        owid = bw.world_id(3, wi)
        oname = org_names[wi]
        p_idx = 2 * n_mutable + (wi - n_mutable)
        p_st = people[p_idx]
        u_st = unis[person_uni_idx[p_idx]]
        otg = org_tags[wi]
        bst_tg = person_tags[p_idx]
        ust_tg = uni_tags[person_uni_idx[p_idx]]
        ctx_st = _org_docs(oname, org_cities[wi], p_st["name"], "v1")[0][0] + "\n" + _person_docs_3hop(p_st)[0][0] + "\n" + _uni_docs(u_st)[0][0]
        qas_st = _ripple_3hop_qas(oname, u_st)
        add_3hop_probe(owid, "recurring", "ctx", 2, org_intro_doc[wi], oname, ctx_st, owid, qas_st, "stable_ctx", None)
        fwid, ftxt = next_filler()
        add_3hop_probe(owid, "recurring", "after", 2, org_intro_doc[wi], oname, ftxt, fwid, qas_st, "stable_after", [otg, bst_tg, ust_tg])

    for ci in range(n_controls):
        cwid = bw.world_id(4, ci)
        oname = org_names[w_orgs + ci]
        p_idx = n_stream_people + ci
        p_c = people[p_idx]
        u_c = unis[person_uni_idx[p_idx]]
        ctx_c = _org_docs(oname, org_cities[w_orgs + ci], p_c["name"], "v1")[0][0] + "\n" + _person_docs_3hop(p_c)[0][0] + "\n" + _uni_docs(u_c)[0][0]
        qas_c = _ripple_3hop_qas(oname, u_c)
        add_3hop_probe(cwid, "control", "ctx_control", 1, None, oname, ctx_c, cwid, qas_c, "control_ctx", None)
        fwid, ftxt = next_filler()
        add_3hop_probe(cwid, "control", "never", 1, None, oname, ftxt, fwid, qas_c, "control_never", None)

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
        "stable_worlds": [str(bw.world_id(3, wi)) for wi in range(n_mutable, w_orgs)],
        "probe_roles": probe_roles,
    }
    (out_dir / "mutable_map.json").write_text(json.dumps(mutable_map, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "multihop_map.json").write_text(
        json.dumps({"mode": "ripple3", "hops": 3, "n_unis": n_unis, "probes": hop_entries}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n37_multihop_ripple3_qa",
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
        "streams": {
            "blocked": {
                "stream_docs": doc_idx,
                "probes": pi,
                "events": len(events),
                "worlds": n_unis + n_stream_people + w_orgs,
                "n_unis": n_unis,
                "n_mutable": n_mutable,
                "n_stable": n_stable,
                "controls": n_controls,
                "phase1_end_doc": phase1_end_doc,
                "hops": 3,
            }
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return doc_idx, pi, len(events)


# ---------------------------------------------------------------------------
# Mode 2: Real HotpotQA Validation 2-Hop Continual Stream (`nt-qa-multihop-hotpot`)
# ---------------------------------------------------------------------------

def build_hotpot_eval_package(
    out_dir: Path,
    items: list[dict],
    n_worlds: int,
    n_controls: int,
    doc_len: int,
    cp_every_worlds: int,
    data_seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3602)

    pool = list(items)
    rng.shuffle(pool)
    # Deduplicate supporting article titles globally across all chosen questions for crisp 1-to-1 slots
    used_titles: set[str] = set()
    chosen: list[dict] = []
    need_tot = n_worlds + n_controls + 8
    for ex in pool:
        t1 = ex["hop1_title"].lower()
        t2 = ex["hop2_title"].lower()
        if t1 in used_titles or t2 in used_titles:
            continue
        used_titles.add(t1)
        used_titles.add(t2)
        chosen.append(ex)
        if len(chosen) >= need_tot:
            break
    if len(chosen) < need_tot:
        raise RuntimeError(f"Need {need_tot} title-disjoint HotpotQA items, found {len(chosen)}")

    rec_items = chosen[:n_worlds]
    ctrl_items = chosen[n_worlds : n_worlds + n_controls]
    filler_items = chosen[n_worlds + n_controls :]

    # Stub train/val
    stub_b = bytearray()
    stub_c = bytearray()
    for wi in range(8):
        fx = filler_items[wi % len(filler_items)]
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        pb, pc = qa31.make_passage_doc(tg, f"Title: {fx['hop1_title']}\n{fx['hop1_text']}\n", N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, "", [(fx["question"], fx["answer"])], N, bw.ROLE_CTX, mark_answers=True)
        stub_b.extend(pb)
        stub_b.extend(tb)
        stub_c.extend(pc)
        stub_c.extend(tc)
    for split in ("train", "val"):
        (out_dir / f"{split}.bytes").write_bytes(stub_b)
        (out_dir / f"{split}.cls").write_bytes(stub_c)
        (out_dir / f"{split}.nll").write_bytes(b"\x00" * (4 * len(stub_b)))

    s_bytes = bytearray()
    s_cls = bytearray()
    doc_csv = ["doc,world,world_kind,k,intro_doc,gap,tag,exact_bits\n"]
    events: list[tuple[int, str]] = []
    doc_idx = 0

    # Half 1: All Hop-2 supporting Wikipedia articles (`wid = world_id(3, 10000 + wi)`, 2 docs each)
    hop2_tags: list[int] = []
    for wi, ex in enumerate(rec_items):
        wid2 = bw.world_id(3, 10000 + wi)
        tg2 = bw.world_tag(wid2, data_seed)
        hop2_tags.append(tg2)
        txt2 = f"Title: {ex['hop2_title']}\n{ex['hop2_text']}\n"
        intro_i = doc_idx
        for k in range(2):
            db, dc = qa31.make_passage_doc(tg2, txt2, N, bw.ROLE_STREAM_INTRO if k == 0 else bw.ROLE_STREAM_LATER)
            s_bytes.extend(db)
            s_cls.extend(dc)
            doc_csv.append(f"{doc_idx},{wid2},recurring,{k},{intro_i},{doc_idx - intro_i},{tg2:06d},0.000000\n")
            doc_idx += 1
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == n_worlds:
            events.append((doc_idx - 1, "checkpoint"))

    # Half 2: All Hop-1 anchor Wikipedia articles (`wid = world_id(3, wi)`, separated by `n_worlds` worlds!)
    hop1_tags: list[int] = []
    hop1_intros: list[int] = []
    for wi, ex in enumerate(rec_items):
        wid1 = bw.world_id(3, wi)
        tg1 = bw.world_tag(wid1, data_seed)
        hop1_tags.append(tg1)
        txt1 = f"Title: {ex['hop1_title']}\n{ex['hop1_text']}\n"
        intro_i = doc_idx
        hop1_intros.append(intro_i)
        for k in range(2):
            db, dc = qa31.make_passage_doc(tg1, txt1, N, bw.ROLE_STREAM_INTRO if k == 0 else bw.ROLE_STREAM_LATER)
            s_bytes.extend(db)
            s_cls.extend(dc)
            doc_csv.append(f"{doc_idx},{wid1},recurring,{k},{intro_i},{doc_idx - intro_i},{tg1:06d},0.000000\n")
            doc_idx += 1
        if (wi + 1) % cp_every_worlds == 0 or (wi + 1) == n_worlds:
            events.append((doc_idx - 1, "checkpoint"))

    (out_dir / "stream_blocked.bytes").write_bytes(s_bytes)
    (out_dir / "stream_blocked.cls").write_bytes(s_cls)
    (out_dir / "stream_blocked.nll").write_bytes(b"\x00" * (4 * len(s_bytes)))
    (out_dir / "stream_blocked.docs.csv").write_text("".join(doc_csv), encoding="utf-8", newline="\n")

    # Held-out real 2-hop HotpotQA probes (RAW `Question: ...\nAnswer: ...` — NO Title hint!)
    p_bytes = bytearray()
    p_cls = bytearray()
    p_csv = ["probe,world,world_kind,variant,test_k,prefix_world,intro_doc,test_tag,prefix_tag,prefix_bits,test_bits\n"]
    hop_entries: list[dict] = []
    qa_meta: list[dict] = []
    pi = 0

    def add_hp_probe(wid: int, kind: str, var: str, intro_doc: int | None, pref_txt: str, pwid: int, ex: dict, h1_tg: int | None, h2_tg: int | None):
        nonlocal pi
        tg = bw.world_tag(wid, data_seed)
        ptg = bw.world_tag(pwid, data_seed)
        role = bw.ROLE_CTX if var in ("ctx", "ctx_control") else (bw.ROLE_AFTER if var == "after" else bw.ROLE_NEVER)
        pb, pc = qa31.make_passage_doc(ptg, pref_txt, N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, "", [(ex["question"], ex["answer"])], N, role, mark_answers=True)
        p_bytes.extend(pb)
        p_bytes.extend(tb)
        p_cls.extend(pc)
        p_cls.extend(tc)
        intro_s = "" if intro_doc is None else str(intro_doc)
        p_csv.append(f"{pi},{wid},{kind},{var},2,{pwid},{intro_s},{tg:06d},{ptg:06d},0.000000,0.000000\n")
        if h1_tg is not None and h2_tg is not None:
            hop_entries.append({"probe": pi, "hop1_tag": h1_tg, "hop2_tag": h2_tg, "qtype": ex["qtype"]})
        qa_meta.append({"probe": pi, "world": str(wid), "kind": kind, "variant": var, "qtype": ex["qtype"], "answer": ex["answer"]})
        pi += 1

    for wi, ex in enumerate(rec_items):
        wid1 = bw.world_id(3, wi)
        ctx_txt = f"Title: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n\nTitle: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n"
        add_hp_probe(wid1, "recurring", "ctx", hop1_intros[wi], ctx_txt, wid1, ex, None, None)
        fx = filler_items[wi % len(filler_items)]
        fwid = bw.world_id(5, wi)
        ftxt = f"Title: {fx['hop1_title']}\n{fx['hop1_text'][:900]}\n"
        add_hp_probe(wid1, "recurring", "after", hop1_intros[wi], ftxt, fwid, ex, hop1_tags[wi], hop2_tags[wi])

    for ci, ex in enumerate(ctrl_items):
        cwid = bw.world_id(4, ci)
        ctx_txt = f"Title: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n\nTitle: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n"
        add_hp_probe(cwid, "control", "ctx_control", None, ctx_txt, cwid, ex, None, None)
        fx = filler_items[(n_worlds + ci) % len(filler_items)]
        fwid = bw.world_id(5, n_worlds + ci)
        ftxt = f"Title: {fx['hop1_title']}\n{fx['hop1_text'][:900]}\n"
        add_hp_probe(cwid, "control", "never", None, ftxt, fwid, ex, None, None)

    (out_dir / "probe_blocked.bytes").write_bytes(p_bytes)
    (out_dir / "probe_blocked.cls").write_bytes(p_cls)
    (out_dir / "probe_blocked.nll").write_bytes(b"\x00" * (4 * len(p_bytes)))
    (out_dir / "probe_blocked.csv").write_text("".join(p_csv), encoding="utf-8", newline="\n")

    ev_csv = ["event,after_doc,kind,world,delay\n"]
    for ei, (after_doc, kind) in enumerate(events):
        ev_csv.append(f"{ei},{after_doc},{kind},,\n")
    (out_dir / "events_blocked.csv").write_text("".join(ev_csv), encoding="utf-8", newline="\n")

    (out_dir / "qa_map.json").write_text(
        json.dumps({"mode": "eval", "n_worlds": n_worlds, "n_controls": n_controls, "probes": qa_meta}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "multihop_map.json").write_text(
        json.dumps({"mode": "hotpot", "n_worlds": n_worlds, "probes": hop_entries}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n36_hotpotqa_multihop_eval",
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
# Mode 3: Lightweight 2-Hop Compositional QA SFT (`hotpotqa/train` + EnWiki)
# ---------------------------------------------------------------------------

def build_multihop_sft_package(
    out_dir: Path,
    train_items: list[dict],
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
    rng = random.Random(data_seed * 1009 + 3603)

    pool = list(train_items)
    rng.shuffle(pool)
    if len(pool) < 64:
        raise RuntimeError(f"Need >= 64 HotpotQA train items, found {len(pool)}")
    n_val = max(32, min(len(pool) // 10, val_pairs))
    val_items = pool[:n_val]
    tr_items = pool[n_val:]

    tr_bytes = bytearray()
    tr_cls = bytearray()
    ctx_count = 0
    for wi in range(train_windows):
        if len(enwiki_chunked) >= 4 and rng.random() < enwiki_mix:
            _, chs = enwiki_chunked[rng.randrange(len(enwiki_chunked))]
            tg = bw.world_tag(bw.world_id(0, wi), data_seed)
            pb, pc = bw.make_intro_doc(tg, chs[0], bw.ROLE_PREFIX)
            tb, tc = bw.make_later_doc(tg, chs[1], set(), bw.ROLE_CTX)
            tr_bytes.extend(pb)
            tr_bytes.extend(tb)
            tr_cls.extend(pc)
            tr_cls.extend(tc)
            ctx_count += 1
            continue

        ex = tr_items[wi % len(tr_items)]
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        # Randomly flip [Para1, Para2] vs [Para2, Para1] order so the model composes regardless of hop order!
        if rng.random() < 0.5:
            p_txt = f"Title: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n\nTitle: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n"
        else:
            p_txt = f"Title: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n\nTitle: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n"
        # 20% closed-book negative prefix so the model doesn't blindly hallucinate when context is unrelated
        if rng.random() < 0.20:
            oth = tr_items[(wi + 17) % len(tr_items)]
            p_txt = f"Title: {oth['hop1_title']}\n{oth['hop1_text'][:900]}\n"
            role = bw.ROLE_NEVER
        else:
            role = bw.ROLE_CTX
            ctx_count += 1
        pb, pc = qa31.make_passage_doc(tg, p_txt, N, bw.ROLE_PREFIX)
        hdr = f"Title: {ex['hop1_title']}" if rng.random() < 0.35 else ""
        tb, tc = qa31.make_qa_doc(tg, hdr, [(ex["question"], ex["answer"])], N, role, mark_answers=True)
        tr_bytes.extend(pb)
        tr_bytes.extend(tb)
        tr_cls.extend(pc)
        tr_cls.extend(tc)

    val_bytes = bytearray()
    val_cls = bytearray()
    for vi in range(val_pairs):
        ex = val_items[vi % len(val_items)]
        tg = bw.world_tag(bw.world_id(1, vi), data_seed)
        p_txt = f"Title: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n\nTitle: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n"
        pb, pc = qa31.make_passage_doc(tg, p_txt, N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, "", [(ex["question"], ex["answer"])], N, bw.ROLE_CTX, mark_answers=True)
        val_bytes.extend(pb)
        val_bytes.extend(tb)
        val_cls.extend(pc)
        val_cls.extend(tc)

        oth = val_items[(vi + 7) % len(val_items)]
        otg = bw.world_tag(bw.world_id(1, val_pairs + vi), data_seed)
        pb2, pc2 = qa31.make_passage_doc(otg, f"Title: {oth['hop1_title']}\n{oth['hop1_text'][:900]}\n", N, bw.ROLE_PREFIX)
        tb2, tc2 = qa31.make_qa_doc(tg, "", [(ex["question"], ex["answer"])], N, bw.ROLE_NEVER, mark_answers=True)
        val_bytes.extend(pb2)
        val_bytes.extend(tb2)
        val_cls.extend(pc2)
        val_cls.extend(tc2)

    (out_dir / "train.bytes").write_bytes(tr_bytes)
    (out_dir / "train.cls").write_bytes(tr_cls)
    (out_dir / "train.nll").write_bytes(b"\x00" * (4 * len(tr_bytes)))
    (out_dir / "val.bytes").write_bytes(val_bytes)
    (out_dir / "val.cls").write_bytes(val_cls)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(val_bytes)))

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n36_hotpotqa_multihop_sft",
        "model_seed": 1,
        "data_seed": data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": ctx_count / max(1, train_windows),
        "tag_len": bw.TAG_LEN,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "splits": {
            "train": {"docs": train_windows, "windows": train_windows, "ctx_windows": ctx_count, "paired": False, "bytes": len(tr_bytes), "true_bpb": 0.0},
            "val": {"docs": 2 * val_pairs, "windows": 2 * val_pairs, "paired": True, "bytes": len(val_bytes), "true_bpb": 0.0},
        },
        "streams": {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return train_windows, 2 * val_pairs


# ---------------------------------------------------------------------------
# Mode 3b (N38): Mixed-Format Compositional SFT
#   35% EnWiki fluency + 20% SQuAD 1-hop + 35% HotpotQA 2-hop + 10% disjoint 3-hop chains
# ---------------------------------------------------------------------------

_TRAIN3_ORGS = [
    "Meridian Geodesy Bureau", "Caledon Optics Syndicate", "Solstice Telemetry Center",
    "Boreal Acoustics Office", "Vespera Metrology Board", "Halcyon Cartography Unit",
    "Pelagic Photometry Lab", "Tundra Spectroscopy Group", "Zephyr Gravimetry Center",
    "Aurelia Seismology Corps", "Kestrel Hydrography Unit", "Ochre Barometry Bureau",
    "Saffron Cryogenics Lab", "Cinder Magnetics Office", "Linden Interferometry Group",
    "Rowan Radiometry Board", "Gorse Polarimetry Unit", "Thistle Altimetry Center",
    "Mallow Dosimetry Office", "Clover Chronometry Lab", "Bramble Calorimetry Unit",
    "Fennel Densitometry Group", "Yarrow Photogrammetry Lab", "Sorrel Viscometry Bureau",
]
_TRAIN3_PEOPLE = [
    "Prof. Tobias Lindqvist", "Prof. Miriam Alverez", "Prof. Henrik Odegard", "Prof. Simone Bouchard",
    "Prof. Lukas Varga", "Prof. Amara Osei", "Prof. Kenji Takahashi", "Prof. Clara Lindstrom",
    "Prof. Rafael Mendoza", "Prof. Freja Holm", "Prof. Viktor Novak", "Prof. Leila Haddad",
    "Prof. Matteo Conti", "Prof. Ingrid Solheim", "Prof. Rohan Kulkarni", "Prof. Anouk Vermeulen",
    "Prof. David Kowalski", "Prof. Nora Bergstrom", "Prof. Tariq Mansour", "Prof. Elena Popescu",
    "Prof. Owen Gallagher", "Prof. Mei-Ling Zhou", "Prof. Jakob Nielsen", "Prof. Sofia Duarte",
]
_TRAIN3_ACADEMIES = [
    ("Academy of Karlstad", "Varmland", "Dean Oskar Holmberg", "1584"),
    ("Institute of Brig", "Valais", "Dean Celine Rochat", "1642"),
    ("College of Aveiro", "Beira", "Dean Tiago Nogueira", "1719"),
    ("Polytechnic of Zwolle", "Overijssel", "Dean Bram Hendriks", "1831"),
    ("Academy of Tromso", "Troms", "Dean Astrid Bakke", "1795"),
    ("College of Vicenza", "Veneto", "Dean Marco Bellini", "1528"),
    ("Institute of Odense", "Funen", "Dean Mette Sorensen", "1673"),
    ("Academy of Namur", "Wallonia", "Dean Luc Deschamps", "1746"),
    ("College of Klagenfurt", "Carinthia", "Dean Petra Gruber", "1612"),
    ("Institute of Parnu", "Parnu", "Dean Kati Tamm", "1804"),
    ("Academy of Ulm", "Swabia", "Dean Stefan Weber", "1561"),
    ("College of Inverness", "Highlands", "Dean Callum Reid", "1768"),
    ("Institute of Nelson", "Tasman", "Dean Fiona Kerr", "1872"),
    ("Academy of Moncton", "Acadia", "Dean Andre Arsenault", "1849"),
    ("College of Sendai", "Miyagi", "Dean Haruto Sato", "1736"),
    ("Institute of Kuopio", "Savonia", "Dean Mikko Laine", "1817"),
]


def _make_disjoint_3hop_example(rng: random.Random) -> tuple[str, str, str, str]:
    """Generate a strictly training-only 3-hop chain (`Org -> Prof -> Academy`) using disjoint entities."""
    org = rng.choice(_TRAIN3_ORGS)
    person = rng.choice(_TRAIN3_PEOPLE)
    acad, region, dean, year = rng.choice(_TRAIN3_ACADEMIES)
    d_org = f"Title: {org}\nOfficial Bulletin: {org} is overseen by {person}."
    d_per = f"Title: {person}\nCurriculum Record: {person} studied at {acad} before leading technical audits."
    d_aca = f"Title: {acad}\nCharter Archive: {acad} sits in {region}, headed by {dean}, and opened in {year}."
    parts = [d_org, d_per, d_aca]
    rng.shuffle(parts)
    prefix = "\n\n".join(parts) + "\n"
    qtype = rng.randrange(3)
    if qtype == 0:
        q = f"In which region is the academy where the leader of {org} studied located?"
        a = region
    elif qtype == 1:
        q = f"Who heads the academy where the leader of {org} studied?"
        a = dean
    else:
        q = f"In what year did the academy where the leader of {org} studied open?"
        a = year
    return prefix, org, q, a


def build_sft_mix_package(
    out_dir: Path,
    hotpot_items: list[dict],
    squad_grouped: list[tuple[str, list[tuple[str, list[tuple[str, str]]]]]],
    enwiki_chunked: list[tuple[str, list[bytes]]],
    train_windows: int,
    val_pairs: int,
    enwiki_mix: float,
    squad_mix: float,
    chain3_mix: float,
    doc_len: int,
    data_seed: int,
):
    """N38 Mixed-Format Compositional SFT: EnWiki + SQuAD 1-hop + HotpotQA 2-hop + disjoint 3-hop chains."""
    out_dir.mkdir(parents=True, exist_ok=True)
    N = doc_len
    T = 2 * N
    rng = random.Random(data_seed * 1009 + 3808)

    items = list(hotpot_items)
    rng.shuffle(items)
    val_n = min(val_pairs, max(16, len(items) // 10))
    val_items = items[:val_n]
    tr_items = items[val_n:]
    if not tr_items:
        tr_items = items

    sq_flat: list[tuple[str, str, list[tuple[str, str]]]] = []
    for title, paras in squad_grouped:
        for ctx, qas in paras:
            if qas:
                sq_flat.append((title, ctx, qas))
    rng.shuffle(sq_flat)

    tr_bytes = bytearray()
    tr_cls = bytearray()
    ctx_count = 0
    counts = {"enwiki": 0, "squad": 0, "hotpot": 0, "chain3": 0}
    for wi in range(train_windows):
        u = rng.random()
        tg = bw.world_tag(bw.world_id(0, wi), data_seed)
        if len(enwiki_chunked) >= 4 and u < enwiki_mix:
            _, chs = enwiki_chunked[rng.randrange(len(enwiki_chunked))]
            pb, pc = bw.make_intro_doc(tg, chs[0], bw.ROLE_PREFIX)
            tb, tc = bw.make_later_doc(tg, chs[1], set(), bw.ROLE_CTX)
            ctx_count += 1
            counts["enwiki"] += 1
        elif sq_flat and u < enwiki_mix + squad_mix:
            title, ctx, qas = sq_flat[wi % len(sq_flat)]
            q_sel, a_sel = rng.choice(qas)
            if rng.random() < 0.20:
                ot, oc, _ = sq_flat[(wi + 13) % len(sq_flat)]
                p_txt = f"Title: {ot}\n{oc[:1200]}\n"
                role = bw.ROLE_NEVER
            else:
                p_txt = f"Title: {title}\n{ctx[:1200]}\n"
                role = bw.ROLE_CTX
                ctx_count += 1
            pb, pc = qa31.make_passage_doc(tg, p_txt, N, bw.ROLE_PREFIX)
            hdr = f"Title: {title}" if rng.random() < 0.65 else ""
            tb, tc = qa31.make_qa_doc(tg, hdr, [(q_sel, a_sel)], N, role, mark_answers=True)
            counts["squad"] += 1
        elif u < enwiki_mix + squad_mix + chain3_mix:
            p_txt, org_name, q3, a3 = _make_disjoint_3hop_example(rng)
            if rng.random() < 0.15:
                p_txt, _, _, _ = _make_disjoint_3hop_example(rng)
                role = bw.ROLE_NEVER
            else:
                role = bw.ROLE_CTX
                ctx_count += 1
            pb, pc = qa31.make_passage_doc(tg, p_txt, N, bw.ROLE_PREFIX)
            hdr = f"Title: {org_name}" if rng.random() < 0.65 else ""
            tb, tc = qa31.make_qa_doc(tg, hdr, [(q3, a3)], N, role, mark_answers=True)
            counts["chain3"] += 1
        else:
            ex = tr_items[wi % len(tr_items)]
            if rng.random() < 0.5:
                p_txt = f"Title: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n\nTitle: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n"
            else:
                p_txt = f"Title: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n\nTitle: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n"
            if rng.random() < 0.20:
                oth = tr_items[(wi + 17) % len(tr_items)]
                p_txt = f"Title: {oth['hop1_title']}\n{oth['hop1_text'][:900]}\n"
                role = bw.ROLE_NEVER
            else:
                role = bw.ROLE_CTX
                ctx_count += 1
            pb, pc = qa31.make_passage_doc(tg, p_txt, N, bw.ROLE_PREFIX)
            hdr = f"Title: {ex['hop1_title']}" if rng.random() < 0.35 else ""
            tb, tc = qa31.make_qa_doc(tg, hdr, [(ex["question"], ex["answer"])], N, role, mark_answers=True)
            counts["hotpot"] += 1
        tr_bytes.extend(pb)
        tr_bytes.extend(tb)
        tr_cls.extend(pc)
        tr_cls.extend(tc)

    val_bytes = bytearray()
    val_cls = bytearray()
    for vi in range(val_pairs):
        ex = val_items[vi % len(val_items)]
        tg = bw.world_tag(bw.world_id(1, vi), data_seed)
        p_txt = f"Title: {ex['hop1_title']}\n{ex['hop1_text'][:900]}\n\nTitle: {ex['hop2_title']}\n{ex['hop2_text'][:900]}\n"
        pb, pc = qa31.make_passage_doc(tg, p_txt, N, bw.ROLE_PREFIX)
        tb, tc = qa31.make_qa_doc(tg, "", [(ex["question"], ex["answer"])], N, bw.ROLE_CTX, mark_answers=True)
        val_bytes.extend(pb)
        val_bytes.extend(tb)
        val_cls.extend(pc)
        val_cls.extend(tc)

        oth = val_items[(vi + 7) % len(val_items)]
        otg = bw.world_tag(bw.world_id(1, val_pairs + vi), data_seed)
        pb2, pc2 = qa31.make_passage_doc(otg, f"Title: {oth['hop1_title']}\n{oth['hop1_text'][:900]}\n", N, bw.ROLE_PREFIX)
        tb2, tc2 = qa31.make_qa_doc(tg, "", [(ex["question"], ex["answer"])], N, bw.ROLE_NEVER, mark_answers=True)
        val_bytes.extend(pb2)
        val_bytes.extend(tb2)
        val_cls.extend(pc2)
        val_cls.extend(tc2)

    (out_dir / "train.bytes").write_bytes(tr_bytes)
    (out_dir / "train.cls").write_bytes(tr_cls)
    (out_dir / "train.nll").write_bytes(b"\x00" * (4 * len(tr_bytes)))
    (out_dir / "val.bytes").write_bytes(val_bytes)
    (out_dir / "val.cls").write_bytes(val_cls)
    (out_dir / "val.nll").write_bytes(b"\x00" * (4 * len(val_bytes)))

    summary = {
        "benchmark": "ahlm-worldstream-natural",
        "format_version": 1,
        "preset": "n38_mixed_compositional_sft",
        "model_seed": 1,
        "data_seed": data_seed,
        "doc_len": T,
        "ws_doc_len": N,
        "window_docs": 2,
        "ctx_prob_train": ctx_count / max(1, train_windows),
        "mix_counts": counts,
        "tag_len": bw.TAG_LEN,
        "classes": ["tag", "header_known", "header_world", "body_shared", "body_first", "body_recur"],
        "roles": ["prefix", "ctx", "never", "after", "stream_intro", "stream_later"],
        "splits": {
            "train": {"docs": train_windows, "windows": train_windows, "ctx_windows": ctx_count, "paired": False, "bytes": len(tr_bytes), "true_bpb": 0.0},
            "val": {"docs": 2 * val_pairs, "windows": 2 * val_pairs, "paired": True, "bytes": len(val_bytes), "true_bpb": 0.0},
        },
        "streams": {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return train_windows, 2 * val_pairs


# ---------------------------------------------------------------------------
# Offline Synthetic Smoke Test (All 3 Modes)
# ---------------------------------------------------------------------------

def _make_synthetic_hotpot(n_items: int = 80) -> list[dict]:
    rng = random.Random(3636)
    people = _make_unique_people(n_items, rng)
    out = []
    for i in range(n_items):
        p = people[i]
        film = f"Chronicle of Sector {i:03d}"
        out.append(
            {
                "qtype": "bridge",
                "question": f"At which university did the director of {film} earn a doctorate?",
                "answer": p["alma_mater"],
                "hop1_title": film,
                "hop1_text": f"{film} is a documentary film directed by {p['name']} and released in {1980 + (i % 40)}.",
                "hop2_title": p["name"],
                "hop2_text": f"{p['name']} was born in {p['birthplace']} and earned a doctorate at {p['alma_mater']}.",
            }
        )
    return out


def run_synthetic_smoke(out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    # 1. Ripple mode
    r_dir = out_root / "smoke_ripple"
    rd, rp, re = build_ripple_package(r_dir, n_mutable=16, n_stable=16, n_controls=4, doc_len=2048, cp_every_worlds=8, data_seed=1)
    assert (r_dir / "stream_blocked.bytes").stat().st_size == rd * 2048
    assert (r_dir / "probe_blocked.bytes").stat().st_size == rp * 4096
    mhm = json.loads((r_dir / "multihop_map.json").read_text(encoding="utf-8"))
    assert len(mhm["probes"]) == 2 * 16 + 16
    (r_dir / "stream_blocked.bytes").read_bytes().decode("utf-8")
    (r_dir / "probe_blocked.bytes").read_bytes().decode("utf-8")

    # 1b. Ripple-3 mode (N37 3-hop compositional + ripple belief revision)
    r3_dir = out_root / "smoke_ripple3"
    r3d, r3p, r3e = build_ripple3_package(r3_dir, n_mutable=12, n_stable=12, n_controls=4, doc_len=2048, cp_every_worlds=6, data_seed=1)
    assert (r3_dir / "stream_blocked.bytes").stat().st_size == r3d * 2048
    assert (r3_dir / "probe_blocked.bytes").stat().st_size == r3p * 4096
    mhm3 = json.loads((r3_dir / "multihop_map.json").read_text(encoding="utf-8"))
    assert len(mhm3["probes"]) == 2 * 12 + 12
    assert all(len(e["hop_tags"]) == 3 for e in mhm3["probes"])
    (r3_dir / "stream_blocked.bytes").read_bytes().decode("utf-8")
    (r3_dir / "probe_blocked.bytes").read_bytes().decode("utf-8")

    # 2. Hotpot mode
    syn_hp = _make_synthetic_hotpot(80)
    h_dir = out_root / "smoke_hotpot"
    hd, hp, he = build_hotpot_eval_package(h_dir, syn_hp, n_worlds=24, n_controls=4, doc_len=2048, cp_every_worlds=12, data_seed=1)
    assert (h_dir / "stream_blocked.bytes").stat().st_size == hd * 2048
    assert (h_dir / "probe_blocked.bytes").stat().st_size == hp * 4096
    mhm_h = json.loads((h_dir / "multihop_map.json").read_text(encoding="utf-8"))
    assert len(mhm_h["probes"]) == 24
    (h_dir / "stream_blocked.bytes").read_bytes().decode("utf-8")
    (h_dir / "probe_blocked.bytes").read_bytes().decode("utf-8")

    # 3. Multi-hop SFT mode
    s_dir = out_root / "smoke_sft"
    nt, nv = build_multihop_sft_package(s_dir, syn_hp, [], train_windows=64, val_pairs=16, enwiki_mix=0.0, doc_len=2048, data_seed=1)
    assert (s_dir / "train.bytes").stat().st_size == nt * 4096
    assert (s_dir / "val.bytes").stat().st_size == nv * 4096

    # 3b. N38 Mixed-Format Compositional SFT mode
    sm_dir = out_root / "smoke_sft_mix"
    syn_sq = [("Synthetic Topic", [("Synthetic Topic was founded in 1991 in Geneva.", [("When was Synthetic Topic founded?", "1991")])])]
    ntm, nvm = build_sft_mix_package(sm_dir, syn_hp, syn_sq, [], train_windows=64, val_pairs=16, enwiki_mix=0.0, squad_mix=0.25, chain3_mix=0.25, doc_len=2048, data_seed=1)
    assert (sm_dir / "train.bytes").stat().st_size == ntm * 4096
    assert (sm_dir / "val.bytes").stat().st_size == nvm * 4096

    print(
        f"N36/N37/N38 multi-hop smoke test PASSED: "
        f"ripple({rd} docs, {rp} probes, {re} cps), "
        f"ripple3({r3d} docs, {r3p} probes, {r3e} cps), "
        f"hotpot({hd} docs, {hp} probes, {he} cps), "
        f"sft({nt} tr, {nv} val), sft_mix({ntm} tr, {nvm} val)"
    )


def main():
    ap = argparse.ArgumentParser(description="Build N36/N37/N38 Multi-Hop Compositional Continual QA & Ripple Belief Revision packages.")
    ap.add_argument("--mode", choices=["ripple", "ripple3", "hotpot", "sft", "sft_mix"], default="ripple")
    ap.add_argument("--out", default="", help="Output package directory")
    ap.add_argument("--hotpot-cache", default="/content/cache_hotpot", help="HotpotQA Parquet cache directory")
    ap.add_argument("--qa-cache", default="/content/cache_qa", help="SQuAD Parquet cache directory (for sft_mix mode)")
    ap.add_argument("--enwiki-cache", default="/content/cache_enwiki", help="Optional EnWiki Parquet cache dir (for sft fluency mix)")
    ap.add_argument("--enwiki-mix", type=float, default=0.20, help="Fraction of EnWiki fluency windows in sft mode (default 0.20)")
    ap.add_argument("--squad-mix", type=float, default=0.20, help="Fraction of SQuAD 1-hop QA windows in sft_mix mode (default 0.20)")
    ap.add_argument("--chain3-mix", type=float, default=0.10, help="Fraction of disjoint 3-hop chain windows in sft_mix mode (default 0.10)")
    ap.add_argument("--train-windows", type=int, default=8000, help="SFT train windows (default 8000)")
    ap.add_argument("--val-pairs", type=int, default=128, help="SFT paired val windows (default 128)")
    ap.add_argument("--worlds", type=int, default=192, help="Recurring 2-hop worlds for hotpot mode (default 192)")
    ap.add_argument("--mutable-worlds", type=int, default=64, help="Mutable ripple chains for ripple mode (default 64)")
    ap.add_argument("--stable-worlds", type=int, default=64, help="Stable 2-hop chains for ripple mode (default 64)")
    ap.add_argument("--controls", type=int, default=16, help="Unseen control worlds (default 16)")
    ap.add_argument("--cp-every", type=int, default=64, help="Checkpoint cadence in worlds (default 64)")
    ap.add_argument("--doc-len", type=int, default=2048, help="Single document length in bytes (default 2048)")
    ap.add_argument("--data-seed", type=int, default=1)
    ap.add_argument("--split", choices=["train", "validation"], default="validation", help="HotpotQA split for hotpot mode (default validation)")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run fast offline self-test of all 3 modes")
    args = ap.parse_args()

    t0 = time.time()
    if args.synthetic_smoke:
        out_root = Path(args.out) if args.out else Path("data/n36-multihop-smoke")
        run_synthetic_smoke(out_root)
        return

    if not args.out:
        ap.error("--out is required unless --synthetic-smoke is set")
    out_dir = Path(args.out)

    if args.mode == "ripple":
        nd, np_, ne = build_ripple_package(
            out_dir, args.mutable_worlds, args.stable_worlds, args.controls, args.doc_len, args.cp_every, args.data_seed
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {nd} stream docs, {np_} probes, {ne} checkpoints")
    elif args.mode == "ripple3":
        nd, np_, ne = build_ripple3_package(
            out_dir, args.mutable_worlds, args.stable_worlds, args.controls, args.doc_len, args.cp_every, args.data_seed
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {nd} stream docs, {np_} probes, {ne} checkpoints")
    elif args.mode == "hotpot":
        print(f"Loading hotpotqa/hotpot_qa {args.split} split into {args.hotpot_cache}...")
        items = load_hotpot_items(args.split, Path(args.hotpot_cache), max_items=4000)
        print(f"  loaded {len(items)} clean 2-hop HotpotQA {args.split} items")
        nd, np_, ne = build_hotpot_eval_package(
            out_dir, items, args.worlds, args.controls, args.doc_len, args.cp_every, args.data_seed
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {nd} stream docs, {np_} probes, {ne} checkpoints")
    elif args.mode == "sft_mix":
        print(f"Loading hotpotqa/hotpot_qa train split into {args.hotpot_cache}...")
        items = load_hotpot_items("train", Path(args.hotpot_cache), max_items=12000)
        print(f"  loaded {len(items)} clean 2-hop HotpotQA train items")
        sq_grouped = qa31.load_squad_grouped("train", Path(args.qa_cache))
        print(f"  loaded {len(sq_grouped)} SQuAD train articles for {args.squad_mix:.0%} 1-hop mix")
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
                print(f"  warning: EnWiki fluency mix unavailable ({e}); proceeding without EnWiki mix")
        nt, nv = build_sft_mix_package(
            out_dir, items, sq_grouped, enw_chunked,
            args.train_windows, args.val_pairs, args.enwiki_mix, args.squad_mix, args.chain3_mix,
            args.doc_len, args.data_seed,
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {nt} train windows, {nv} val windows")
    else:
        print(f"Loading hotpotqa/hotpot_qa train split into {args.hotpot_cache}...")
        items = load_hotpot_items("train", Path(args.hotpot_cache), max_items=12000)
        print(f"  loaded {len(items)} clean 2-hop HotpotQA train items")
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
                print(f"  warning: EnWiki fluency mix unavailable ({e}); proceeding with pure HotpotQA SFT")
        nt, nv = build_multihop_sft_package(
            out_dir, items, enw_chunked, args.train_windows, args.val_pairs, args.enwiki_mix, args.doc_len, args.data_seed
        )
        print(f"Wrote {out_dir} in {time.time() - t0:.1f}s: {nt} train windows, {nv} val windows")


if __name__ == "__main__":
    main()
