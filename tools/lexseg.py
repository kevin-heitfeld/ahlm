"""Prototype (Python + numpy/scipy): unsupervised lexicon segmentation for the M4 warm start.

Unigram language model over substrings of up to --maxlen bytes, trained with variational-Bayes
EM (sparse Dirichlet prior) on --train-docs training documents, decoded with Viterbi. Optional
--repeat adds a copy-previous-unit transition. No labels are used for training; the labels only
score the result (motif/syllable/regime F1 on val, offset 0, positions 0..T-2 per document).

usage: python tools/lexseg.py data/synth-ambiguous [--train-docs 512] [--iters 25] [--write RUN]
  --write RUN writes runs/RUN/{train,val}.ends for `ahlm-bench train --ends-from RUN`.
"""
import sys, argparse, os
import numpy as np
from scipy.special import digamma, logsumexp

T = 4096
FL = {1: 1 << 0, 2: 1 << 1, 3: 1 << 2}

def load(data, split, ndocs=None):
    b = np.fromfile(os.path.join(data, f"{split}.bytes"), dtype=np.uint8)
    lab = np.fromfile(os.path.join(data, f"{split}.labels"), dtype=np.uint8).reshape(-1, 6)[:, 5]
    D = len(b) // T
    if ndocs: D = min(D, ndocs)
    return b[: D * T].reshape(D, T), lab[: D * T].reshape(D, T)

def codes(docs, L):
    """codes[l-1][d, t] = id of substring docs[d, t-l+1 .. t] (ending at t), -1 if t-l+1 < 0.
    Base-5 code with symbol+1 digits so lengths do not collide."""
    sym = np.searchsorted(np.array(sorted(set(np.unique(docs)))), docs).astype(np.int64) + 1
    D, n = docs.shape
    out = []
    c = np.zeros((D, n), np.int64)
    for l in range(1, L + 1):
        prev = c
        c = np.full((D, n), -1, np.int64)
        if l == 1:
            c[:] = sym
        else:
            c[:, l - 1:] = prev[:, l - 2:-1] * 5 + sym[:, l - 1:]
        out.append(c)
    return out

def forward_backward(lp, ids, D, n, L, want_counts=True):
    """lp: log prob per vocab index (vocab index -1 => -inf). ids[l-1][d,t] vocab index of
    substring of length l ending at t. Returns log Z per doc and expected counts per index."""
    NEG = -1e30
    def tok(l):
        x = ids[l - 1]
        return np.where(x >= 0, lp[np.maximum(x, 0)], NEG)
    toks = [tok(l) for l in range(1, L + 1)]
    a = np.full((D, n + 1), NEG)
    a[:, 0] = 0.0
    for t in range(1, n + 1):
        cand = [a[:, t - l] + toks[l - 1][:, t - 1] for l in range(1, min(L, t) + 1)]
        a[:, t] = logsumexp(np.stack(cand), axis=0)
    logZ = a[:, n]
    if not want_counts:
        return logZ, None, a
    bk = np.full((D, n + 1), NEG)
    bk[:, n] = 0.0
    for t in range(n - 1, -1, -1):
        cand = [toks[l - 1][:, t + l - 1] + bk[:, t + l] for l in range(1, min(L, n - t) + 1)]
        bk[:, t] = logsumexp(np.stack(cand), axis=0)
    counts = np.zeros(len(lp))
    bend = np.zeros((D, n))  # posterior P(segment ends at t)
    for l in range(1, L + 1):
        x = ids[l - 1]
        # segment [t-l+1, t]: a[t-l+1] + tok + bk[t+1]
        post = np.full((D, n), NEG)
        post[:, l - 1:] = a[:, : n - l + 1] + toks[l - 1][:, l - 1:] + bk[:, l:]
        p = np.exp(post - logZ[:, None])
        m = x >= 0
        counts += np.bincount(x[m], weights=p[m], minlength=len(lp))
        bend += p
    return logZ, counts, bend

def viterbi(lp, ids, D, n, L):
    NEG = -1e30
    toks = [np.where(ids[l - 1] >= 0, lp[np.maximum(ids[l - 1], 0)], NEG) for l in range(1, L + 1)]
    a = np.full((D, n + 1), NEG); a[:, 0] = 0
    back = np.zeros((D, n + 1), np.int8)
    for t in range(1, n + 1):
        cand = np.stack([a[:, t - l] + toks[l - 1][:, t - 1] if l <= t else np.full(D, NEG) for l in range(1, L + 1)])
        k = np.argmax(cand, axis=0)
        a[:, t] = cand[k, np.arange(D)]
        back[:, t] = k + 1
    ends = np.zeros((D, n), np.uint8)
    for d in range(D):
        t = n
        while t > 0:
            ends[d, t - 1] = 1
            t -= int(back[d, t])
    return ends

def f1(ends, lab, level):
    pred = ends[:, :-1] != 0
    truth = (lab[:, :-1] & FL[level]) != 0
    tp = np.sum(pred & truth); fp = np.sum(pred & ~truth); fn = np.sum(~pred & truth)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return P, R, 2 * P * R / max(1e-9, P + R)

# ---- unigram lexicon with a copy-previous-unit transition:
# P(w | prev) = (1 - r) p(w) + r [w == prev]. State: length of the last segment.
NEG = -1e30

def _toks_eq(lp, ids, D, n, L):
    # prefix-length indexing: tokp[l][:, p] = log p(b[p-l:p]) (p = 1..n), eqp[l][:, p] = b[p-l:p] == b[p-2l:p-l]
    tokp, eqp = [], []
    for l in range(1, L + 1):
        x = ids[l - 1]
        t = np.full((D, n + 1), NEG); t[:, 1:] = np.where(x >= 0, lp[np.maximum(x, 0)], NEG)
        e = np.zeros((D, n + 1), bool)
        if 2 * l <= n:
            e[:, 2 * l:] = (x[:, 2 * l - 1:] >= 0) & (x[:, 2 * l - 1:] == x[:, l - 1:n - l])
        tokp.append(t); eqp.append(e)
    return tokp, eqp

def fb_rep(lp, logr, ids, D, n, L):
    l1r = np.log1p(-np.exp(logr))
    tokp, eqp = _toks_eq(lp, ids, D, n, L)
    al = np.full((L, D, n + 1), NEG)
    A = np.full((D, n + 1), NEG); A[:, 0] = 0.0
    for p in range(1, n + 1):
        for l in range(1, min(L, p) + 1):
            u = l1r + tokp[l - 1][:, p] + A[:, p - l]
            c = np.where(eqp[l - 1][:, p], logr + al[l - 1, :, p - l], NEG)
            al[l - 1, :, p] = np.logaddexp(u, c)
        A[:, p] = logsumexp(al[:, :, p], axis=0)
    logZ = A[:, n]
    be = np.full((L, D, n + 1), NEG); be[:, :, n] = 0.0
    for p in range(n - 1, -1, -1):
        Bu = logsumexp(np.stack([tokp[l2 - 1][:, p + l2] + be[l2 - 1, :, p + l2] for l2 in range(1, min(L, n - p) + 1)]), axis=0)
        for l in range(1, L + 1):
            c = np.where(eqp[l - 1][:, p + l], logr + be[l - 1, :, p + l], NEG) if p + l <= n else np.full(D, NEG)
            be[l - 1, :, p] = np.logaddexp(l1r + Bu, c)
    counts = np.zeros(len(lp)); ecopy = 0.0; euni = 0.0
    for l in range(1, L + 1):
        x = ids[l - 1]
        pu = np.full((D, n + 1), NEG); pc = np.full((D, n + 1), NEG)
        pu[:, l:] = l1r + tokp[l - 1][:, l:] + A[:, :n + 1 - l] + be[l - 1, :, l:]
        pc[:, l:] = np.where(eqp[l - 1][:, l:], logr + al[l - 1, :, :n + 1 - l] + be[l - 1, :, l:], NEG)
        qu = np.exp(pu[:, 1:] - logZ[:, None]); qc = np.exp(pc[:, 1:] - logZ[:, None])
        m = x >= 0
        counts += np.bincount(x[m], weights=qu[m], minlength=len(lp))
        euni += qu.sum(); ecopy += qc.sum()
    return logZ, counts, ecopy / (ecopy + euni)

def viterbi_rep(lp, logr, ids, D, n, L):
    l1r = np.log1p(-np.exp(logr))
    tokp, eqp = _toks_eq(lp, ids, D, n, L)
    dl = np.full((L, D, n + 1), NEG)
    br = np.zeros((L, D, n + 1), np.int8)
    Dm = np.full((D, n + 1), NEG); Dm[:, 0] = 0.0
    Da = np.zeros((D, n + 1), np.int8)
    for p in range(1, n + 1):
        for l in range(1, min(L, p) + 1):
            u = l1r + tokp[l - 1][:, p] + Dm[:, p - l]
            c = np.where(eqp[l - 1][:, p], logr + dl[l - 1, :, p - l], NEG)
            dl[l - 1, :, p] = np.maximum(u, c)
            br[l - 1, :, p] = c > u
        k = np.argmax(dl[:, :, p], axis=0)
        Dm[:, p] = dl[k, np.arange(D), p]
        Da[:, p] = k + 1
    ends = np.zeros((D, n), np.uint8)
    for d in range(D):
        p = n; l = int(Da[d, n])
        while p > 0:
            ends[d, p - 1] = 1
            nl = l if br[l - 1, d, p] else int(Da[d, p - l])
            p -= l; l = nl
    return ends

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--train-docs", type=int, default=512)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--alpha", type=float, default=1e-4)
    ap.add_argument("--maxlen", type=int, default=8)
    ap.add_argument("--write", default=None)
    ap.add_argument("--repeat", action="store_true", help="copy-previous-unit transition")
    a = ap.parse_args()
    L = a.maxlen
    tr, _ = load(a.data, "train", a.train_docs)
    va, vlab = load(a.data, "val")
    # vocabulary: all substrings seen in the training subset
    trc = codes(tr, L)
    allc = np.concatenate([c[c >= 0] for c in trc])
    vocab, freq = np.unique(allc, return_counts=True)
    print(f"train docs {len(tr)}, vocab {len(vocab)} substrings (len <= {L})", flush=True)
    def index(cs):
        out = []
        for c in cs:
            i = np.searchsorted(vocab, np.maximum(c, 0))
            i = np.minimum(i, len(vocab) - 1)
            ok = (c >= 0) & (vocab[i] == c)
            out.append(np.where(ok, i, -1))
        return out
    tri = index(trc)
    vai = index(codes(va, L))
    # init: proportional to frequency
    lp = np.log(freq / freq.sum())
    D, n = tr.shape
    logr = np.log(0.1)
    for it in range(a.iters):
        if a.repeat:
            logZ, counts, r = fb_rep(lp, logr, tri, D, n, L)
            logr = np.log(min(max(r, 1e-4), 0.9))
        else:
            logZ, counts, _ = forward_backward(lp, tri, D, n, L)
        # VB-EM with a symmetric Dirichlet(alpha): sparse when alpha < 1
        w = digamma(counts + a.alpha) - digamma(counts.sum() + a.alpha * len(lp))
        lp = w - logsumexp(w)
        live = np.sum(counts > 0.5)
        ends = viterbi_rep(lp, logr, vai, *va.shape, L) if a.repeat else viterbi(lp, vai, *va.shape, L)
        if a.repeat: print(f"  copy prob r = {np.exp(logr):.3f}", end="")
        P, R, F = f1(ends, vlab, 2)
        print(f"iter {it+1:2d}: train bits/byte {-logZ.sum()/np.log(2)/tr.size:.4f}, live {live}, "
              f"val motif P {P:.3f} R {R:.3f} F1 {F:.3f}, ends/byte {ends[:, :-1].mean():.3f}", flush=True)
    for lev, name in ((1, "syllable"), (2, "motif"), (3, "regime")):
        P, R, F = f1(ends, vlab, lev)
        print(f"  {name:9s} P {P:.3f} R {R:.3f} F1 {F:.3f}")
    top = np.argsort(-lp)[:30]
    def dec(c):
        s = []
        while c > 0:
            s.append("abcd"[c % 5 - 1]); c //= 5
        return "".join(reversed(s))
    print("top lexicon:", " ".join(f"{dec(vocab[i])}:{np.exp(lp[i]):.3f}" for i in top))
    if a.write:
        # runs/RUN/{train,val}.ends (one u8 per byte) for `train --ends-from RUN`
        out = os.path.join("runs", a.write)
        os.makedirs(out, exist_ok=True)
        ends.tofile(os.path.join(out, "val.ends"))
        b = np.fromfile(os.path.join(a.data, "train.bytes"), dtype=np.uint8)
        allt = b.reshape(-1, T)
        with open(os.path.join(out, "train.ends"), "wb") as f:
            for s in range(0, len(allt), 512):
                chunk = allt[s:s + 512]
                ci = index(codes(chunk, L))
                e = viterbi_rep(lp, logr, ci, *chunk.shape, L) if a.repeat else viterbi(lp, ci, *chunk.shape, L)
                e.tofile(f)
                print(f"  train ends {s + len(chunk)}/{len(allt)} docs", flush=True)
        _, tlab = load(a.data, "train", 512)
        e0 = np.fromfile(os.path.join(out, "train.ends"), dtype=np.uint8)[: 512 * T].reshape(512, T)
        P, R, F = f1(e0, tlab, 2)
        print(f"wrote {out}/{{train,val}}.ends; train (first 512 docs) motif P {P:.3f} R {R:.3f} F1 {F:.3f}")

if __name__ == "__main__":
    main()
