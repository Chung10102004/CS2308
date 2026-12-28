"""Toàn bộ phân tích của báo cáo → results/paper/*.json (bảng và hình chỉ đọc từ đây).

  python scripts/paper_analysis.py                  # mọi phần, chạy song song
  python scripts/paper_analysis.py main domain      # chỉ vài phần
Hệ thống chưa có run được bỏ qua. Không dùng nhãn test để chọn bất kỳ điều gì.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval import paper as P  # noqa: E402
from src.eval.significance import holm  # noqa: E402
from src.kaggle_tasks.common import Pack, doc_text  # noqa: E402
from src.rerank.lambdamart import STOP, TOKEN  # noqa: E402

ALL = P.BIO + P.CTRL


def have(sid, dss):
    return all(P.matrix(d, sid) is not None for d in dss)


def toks(s):
    return [t for t in TOKEN.findall(s.lower()) if t not in STOP]


# ---------------------------------------------------------------- bảng chính
def main():
    out = {"systems": {}, "ceiling": {}, "tie_range": {}}
    for ds in [d for d in ALL if P.run(d, "bm25")]:
        rel, b = P.qrels(ds), P.bm25_rank(ds)
        orc = {q: P.ndcg(v, sorted(b.get(q, {}), key=lambda d: -v.get(d, 0))) for q, v in rel.items()}
        pos = {q: {d for d, r in v.items() if r > 0} for q, v in rel.items()}
        rec = {q: len(pos[q] & set(b.get(q, {}))) / len(pos[q]) for q in rel}
        nr = {q: len(pos[q] & set(b.get(q, {}))) for q in rel}
        out["ceiling"][ds] = {"oracle": 100 * np.mean(list(orc.values())), "recall100": 100 * np.mean(list(rec.values())),
                              "n_q": len(rel), "no_rel_in_pool": sum(v == 0 for v in nr.values()),
                              "rel_per_q": np.mean([len(v) for v in pos.values()]), "rel_in_pool": np.mean(list(nr.values()))}
    for sid, (label, grp, _) in P.SYS.items():
        r = {"label": label, "group": grp, "ds": {}}
        for ds in out["ceiling"]:
            M = P.matrix(ds, sid)
            if M is None:
                continue
            m = M.mean(1) * 100
            jud = [np.mean([np.mean([d in v for d in P.ranked(ds, n, q)[:10]] or [0]) for q, v in P.qrels(ds).items()])
                   for n in P.SYS[sid][2][:1]]
            r["ds"][ds] = {"mean": m.mean(), "sd": m.std(ddof=1) if len(m) > 1 else None, "judged10": 100 * jud[0]}
        for nm, dss in (("out5", P.OUT5), ("bio6", P.BIO), ("old3", P.OLD3), ("neutral", P.NEUTRAL)):
            r[nm] = np.mean([r["ds"][d]["mean"] for d in dss]) if all(d in r["ds"] for d in dss) else None
        out["systems"][sid] = r
    for sid in ("jev", "gpt", "q4b", "medcpt"):       # độ nhạy với cách phá hòa
        for ds in P.OLD3:
            if P.matrix(ds, sid) is not None:
                n = P.SYS[sid][2][0]
                rk = P.bm25_rank(ds)
                worst = {q: P.ndcg(v, sorted(P.run(ds, n).get(q, {}), key=lambda d: (-P.run(ds, n)[q][d], v.get(d, 0)))) for q, v in P.qrels(ds).items()}
                best = {q: P.ndcg(v, sorted(P.run(ds, n).get(q, {}), key=lambda d: (-P.run(ds, n)[q][d], -v.get(d, 0)))) for q, v in P.qrels(ds).items()}
                pyt = {q: P.ndcg(v, sorted(sorted(P.run(ds, n).get(q, {}), reverse=True), key=lambda d: -P.run(ds, n)[q][d])) for q, v in P.qrels(ds).items()}
                out["tie_range"].setdefault(sid, {})[ds] = {"worst": 100 * np.mean(list(worst.values())), "best": 100 * np.mean(list(best.values())),
                                                             "pytrec": 100 * np.mean(list(pyt.values()))}
    P.dump("main", out)


# ---------------------------------------------------------------- đặc trưng truy vấn và hồi quy
def features(ds, pk):
    """Đặc trưng theo truy vấn. q_len, idf, mesh: chỉ từ truy vấn. overlap_pos/neg, n_pos, doc_len: tính TỪ NHÃN, chỉ để mô tả."""
    from src.data.mesh import match
    corpus, qs, rel, b = pk.corpus(ds), pk.queries(ds, "test"), P.qrels(ds), P.bm25_rank(ds)
    df, F = Counter(), {}
    dt = {d: set(toks(doc_text(x))) for d, x in corpus.items()}
    dl = {d: len(TOKEN.findall(doc_text(x).lower())) for d, x in corpus.items()}
    for s in dt.values():
        df.update(s)
    N = len(dt)
    for q, v in rel.items():
        pool = list(b.get(q, {}))
        qt = set(toks(qs[q]))
        pos, neg = [d for d in pool if v.get(d, 0) > 0], [d for d in pool if v.get(d, 0) <= 0]
        if not pos or not neg or not qt:
            continue
        ov = lambda D: float(np.mean([len(qt & dt[d]) / len(qt) for d in D]))
        ms, nt = match(qs[q])
        F[q] = {"q_len": float(np.log1p(len(TOKEN.findall(qs[q].lower())))), "idf": float(np.mean([np.log((N + 1) / (df[t] + 1)) for t in sorted(qt)])),
                "mesh": sum(m[3] for m in ms) / max(nt, 1), "overlap_pos": ov(pos), "overlap_neg": ov(neg), "n_pos": float(np.log1p(len(pos))),
                "doc_len": float(np.log(np.mean([dl[d] for d in pos]) + 1))}
    return F


def regress():
    """Trung bình của từng đặc trưng trên mỗi bộ (bảng đặc điểm ngữ liệu)."""
    pk = Pack()
    F = {ds: features(ds, pk) for ds in P.BIO}
    names = ["q_len", "idf", "mesh", "overlap_pos", "overlap_neg", "n_pos", "doc_len"]
    P.dump("regress", {"n": {d: len(f) for d, f in F.items()}, "describe": {d: {n: float(np.mean([f[n] for f in F[d].values()])) for n in names} for d in P.BIO}})


# ---------------------------------------------------------------- SciFact: loại nhãn và rò rỉ tài liệu train → test
def polarity():
    ev = {}
    for l in open(ROOT / "data/raw/scifact_orig/data/claims_dev.jsonl"):
        r = json.loads(l)
        labs = {x["label"] for v in r["evidence"].values() for x in v}
        ev[str(r["id"])] = "SUPPORT" if labs == {"SUPPORT"} else "CONTRADICT" if labs == {"CONTRADICT"} else "NONE" if not labs else "MIXED"
    rel = P.qrels("scifact")
    qs = sorted(rel)
    tr = defaultdict(set)
    for l in open(ROOT / "data/kaggle_pack/qrels/scifact__train.tsv"):      # đúng phần train mà LSTM/LambdaMART đã học
        q, d, r = l.split("\t")
        if int(r) > 0:
            tr[d].add(q)
    leak = np.array([any(d in tr for d, r in rel[q].items() if r > 0) for q in qs])
    kind = np.array([ev.get(q, "?") for q in qs])
    out = {"scifact_kind_n": dict(Counter(kind.tolist())), "leak_n": int(leak.sum()), "scifact": {}, "leak": {}, "leak_adj": {}}
    bm = P.matrix("scifact", "bm25")
    for s in [s for s in P.SYS if P.matrix("scifact", s) is not None]:
        M = P.matrix("scifact", s)
        out["scifact"][s] = {k: {"mean": 100 * M[:, kind == k].mean(), **P.compare(M[:, kind == k], bm[:, kind == k])} for k in ("SUPPORT", "CONTRADICT", "NONE")}
        out["leak"][s] = {"leak": P.compare(M[:, leak], bm[:, leak]), "clean": P.compare(M[:, ~leak], bm[:, ~leak])}
    # hiệu chỉnh: chênh (trùng − không trùng) của mô hình KHÔNG học trên SciFact là mức nền, không phải rò rỉ
    ref = [s for s in ("medcpt", "bge_base", "bge_large", "bge_m3", "mxbai", "q4b") if P.matrix("scifact", s) is not None]
    R = np.mean([P.matrix("scifact", s).mean(0) for s in ref], 0)
    rng = np.random.default_rng(0)
    for s in ("lstm", "lstm_pool", "lstm_ctrl", "ltr"):
        if P.matrix("scifact", s) is None:
            continue
        d = 100 * (P.matrix("scifact", s).mean(0) - R)
        a, b = d[leak], d[~leak]
        bt = a[rng.integers(0, len(a), (4000, len(a)))].mean(1) - b[rng.integers(0, len(b), (4000, len(b)))].mean(1)
        out["leak_adj"][s] = {"delta": a.mean() - b.mean(), "lo": np.percentile(bt, 2.5), "hi": np.percentile(bt, 97.5)}
    P.dump("polarity", out)


# ---------------------------------------------------------------- cách lấy mẫu của BiLSTM
def lstm():
    pk, out = Pack(), {"overlap": {}, "effect": {}}
    for ds in ("nfcorpus", "scifact"):
        qs, cand, rel, corp = pk.queries(ds, "train"), pk.run(ds, "train"), pk.qrels(ds, "train"), pk.corpus(ds)
        dt = {}
        ov = lambda qt, d: len(qt & dt.setdefault(d, set(toks(doc_text(corp[d]))))) / len(qt)
        acc = defaultdict(list)
        for q, t in qs.items():
            qt = set(toks(t))
            pool = [d for d, _ in cand.get(q, [])]
            if not qt or not pool:
                continue
            P_ = [d for d, r in rel.get(q, {}).items() if r > 0 and d in corp]
            inp = [d for d in P_ if d in set(pool)]
            acc["share_in_pool"].append(len(inp) / max(1, len(P_)))
            for nm, D in (("pos_all", P_), ("pos_pool", inp), ("neg", [d for d in pool if d not in set(P_)])):
                if D:
                    acc[nm].append(np.mean([ov(qt, d) for d in D]))
        out["overlap"][ds] = {k: float(np.mean(v)) for k, v in acc.items()}
    for ds in P.BIO:                                          # đối chứng lstm_ctrl: cách lấy mẫu cũ, cùng số nhóm và cùng tệp vector với lstm_pool
        if P.matrix(ds, "lstm_pool") is not None and P.matrix(ds, "lstm_ctrl") is not None:
            out["effect"][ds] = P.compare(P.matrix(ds, "lstm_pool"), P.matrix(ds, "lstm_ctrl"))
    if out["effect"]:
        out["effect_macro"] = P.compare([P.matrix(d, "lstm_pool") for d in P.BIO], [P.matrix(d, "lstm_ctrl") for d in P.BIO])
        for d, p in zip(out["effect"], holm([x["p"] for x in out["effect"].values()])):
            out["effect"][d]["p_holm"] = p
    # ablation cũ, đủ 3 seed: hai giả thuyết ban đầu (từ ngoài từ vựng; thiếu kênh khớp từ)
    C = {}

    def S(t, ds):
        if (t, ds) not in C:
            pq = [P.per_query(ds, f"{t}_s{i}") for i in range(3)]
            C[t, ds] = np.array([[p[q] for q in sorted(P.qrels(ds))] for p in pq])
        return C[t, ds]
    out["ablation"] = {nm: {**{ds: P.compare(S("bilstm2", ds), S(o, ds)) for ds in P.OLD3},
                            "macro": P.compare([S("bilstm2", d) for d in P.OLD3], [S(o, d) for d in P.OLD3])}
                       for nm, o in (("oov", "bilstm2_nooov"), ("match", "bilstm2_noem"))}
    P.dump("lstm", out)


# ---------------------------------------------------------------- độ tin cậy của nhãn (SciFact-Open) và chi phí
def labels():
    from src.data import scifact_open
    qo, qn = scifact_open.qrels("orig"), scifact_open.qrels("open")
    pos = lambda Q: {q: v for q, v in Q.items() if any(r > 0 for r in v.values())}
    qo, qn = pos(qo), pos(qn)
    both = sorted(set(qo) & set(qn))
    qo, qn = {q: qo[q] for q in both}, {q: qn[q] for q in both}
    out, sys_ = {"n": len(both), "systems": {}}, [s for s in P.SYS if all(P.run("scifact-open", n) for n in P.SYS[s][2])]
    G = {}
    for s in sys_:
        a, b = P.matrix("scifact-open", s, rel=qo), P.matrix("scifact-open", s, rel=qn)
        G[s] = b - a
        out["systems"][s] = {"orig": 100 * a.mean(), "open": 100 * b.mean(), **P.compare(b, a)}
    for s in sys_:
        out["systems"][s]["excess_vs_bm25"] = P.compare(G[s], G["bm25"])
    from scipy.stats import kendalltau
    A, B = ([out["systems"][s][k] for s in sys_] for k in ("orig", "open"))
    out["tau"] = float(kendalltau(A, B)[0])
    P.dump("labels", out)


def cost():
    out = {}
    ok = {(d, q) for d in P.OLD3 for q in P.qrels(d)}                    # chỉ truy vấn test (log của Qwen3-4B lẫn cả dev)
    files = {"crossenc": None, "crossenc_new": None, "qwen3_new": None, "br_a": None, "br_b": None, "br_c": None, "bilstm": None}
    lat = defaultdict(list)
    for t in files:
        for p in (ROOT / "results/kaggle" / t / "out").glob("latency*.jsonl"):
            for l in open(p):
                r = json.loads(l)
                if (r["ds"], str(r["qid"])) in ok and r["n_docs"] >= 90 and "." not in r["variant"].replace(".fix", ""):
                    lat[re.sub(r"_s\d$", "", r["model"])].append(r["ms"])
    for m, v in lat.items():
        out[m] = {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "n": len(v), "usd_1k": float(np.mean(v) / 3.6e6 * 0.35 * 1000)}
    for n in ("gpt_small", "jev"):
        pq = defaultdict(lambda: [0.0, 0.0])
        for ds in P.OLD3:
            full = {q for q, v in P.run(ds, "bm25").items() if len(v) >= 90}
            for l in open(ROOT / f"results/api_logs/{n}__{ds}.jsonl"):
                r = json.loads(l)
                if not r["cache_hit"] and str(r["query_id"]) in full:
                    pq[(ds, r["query_id"])][0] += r["latency_ms"]
                    pq[(ds, r["query_id"])][1] += r["cost_usd"]
        v = np.array(list(pq.values()))
        out[n] = {"p50": float(np.percentile(v[:, 0], 50)), "p95": float(np.percentile(v[:, 0], 95)), "n": len(v), "usd_1k": float(v[:, 1].mean() * 1000)}
    P.dump("cost", out)


PARTS = [main, regress, polarity, lstm, labels, cost]


def _go(name):
    import time
    t = time.time()
    globals()[name]()
    return f"{name} {time.time() - t:.0f}s"


if __name__ == "__main__":
    todo = sys.argv[1:] or [f.__name__ for f in PARTS]
    with ProcessPoolExecutor(min(6, len(todo))) as ex:
        for fut in [ex.submit(_go, n) for n in todo]:
            print(fut.result(), flush=True)
