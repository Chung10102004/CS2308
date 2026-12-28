"""Phân tích trung tâm của báo cáo: MedCPT-CE mạnh/yếu ở đâu, vì sao, và dạy thêm hay gộp mô hình có chữa được không → results/paper/core.json

  python scripts/paper_core.py
Mọi so sánh ghép cặp theo truy vấn (src/eval/paper.compare). Phần nào thiếu run thì để trống, không làm hỏng phần khác.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval import paper as P  # noqa: E402
from src.eval.significance import holm  # noqa: E402

M, F = P.MAIN, P.FIX
RIVALS = ["bm25", "biencoder", "ltr", "lstm_bio", "bert", "biobert", "electra", "bge_base", "bge_large", "bge_m3", "mxbai", "monot5", "q4b_old", "jev", "gpt"]
_v2 = all((P.RUNS / d / "test" / "qwen3_4b_v2.trec").exists() for d in P.BIO)          # đủ 6 bộ với prompt chính thức thì dùng bản mới, không thì bản cũ
P.SYS.setdefault("q4b_old", ("Qwen3-4B", "LLM", ["qwen3_4b_v2" if _v2 else "qwen3_4b"]))


def mat(ds, sid, tag="", sub=None):
    """(seed × truy vấn) cho một hệ thống, có thể đổi đầu vào (tag); sub: chỉ các truy vấn có trong tập này."""
    names = P.SYS[sid][2]
    if P.run(ds, "bm25") is None or any(P.run(ds, n + tag) is None for n in names):
        return None
    qs = [q for q in sorted(P.qrels(ds)) if sub is None or q in sub]
    pq = [P.per_query(ds, n + tag) for n in names]
    return np.array([[p[q] for q in qs] for p in pq])


def changed(ds, variant):
    """Truy vấn thật sự bị đổi bởi biến thể (và có ứng viên)."""
    f = ROOT / f"data/pack2/pack2/queries/{ds}__test__{variant[1:]}.jsonl"
    if variant in (".Q-syn", ".Q-need", ".Q-lead", ".Q-mesh", ".Q-term"):
        from src.kaggle_tasks.common import Pack
        q0 = Pack().queries(ds, "test")
        c = {r["qid"] for r in map(json.loads, open(f)) if r["text"] != q0[r["qid"]]} if f.exists() else set()
    elif variant == ".Q-auto":
        from src.kaggle_tasks.common import Pack, keywordize
        c = {q for q, t in Pack().queries(ds, "test").items() if keywordize(t) != t}
    else:
        c = set(P.qrels(ds))
    return {q for q in c if P.run(ds, "bm25").get(q)}


def versus():
    """MedCPT-CE trừ từng đối thủ, từng bộ; Holm trên mọi ô có số."""
    cells = [(r, d, mat(d, M), mat(d, r)) for r in RIVALS for d in P.BIO + P.CTRL]
    cells = [c for c in cells if c[2] is not None and c[3] is not None]
    res = [P.compare(a, b) for _, _, a, b in cells]
    out = defaultdict(dict)
    ph, n = {}, {}
    for nm, dss in (("old3", P.OLD3), ("new3", [d for d in P.BIO if d not in P.OLD3]), ("ctrl", P.CTRL)):      # ba nhóm Holm: ba bộ đã xem trước / ba bộ thêm sau / đối chứng
        ix = [i for i, c in enumerate(cells) if c[1] in dss]
        ph.update(zip(ix, holm([res[i]["p"] for i in ix])))
        n[nm] = len(ix)
    for i, ((r, d, _, _), x) in enumerate(zip(cells, res)):
        out[r][d] = {**x, "p_holm": ph.get(i)}
    macro = {}
    for r in RIVALS:
        for nm, dss in (("bio6", P.BIO), ("old3", P.OLD3), ("ctrl3", P.CTRL)):
            A, B = [mat(d, M) for d in dss], [mat(d, r) for d in dss]
            if all(x is not None for x in A + B):
                macro.setdefault(r, {})[nm] = P.compare(A, B)
        if {"bio6", "ctrl3"} <= set(macro.get(r, {})):            # tương tác miền: (MedCPT − r) trên bộ y sinh trừ (MedCPT − r) trên đối chứng
            x, y = macro[r]["bio6"], macro[r]["ctrl3"]
            sx, sy = ((z["hi"] - z["lo"]) / 3.92 for z in (x, y))
            d, se = x["delta"] - y["delta"], (sx ** 2 + sy ** 2) ** .5
            macro[r]["interaction"] = {"delta": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se, "p": float(2 * norm.sf(abs(d) / se))}
    return {"cells": out, "n_tests": n, "macro": macro}


def inputs():
    """Đổi dạng truy vấn: mỗi mô hình so với chính nó, rồi so MỨC ĐỔI giữa MedCPT-CE và mô hình tổng quát."""
    out = {}
    for tag in (".Q-kw", ".Q-qn", ".Q-auto", ".Q-syn", ".M1"):
        for ds in P.BIO:
            sub = changed(ds, tag)
            row = {}
            for s in (M, "bert", "biobert", "electra", "bge_m3", "bge_base", "mxbai", F, "biokw", "finq"):
                a, b = mat(ds, s, tag, sub), mat(ds, s, "", sub)
                if a is not None and b is not None and a.size:
                    row[s] = {"base": 100 * b.mean(), **P.compare(a, b, paired=True)}
                    m0, m1 = mat(ds, M, "", sub), mat(ds, M, tag, sub)
                    if s != M and m1 is not None and m0.shape == m1.shape:
                        row[s]["main_minus_this"] = P.compare(m1 - m0, a - b)          # hiệu của hiệu
                        row[s]["gap_before"], row[s]["gap_after"] = P.compare(m0, b), P.compare(m1, a)
            if row:
                out.setdefault(tag, {})[ds] = {"n": len(sub), "sys": row}
    keys = [(t, d, s) for t in out for d in out[t] for s in out[t][d]["sys"]]          # Holm trên mọi mức đổi đã thử, và riêng trên mọi hiệu của hiệu
    for (t, d, s), p in zip(keys, holm([out[t][d]["sys"][s]["p"] for t, d, s in keys])):
        out[t][d]["sys"][s]["p_holm"] = p
    dk = [k for k in keys if "main_minus_this" in out[k[0]][k[1]]["sys"][k[2]]]
    for (t, d, s), p in zip(dk, holm([out[t][d]["sys"][s]["main_minus_this"]["p"] for t, d, s in dk])):
        out[t][d]["sys"][s]["main_minus_this"]["p_holm"] = p
    out["_n"] = {"changes": len(keys), "diffs": len(dk)}
    three = [(t, "trec-covid", "bge_m3") for t in (".Q-kw", ".Q-qn", ".M1") if "trec-covid" in out.get(t, {})]      # ba can thiệp có sẵn từ đầu, đã thử trước khi có phần còn lại
    for (t, d, s), p in zip(three, holm([out[t][d]["sys"][s]["main_minus_this"]["p"] for t, d, s in three])):
        out[t][d]["sys"][s]["main_minus_this"]["p_holm3"] = p
    return out


def _welch(x, y):
    """Hiệu trung bình của hai nhóm truy vấn khác nhau (Welch)."""
    from scipy.stats import ttest_ind
    r = ttest_ind(x, y, equal_var=False); ci = r.confidence_interval()
    return {"delta": 100 * float(x.mean() - y.mean()), "lo": 100 * float(ci.low), "hi": 100 * float(ci.high), "p": float(r.pvalue)}


def nist_names():
    """Từ khóa của NIST vừa chọn lại từ, vừa đổi cách gọi bệnh ở nhiều chủ đề: tách hai nhóm chủ đề đó, và so với bản sinh bằng luật (bỏ từ chức năng + đổi tên)."""
    from src.kaggle_tasks.common import Pack
    ds, new = "trec-covid", re.compile(r"covid|sars.?cov.?2|ncov", re.I)
    pk = Pack()
    q0, kw = pk.queries(ds, "test"), pk.queries(ds, "test", "Q-kw")
    ren = {q for q in P.qrels(ds) if new.search(q0[q]) and not new.search(kw[q])}
    grp = {"renamed": ren, "kept": set(P.qrels(ds)) - ren}
    d = lambda s, tag, sub=None: mat(ds, s, tag, sub) - mat(ds, s, "", sub)
    return {"n": {g: len(v) for g, v in grp.items()}, "did": {s: {g: P.compare(d(M, ".Q-kw", v), d(s, ".Q-kw", v)) for g, v in grp.items()} for s in ("bert", "bge_m3", "mxbai")},
            "between": {s: _welch(d(M, ".Q-kw", ren).mean(0) - d(s, ".Q-kw", ren).mean(0), d(M, ".Q-kw", grp["kept"]).mean(0) - d(s, ".Q-kw", grp["kept"]).mean(0)) for s in ("bert", "bge_m3", "mxbai")},
            "rule": {s: P.compare(d(M, ".Q-autocov"), d(s, ".Q-autocov")) for s in ("bert", "bge_m3", "mxbai")}}


STEPS = [("pretrain", "ms_pub", "ms_bert"), ("ranking", M, "ms_pub"), ("total", M, "ms_bert")]


def decompose():
    """BERT + MS MARCO → PubMedBERT + MS MARCO (cùng công thức huấn luyện, chỉ khác tiền huấn luyện) → MedCPT-CE (thay dữ liệu xếp hạng bằng log PubMed)."""
    out = {}
    for nm, a, b in STEPS:
        ds = {d: P.compare(x, y) for d in P.BIO + P.CTRL if (x := mat(d, a)) is not None and (y := mat(d, b)) is not None}
        if ds:
            out[nm] = {"ds": ds}
            for g, dss in (("bio6", P.BIO), ("ctrl3", P.CTRL)):
                if all(d in ds for d in dss):
                    out[nm][g] = P.compare([mat(d, a) for d in dss], [mat(d, b) for d in dss])
    k = [(nm, d) for nm in out for d in out[nm]["ds"]]          # Holm trên mọi ô của bảng
    for (nm, d), p in zip(k, holm([out[nm]["ds"][d]["p"] for nm, d in k])):
        out[nm]["ds"][d]["p_holm"] = p
    out["mean"] = {s: {g: 100 * float(np.mean([mat(d, s).mean() for d in dss])) for g, dss in (("bio6", P.BIO), ("ctrl3", P.CTRL))}
                   for s in ("ms_bert", "ms_pub", M, "bert") if all(mat(d, s) is not None for d in P.BIO + P.CTRL)}
    out["seeds"] = {s: {g: [100 * float(x) for x in np.mean([mat(d, s).mean(1) for d in dss], 0)] for g, dss in (("bio6", P.BIO), ("ctrl3", P.CTRL))}
                    for s in ("ms_bert", "ms_pub") if s in out["mean"]}
    return out


def chain():
    """Hai bước của RQ2 nhìn từ TREC-COVID, SciFact và hai trung bình: dấu hiệu nào của MedCPT-CE xuất hiện ở khâu dạy xếp hạng, dấu hiệu nào ở tiền huấn luyện? (thêm sau, chưa hiệu chỉnh)"""
    if mat("trec-covid", "ms_pub") is None or mat("trec-covid", "ms_bert") is None:
        return None
    ds, R, three = "trec-covid", P.qrels("trec-covid"), ("ms_bert", "ms_pub", M)
    cnt = defaultdict(int)
    for q in R:
        for d in P.run(ds, "bm25").get(q, {}):
            cnt[d] += 1
    top = lambda s, ok: np.array([[np.mean([ok(q, d) for d in P.ranked(ds, n, q)[:10]]) for q in sorted(R)] for n in P.SYS[s][2]])
    out = {}
    for nm, ok in (("full", lambda q, d: R[q].get(d) == 2), ("partial", lambda q, d: R[q].get(d) == 1), ("broad", lambda q, d: cnt[d] > 1)):
        v = {s: top(s, ok) for s in three}
        out[nm] = {"share": {s: 100 * float(x.mean()) for s, x in v.items()}, "pretrain": P.compare(v["ms_pub"], v["ms_bert"]), "ranking": P.compare(v[M], v["ms_pub"])}
    out["near_top"] = {s: float(np.mean([np.median([_band(ds, n, q)[1] for q in R]) for n in P.SYS[s][2]])) for s in three}
    kw = {s: mat(ds, s, ".Q-kw") - mat(ds, s) for s in three}
    out["nist"] = {"change": {s: P.compare(mat(ds, s, ".Q-kw"), mat(ds, s)) for s in three}, "ranking": P.compare(kw[M], kw["ms_pub"]), "pretrain": P.compare(kw["ms_pub"], kw["ms_bert"])}
    ev = {str(r["id"]): bool(r["evidence"]) for r in map(json.loads, open(ROOT / "data/raw/scifact_orig/data/claims_dev.jsonl"))}
    out["scifact"] = {g: {k: P.compare(mat("scifact", a, "", sub), mat("scifact", b, "", sub)) for k, a, b in (("pretrain", "ms_pub", "ms_bert"), ("ranking", M, "ms_pub"))}
                      for g, sub in (("evidence", {q for q, e in ev.items() if e}), ("none", {q for q, e in ev.items() if not e}))}
    two = lambda dss: P.compare([2 * mat(d, "ms_pub") - mat(d, M) for d in dss], [mat(d, "ms_bert") for d in dss])      # bước 1 trừ bước 2; giữ ba seed để tính cả dao động seed
    out["step1_minus_step2"] = {"bio6": two(P.BIO), "bio5": two([d for d in P.BIO if d != ds])}
    top = ["ohsumed", "trec-ct", "scifact"]                      # ba bộ MedCPT-CE đứng đầu nhóm (chọn sau khi thấy kết quả)
    out["top3"] = {k: P.compare([mat(d, a) for d in top], [mat(d, b) for d in top]) for k, a, b in (("pretrain", "ms_pub", "ms_bert"), ("ranking", M, "ms_pub"))}
    out["leave_one"] = {d0: {k: P.compare([mat(d, a) for d in P.BIO if d != d0], [mat(d, b) for d in P.BIO if d != d0]) for k, a, b in (("pretrain", "ms_pub", "ms_bert"), ("ranking", M, "ms_pub"))} for d0 in P.BIO}      # bỏ lần lượt từng bộ
    out["covid_ms_pub"] = 100 * float(mat(ds, "ms_pub").mean())
    grp = {"bio6": P.BIO, "ctrl3": P.CTRL, "bio5": [d for d in P.BIO if d != ds], "covid": [ds]}
    out["vs"] = {f"{a}|{b}": {g: P.compare([mat(d, a) for d in dss], [mat(d, b) for d in dss]) for g, dss in grp.items()} for a, b in (("ms_pub", "bge_m3"), ("ms_pub", "ms_bert"), (M, "ms_pub"), ("ms_bert", "bert"))}
    return out


def chain_full():
    """Phép kiểm độ vững: lặp lại bước 1 với bản PubMedBERT học cả toàn văn (cùng bộ từ vựng với MedCPT-CE), một seed. Dự đoán ghi trước: report/paper/predictions.md.
    Một seed không cho biết dao động do huấn luyện, nên mọi KTC và p ở đây cộng thêm phương sai giữa ba seed của bản học tóm tắt (cùng quy trình), bậc tự do 2."""
    ds = [d for d in P.BIO + P.CTRL if mat(d, "ms_full") is not None]
    if not ds:
        return None
    out = {"mean": {d: 100 * float(mat(d, "ms_full").mean()) for d in ds}}
    sv = lambda dss, c=1: [(c * float((100 * np.mean([mat(d, "ms_pub").mean(1) for d in dss], 0)).var(ddof=1)), 2)]
    for nm, a, b in (("minus_pub", "ms_full", "ms_pub"), ("main_minus", M, "ms_full"), ("minus_bert", "ms_full", "ms_bert")):
        out[nm] = {d: P.compare(mat(d, a), mat(d, b), extra=sv([d])) for d in ds}
        for g, dss in (("bio6", P.BIO), ("ctrl3", P.CTRL), ("bio5", [d for d in P.BIO if d != "trec-covid"]), ("top3", ["ohsumed", "trec-ct", "scifact"])):
            if all(d in ds for d in dss):
                out[nm][g] = P.compare([mat(d, a) for d in dss], [mat(d, b) for d in dss], extra=sv(dss))
                out["mean"][g] = 100 * float(np.mean([mat(d, "ms_full").mean() for d in dss]))
        for d, p in zip(ds, holm([out[nm][d]["p"] for d in ds])):
            out[nm][d]["p_holm"] = p
    out["step1_minus_step2"] = {g: P.compare([2 * mat(d, "ms_full") - mat(d, M) for d in dss], [mat(d, "ms_bert") for d in dss], extra=sv(dss, 4)) for g, dss in (("bio6", P.BIO), ("bio5", [d for d in P.BIO if d != "trec-covid"]))}
    return out


def reversal():
    """BioBERT + MS MARCO xếp NGƯỢC trên một số bộ: tỷ lệ truy vấn có thứ tự ngược chiều với BERT + MS MARCO, và điểm của một thứ tự ngẫu nhiên."""
    from scipy.stats import spearmanr
    out = {}
    for ds in P.BIO + P.CTRL:
        rel, cand, ref, rng = P.qrels(ds), P.run(ds, "bm25"), P.run(ds, P.SYS["bert"][2][0]), np.random.default_rng(0)
        rnd = [np.mean([P.ndcg(rel[q], list(rng.permutation(sorted(cand[q])))) for _ in range(50)]) if cand.get(q) else 0.0 for q in sorted(rel)]
        out[ds] = {"random": 100 * float(np.mean(rnd))}
        for s in ("biobert", "biobert_cased", "electra"):
            r = P.run(ds, P.SYS[s][2][0])
            if r is None or ref is None:
                continue
            rho = [spearmanr([r[q][d] for d in r[q]], [ref[q][d] for d in r[q]])[0] for q in sorted(rel) if q in r and len(r[q]) >= 20]
            rho = [x for x in rho if x == x]
            out[ds][s] = {"ndcg": 100 * float(mat(ds, s).mean()), "reversed": 100 * float(np.mean([x < 0 for x in rho])), "rho": float(np.mean(rho)), "n": len(rho)}
        if (x := mat(ds, "biobert_cased")) is not None:
            out[ds]["cased_minus_default"] = P.compare(x, mat(ds, "biobert"))
    k = [d for d in out if "cased_minus_default" in out[d]]
    for d, p in zip(k, holm([out[d]["cased_minus_default"]["p"] for d in k])):
        out[d]["cased_minus_default"]["p_holm"] = p
    return out


def h2_robust():
    """Độ vững của kết quả từ khóa NIST trên TREC-COVID (MedCPT-CE so với bge-reranker-v2-m3) và bằng chứng trái chiều ở NFCorpus."""
    import re

    from scipy.stats import wilcoxon

    from src.kaggle_tasks.common import FUNCTION_WORDS, Pack, rename_covid
    ds, r, tag, out = "trec-covid", "bge_m3", ".Q-kw", {}
    qs, rel, pk = sorted(P.qrels(ds)), P.qrels(ds), Pack()
    names = {s: P.SYS[s][2][0] for s in (M, r, "bert", "biobert")}

    def quad(depth=None, condensed=False, sub=None, r=r):
        g = []
        for s, t in ((M, ""), (M, tag), (r, ""), (r, tag)):
            pq = {}
            for q in qs:
                d = P.ranked(ds, names[s] + t, q)
                if depth:
                    b = P.bm25_rank(ds)[q]
                    d = [x for x in d if b[x] < depth] + sorted((x for x in d if b[x] >= depth), key=b.get)
                pq[q] = P.ndcg(rel[q], [x for x in d if x in rel[q]] if condensed else d)
            g.append(np.array([[pq[q] for q in qs if sub is None or q in sub]]))
        m0, m1, r0, r1 = g
        return {"main_change": P.compare(m1, m0, paired=True), "rival_change": P.compare(r1, r0, paired=True), "did": P.compare(m1 - m0, r1 - r0),
                "gap_before": P.compare(m0, r0), "gap_after": P.compare(m1, r1)}, (m1 - m0 - r1 + r0)[0]
    out["all"], d = quad()
    out["median_did"], out["wilcoxon_p"] = 100 * float(np.median(d)), float(wilcoxon(d).pvalue)
    top = [qs[i] for i in np.argsort(-d)[:2]]
    out["top2"], out["drop_top2"] = top, quad(sub=set(qs) - set(top))[0]
    out["condensed"] = quad(condensed=True)[0]
    for k in (30, 50):
        out[f"depth{k}"] = quad(depth=k)[0]
    for s in ("bert", "biobert"):                               # cùng các phép kiểm độ vững, so với mô hình cùng kiến trúc
        a, x = quad(r=s)
        two = {qs[i] for i in np.argsort(-x)[:2]}
        out["vs_" + s] = {"all": a, "wilcoxon_p": float(wilcoxon(x).pvalue), "drop_top2": quad(sub=set(qs) - two, r=s)[0], "condensed": quad(condensed=True, r=s)[0], "depth50": quad(depth=50, r=s)[0], "depth30": quad(depth=30, r=s)[0]}
    q, kw = pk.queries(ds, "test"), pk.queries(ds, "test", "Q-kw")
    ren = {i for i in qs if rename_covid(q[i]) != q[i] and not re.search(r"covid|sars[- ]?cov[- ]?2|2019-ncov", kw[i], re.I)}
    out["renamed"], out["kept"], out["n_renamed"] = quad(sub=ren)[0], quad(sub=set(qs) - ren)[0], len(ren)
    jud = lambda n: 100 * float(np.mean([np.mean([x in rel[i] for x in P.ranked(ds, n, i)[:10]]) for i in qs]))
    out["judged10"] = {"main": jud(names[M]), "main_kw": jud(names[M] + tag), "rival": jud(names[r])}
    nq = pk.queries("nfcorpus", "test")
    isq = {i for i, t in nq.items() if ("?" in t or t.lower().split()[0] in FUNCTION_WORDS) and P.run("nfcorpus", "bm25").get(i)}
    out["nfc_questions"] = {"n": len(isq), **{s: P.compare(mat("nfcorpus", M, "", isq), mat("nfcorpus", s, "", isq)) for s in ("bge_base", "bge_large", "bge_m3", "mxbai")}}
    return out


def h1_pairs():
    """H1 có đặc thù y sinh không? Cùng phép phân tầng cho các cặp KHÔNG có MedCPT, và tương quan riêng phần khi giữ cố định độ khó."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from paper_analysis import features
    from scipy.stats import rankdata, spearmanr

    from src.kaggle_tasks.common import Pack
    ds, out = "scifact", []
    f = features(ds, Pack())
    qs, ids = sorted(P.qrels(ds)), sorted(f)
    v = np.array([f[q]["overlap_pos"] for q in ids])
    rng = np.random.default_rng(0)
    for a, b in ((M, "bge_m3"), (M, "bge_base"), (M, "mxbai"), (M, "gpt"), (M, "q4b_old"), ("gpt", "bge_m3"), ("jev", "bge_m3"), ("q4b_old", "bge_m3"), (M, "bert"), (M, "biobert"), ("biobert", "bert")):
        A, B = mat(ds, a), mat(ds, b)
        if A is None or B is None:
            continue
        x, y = (100 * np.array([dict(zip(qs, m.mean(0)))[q] for q in ids]) for m in (A, B))
        d, mean = x - y, (x + y) / 2
        rho, p = spearmanr(v, d)

        def partial(i):
            r = [rankdata(z[i]) for z in (v, d, mean)]
            c = np.corrcoef(r)
            return (c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2))
        bt = [partial(rng.integers(0, len(v), len(v))) for _ in range(500)]
        lo, hi = v <= np.quantile(v, 1 / 3), v >= np.quantile(v, 2 / 3)
        out.append({"a": a, "b": b, "low": d[lo].mean(), "high": d[hi].mean(), "rho": rho, "p": p, "partial": partial(np.arange(len(v))),
                    "plo": np.percentile(bt, 2.5), "phi": np.percentile(bt, 97.5), "n": len(v)})
    for r, p in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = p
    return out


def claims():
    """SciFact theo loại mệnh đề: MedCPT-CE trừ từng đối thủ (không chỉ trừ BM25)."""
    ev = {}
    for l in open(ROOT / "data/raw/scifact_orig/data/claims_dev.jsonl"):
        r = json.loads(l)
        labs = {x["label"] for v in r["evidence"].values() for x in v}
        ev[str(r["id"])] = "NONE" if not labs else next(iter(labs)) if len(labs) == 1 else "MIXED"
    out = {}
    for r in ["bm25"] + RIVALS[4:]:
        for g, keep in (("EVIDENCE", ("SUPPORT", "CONTRADICT", "MIXED")), ("SUPPORT", ("SUPPORT",)), ("CONTRADICT", ("CONTRADICT",)), ("NONE", ("NONE",))):
            sub = {q for q, k in ev.items() if k in keep}
            a, b = mat("scifact", M, "", sub), mat("scifact", r, "", sub)
            if a is not None and b is not None:
                out.setdefault(r, {})[g] = {**P.compare(a, b), "n": a.shape[1]}
    keys = [(r, g) for r in out if r != "bm25" for g in ("EVIDENCE", "NONE")]
    for (r, g), p in zip(keys, holm([out[r][g]["p"] for r, g in keys])):
        out[r][g]["p_holm"] = p
    return out


def form2x2():
    """TREC-COVID, 2×2: dạng câu {câu hỏi, từ khóa rút bằng luật} × tên gọi {COVID-19, coronavirus}; cộng bản từ khóa do NIST viết."""
    ds, out = "trec-covid", {}
    for s in (M, "bert", "biobert", "electra", "bge_base", "bge_m3", "mxbai"):
        c = {k: mat(ds, s, t) for k, t in (("q_covid", ""), ("kw_covid", ".Q-auto"), ("q_corona", ".Q-cov"), ("kw_corona", ".Q-autocov"), ("nist", ".Q-kw"))}
        r = {"mean": {k: 100 * v.mean() for k, v in c.items() if v is not None}}
        if all(c[k] is not None for k in ("q_covid", "kw_covid", "q_corona", "kw_corona")):
            half = lambda *x: sum(x) / len(x)
            r["form"] = P.compare(half(c["kw_covid"], c["kw_corona"]), half(c["q_covid"], c["q_corona"]), paired=True)      # tác động chính của dạng câu
            r["name"] = P.compare(half(c["q_corona"], c["kw_corona"]), half(c["q_covid"], c["kw_covid"]), paired=True)      # tác động chính của tên gọi
            r["inter"] = P.compare(c["kw_corona"] - c["kw_covid"], c["q_corona"] - c["q_covid"], paired=True)
        if c["nist"] is not None and c["q_covid"] is not None:
            r["nist"] = P.compare(c["nist"], c["q_covid"], paired=True)
        if r["mean"]:
            out[s] = r
    for s in out:                                           # MedCPT-CE hưởng lợi nhiều hơn đối thủ?
        if s != M and "form" in out[s] and "form" in out.get(M, {}):
            g = lambda x, a, b: sum(mat(ds, x, t) for t in a) / len(a) - sum(mat(ds, x, t) for t in b) / len(b)
            out[s]["main_minus_this_form"] = P.compare(g(M, (".Q-auto", ".Q-autocov"), ("", ".Q-cov")), g(s, (".Q-auto", ".Q-autocov"), ("", ".Q-cov")))
            out[s]["main_minus_this_name"] = P.compare(g(M, (".Q-cov", ".Q-autocov"), ("", ".Q-auto")), g(s, (".Q-cov", ".Q-autocov"), ("", ".Q-auto")))
    k = [(x, e) for x in out if x != "electra" for e in ("form", "name") if e in out[x]]
    for (x, e), p in zip(k, holm([out[x][e]["p"] for x, e in k])):
        out[x][e]["p_holm"] = p
    k = [(x, e) for x in out if x != "electra" for e in ("main_minus_this_form", "main_minus_this_name") if e in out[x]]
    for (x, e), p in zip(k, holm([out[x][e]["p"] for x, e in k])):
        out[x][e]["p_holm"] = p
    out["_n"] = {"diff": len(k)}
    if mat(ds, M, ".Q-cov") is not None:
        out["gap_renamed"] = P.compare(mat(ds, M, ".Q-cov"), mat(ds, "bge_m3", ".Q-cov"))
        out["gap_autocov"] = P.compare(mat(ds, M, ".Q-autocov"), mat(ds, "bge_m3", ".Q-autocov"))
        out["nist_minus_autocov"] = P.compare(mat(ds, M, ".Q-kw"), mat(ds, M, ".Q-autocov"), paired=True)
    return out


def fix():
    """Ba nhánh dạy thêm so với MedCPT gốc và so với nhau, trên các bộ chưa học."""
    out = {}
    for a, b in ((F, M), ("biokw", M), ("finq", M), (F, "biokw"), (F, "finq")):
        ds = {d: P.compare(x, y) for d in P.BIO + P.CTRL if (x := mat(d, a)) is not None and (y := mat(d, b)) is not None}
        if ds:
            out[f"{a}|{b}"] = {"ds": ds}
            if all(d in ds for d in P.OUT5):
                out[f"{a}|{b}"]["out5"] = P.compare([mat(d, a) for d in P.OUT5], [mat(d, b) for d in P.OUT5])
    for k in out:                                            # tiêu chí chính, chốt trước khi có kết quả: hai bộ có truy vấn dạng câu hỏi chưa học
        a, b = k.split("|")
        if all(mat(d, x) is not None for d in ("trec-covid", "ohsumed") for x in (a, b)):
            out[k]["questions"] = P.compare([mat(d, a) for d in ("trec-covid", "ohsumed")], [mat(d, b) for d in ("trec-covid", "ohsumed")])
    ps = [k for k in (f"{F}|{M}", f"{F}|biokw", f"{F}|finq") if "questions" in out.get(k, {})]
    for k, p in zip(ps, holm([out[k]["questions"]["p"] for k in ps])):
        out[k]["questions"]["p_holm"] = p
    k = [(a, d) for a in out if a.endswith("|" + M) for d in out[a]["ds"]]          # Holm trên mọi ô "nhánh − MedCPT gốc"
    for (a, d), p in zip(k, holm([out[a]["ds"][d]["p"] for a, d in k])):
        out[a]["ds"][d]["p_holm"] = p
    for a in out:
        out[a]["ctrl"] = P.compare([mat(d, a.split("|")[0]) for d in ("nq", "scidocs")], [mat(d, a.split("|")[1]) for d in ("nq", "scidocs")])
    return out


def fix_judged():
    """Tinh chỉnh so với bản gốc khi bỏ mọi bài chưa được chấm (chỉ hai bộ có ghi bài đã chấm là không liên quan), và tỷ lệ bài đã chấm trong mười bài đầu."""
    arms, out = ("bioq", "biokw", "finq", "finnear", "finfar", "finrand", "nfcite"), {}
    for ds in ("trec-covid", "trec-ct"):
        R = P.qrels(ds)
        nd = lambda s: np.array([[P.ndcg(R[q], [d for d in P.ranked(ds, n, q) if d in R[q]]) for q in sorted(R)] for n in P.SYS[s][2]])
        share = lambda s: 100 * float(np.mean([np.mean([d in R[q] for d in P.ranked(ds, n, q)[:10]] or [0.0]) for n in P.SYS[s][2] for q in R]))
        have, base = [a for a in arms if all(P.run(ds, n) for n in P.SYS[a][2])], nd(M)
        out[ds] = {"judged10": {s: share(s) for s in (M, *have)}, "vs_main": {a: P.compare(nd(a), base) for a in have}}
        for a, p in zip(have, holm([out[ds]["vs_main"][a]["p"] for a in have])):
            out[ds]["vs_main"][a]["p_holm"] = p
    return out


LABEL_ROWS = [("bert", M, "bert"), ("bge_base", M, "bge_base"), ("bge_m3", M, "bge_m3"), ("mxbai", M, "mxbai"), ("pretrain", "ms_pub", "ms_bert"), ("ranking", M, "ms_pub"), ("ranking_full", M, "ms_full"), ("finq", "finq", M)]


def labelcheck():
    """Độ nhạy với cách xử lý nhãn, áp cho MỌI phép so chính: chuẩn; bỏ bài chưa chấm; bỏ bài chưa chấm và gộp hai mức liên quan.
    Chỉ TREC-COVID và TREC-CT ghi bài đã chấm là không liên quan, nên trung bình sáu bộ chỉ đổi hai bộ này. "ranking_full" chỉ có một seed: cộng phương sai seed của ms_pub."""
    mode = {"std": (False, False), "judged": (True, False), "both": (True, True)}
    two, cache = ("trec-covid", "trec-ct"), {}

    def nd(ds, s, m):
        j, b = mode[m] if ds in two else (False, False)
        if (ds, s, m) not in cache:
            R, g = P.qrels(ds), (lambda r: min(max(r, 0), 1)) if b else (lambda r: max(r, 0))
            cache[ds, s, m] = np.array([[P.ndcg(R[q], [d for d in P.ranked(ds, n, q) if not j or d in R[q]], 10, g) for q in sorted(R)] for n in P.SYS[s][2]])
        return cache[ds, s, m]

    def cmp(dss, a, b, m):
        ex = [(float((100 * np.mean([nd(d, "ms_pub", m).mean(1) for d in dss], 0)).var(ddof=1)), 2)] if "ms_full" in (a, b) else ()
        return P.compare([nd(d, a, m) for d in dss], [nd(d, b, m) for d in dss], extra=ex)
    out = {k: {g: {m: cmp(dss, a, b, m) for m in mode} for g, dss in (("trec-covid", ["trec-covid"]), ("trec-ct", ["trec-ct"]), ("bio6", P.BIO))} for k, a, b in LABEL_ROWS}
    out["step1_minus_step2"] = {m: P.compare([2 * nd(d, "ms_pub", m) - nd(d, M, m) for d in P.BIO], [nd(d, "ms_bert", m) for d in P.BIO]) for m in mode}
    out["judged10"] = {ds: {s: 100 * float(np.mean([np.mean([d in P.qrels(ds)[q] for d in P.ranked(ds, n, q)[:10]] or [0.0]) for n in P.SYS[s][2] for q in P.qrels(ds)])) for s in (M, "bert", "bge_base", "bge_m3", "mxbai", "ms_bert", "ms_pub", "ms_full", "finq")} for ds in two}
    x = {}                                                          # TREC-CT chỉ còn thuật ngữ MeSH, chỉ tính bài đã chấm
    R = P.qrels("trec-ct")
    for s in (M, "bert", "bge_base", "bge_m3", "mxbai"):
        n = P.SYS[s][2][0]
        x[s] = [np.array([[P.ndcg(R[q], [d for d in P.ranked("trec-ct", v, q) if d in R[q]]) for q in sorted(P.run("trec-ct", n + ".Q-term") or {})]]) for v in (n, n + ".Q-term")]
    out["ct_terms"] = {s: {"change": P.compare(b, a, paired=True), "gap": P.compare(x[M][1], b)} for s, (a, b) in x.items()}
    return out


DEPTH_SYS = ("biencoder", "ltr", "lstm_bio", "bert", "biobert", "electra", "bge_base", "bge_large", "bge_m3", "mxbai", "monot5", "q4b_old", "jev", "gpt", "ms_bert", "ms_pub", "finq")


def depth():
    """nDCG@10 khi chỉ xếp lại k ứng viên BM25 đầu (phần sau giữ thứ tự BM25). TREC-COVID: mọi hệ thống của bảng chính, hai mô hình tự huấn luyện và nhánh FiQA; các bộ y sinh khác: chỉ MedCPT-CE."""
    ds, ks = "trec-covid", (20, 30, 50, 100)
    R, b = P.qrels(ds), P.bm25_rank(ds)

    def judged(s, k):                                               # như P.matrix(depth=k) nhưng bỏ bài chưa chấm (bài hạng thấp của BM25 dễ là bài chưa chấm hơn)
        cut = lambda n, q: (lambda d: [x for x in d if b[q].get(x, 999) < k] + sorted((x for x in d if b[q].get(x, 999) >= k), key=b[q].get))(P.ranked(ds, n, q))
        return np.array([[P.ndcg(R[q], [d for d in cut(n, q) if d in R[q]]) for q in sorted(R)] for n in P.SYS[s][2]])
    out = {"others": {d: P.compare(mat(d, M), P.matrix(d, M, depth=30), paired=True) for d in P.BIO if d != ds}, "score": {}}
    for nm, f in (("all", lambda s, k: P.matrix(ds, s, depth=k)), ("judged", judged)):
        m = {(s, k): f(s, k) for s in (M, *DEPTH_SYS) for k in (ks if nm == "all" else (30, 100))}
        o = out[nm] = {"deeper": {s: P.compare(m[s, 100], m[s, 30], paired=True) for s in (M, *DEPTH_SYS)}, "did": {s: P.compare(m[M, 100] - m[M, 30], m[s, 100] - m[s, 30]) for s in DEPTH_SYS},
                       "gap30": {s: P.compare(m[M, 30], m[s, 30]) for s in DEPTH_SYS}, "gap100": {s: P.compare(m[M, 100], m[s, 100]) for s in DEPTH_SYS}}
        for s, p in zip(DEPTH_SYS, holm([o["did"][s]["p"] for s in DEPTH_SYS])):
            o["did"][s]["p_holm"] = p
        if nm == "all":
            out["score"] = {s: {str(k): 100 * float(m[s, k].mean()) for k in ks} for s in (M, *DEPTH_SYS)}
    return out


FMT = [(M, "medcpt_ce"), ("bge_base", "bge_base"), ("bge_large", "bge_large"), ("bge_m3", "bge_v2_m3"), ("mxbai", "mxbai_base"), ("monot5", "monot5_base")]


def docfmt():
    """Chỉ nhập abstract thay cho "tiêu đề. abstract" (run .rk, fp32): điểm mỗi mô hình và khoảng cách của MedCPT-CE. Dự đoán ghi trước: report/paper/predictions.md."""
    out = {}
    one = lambda ds, n: P.per_query(ds, n)
    vec = lambda ds, n: (lambda x: np.array([[x[q] for q in sorted(P.qrels(ds))]]))(one(ds, n))
    for ds in ("trec-covid", "scifact", "nfcorpus"):
        if P.run(ds, "medcpt_ce.rk") is None:
            continue
        m0, m1 = mat(ds, M), vec(ds, "medcpt_ce.rk")
        o = out[ds] = {"score": {}, "change": {}, "gap": {}}
        for s, n in FMT:
            a, b = mat(ds, s), vec(ds, n + ".rk")
            o["score"][s] = [100 * float(a.mean()), 100 * float(b.mean())]
            o["change"][s] = P.compare(b, a)
            if s != M:
                o["gap"][s] = {"before": P.compare(m0, a), "after": P.compare(m1, b), "diff": P.compare(m1 - m0, b - a)}
    k = [(d, s) for d in out for s in out[d]["gap"]]
    for w in ("after", "diff"):
        for (d, s), p in zip(k, holm([out[d]["gap"][s][w]["p"] for d, s in k])):
            out[d]["gap"][s][w]["p_holm"] = p
    return out


def strata():
    """MedCPT-CE trừ mô hình tổng quát, theo tam phân vị của đặc trưng truy vấn (không dùng BM25 làm mốc)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from paper_analysis import features
    from scipy.stats import spearmanr

    from src.kaggle_tasks.common import Pack
    pk, out = Pack(), {}
    for ds in P.BIO:
        f = features(ds, pk)
        for r in ("bert", "biobert", "electra", "bge_base", "bge_m3", "mxbai", "q4b_old", "gpt"):
            a, b = mat(ds, M), mat(ds, r)
            if a is None or b is None:
                continue
            d = dict(zip(sorted(P.qrels(ds)), 100 * (a.mean(0) - b.mean(0))))
            ids = sorted(f)
            for n in ("q_len", "idf", "mesh", "overlap_pos", "overlap_neg"):
                v, y = np.array([f[q][n] for q in ids]), np.array([d[q] for q in ids])
                rho, p = spearmanr(v, y)
                lo, hi = v <= np.quantile(v, 1 / 3), v >= np.quantile(v, 2 / 3)
                out.setdefault(r, {}).setdefault(ds, {})[n] = {"rho": rho, "p": p, "low": y[lo].mean(), "high": y[hi].mean(), "n": len(ids)}
    keys = [(r, d, n) for r in out for d in out[r] for n in out[r][d]]
    for (r, d, n), p in zip(keys, holm([out[r][d][n]["p"] for r, d, n in keys])):
        out[r][d][n]["p_holm"] = p
    return out


def _pair_prob(ds, sid, hi, lo, ids=None):
    """(seed × truy vấn) xác suất một bài mức `hi` đứng trên một bài mức `lo` trong danh sách đã xếp lại; chỉ truy vấn có cả hai mức. Bài chưa chấm bị bỏ."""
    R, rows = P.qrels(ds), []
    for n in P.SYS[sid][2]:
        o = {}
        for q in sorted(R):
            rk = {d: i for i, d in enumerate(P.ranked(ds, n, q))}
            x, y = np.array([i for d, i in rk.items() if R[q].get(d) == hi]), np.array([i for d, i in rk.items() if R[q].get(d) == lo])
            if len(x) and len(y):
                o[q] = float((x[:, None] < y[None]).mean())
        ids = ids or sorted(o)
        rows.append([o[q] for q in ids])
    return np.array(rows)


def _both_levels(ds):
    """Truy vấn có đủ ba mức 0, 1, 2 trong danh sách ứng viên."""
    R = P.qrels(ds)
    return [q for q in sorted(R) if {0, 1, 2} <= {R[q].get(d) for d in P.run(ds, "bm25").get(q, {})}]


def grades():
    """MedCPT-CE tách bài mức 2 khỏi mức 1 và bài mức 1 khỏi mức 0 tốt hơn hay kém hơn? Không dùng nDCG chỉ-một-mức vì top-10 có số chỗ cố định."""
    out = {}
    for ds, pairs in (("trec-covid", ((2, 1), (1, 0))), ("ohsumed", ((2, 1),)), ("trec-ct", ((2, 1), (1, 0)))):       # OHSUMED không có nhãn 0
        for hi, lo in pairs:
            m = _pair_prob(ds, M, hi, lo)
            r = {"n": m.shape[1], "main": 100 * float(m.mean()), "vs": {}, "tuned": {}}
            for s in ("bert", "biobert", "bge_base", "bge_m3", "mxbai", "q4b_old", "gpt"):
                if all(P.run(ds, n) is not None for n in P.SYS[s][2]):
                    r["vs"][s] = P.compare(m, _pair_prob(ds, s, hi, lo))
            for s in ("bioq", "biokw", "finq"):
                r["tuned"][s] = P.compare(_pair_prob(ds, s, hi, lo), m)
            out[f"{ds}|{hi}>{lo}"] = r
    k = [(g, s) for g in out for s in out[g]["vs"]]
    for (g, s), p in zip(k, holm([out[g]["vs"][s]["p"] for g, s in k])):
        out[g]["vs"][s]["p_holm"] = p
    k = [(g, s) for g in out for s in out[g]["tuned"]]
    for (g, s), p in zip(k, holm([out[g]["tuned"][s]["p"] for g, s in k])):
        out[g]["tuned"][s]["p_holm"] = p
    out["_n"] = len(k)
    q = _both_levels("trec-covid")
    gap = lambda s: _pair_prob("trec-covid", s, 2, 1, q) - _pair_prob("trec-covid", s, 1, 0, q)
    out["_covid_21_minus_10"] = {s: P.compare(gap(M), gap(s)) for s in ("bge_m3", "mxbai", "bert")}      # so trực tiếp: điểm yếu ở mức 2/1 có lớn hơn ở mức 1/0 không
    return out


def top10():
    """Mười bài đầu gồm những bài mức nào? nDCG@10 chỉ phụ thuộc vào chúng, còn xác suất theo cặp ở grades() tính trên cả 100 ứng viên."""
    out, show = {}, ("bert", "bge_m3", "mxbai", "q4b_old")
    one = {"bin": lambda r: min(max(r, 0), 1), "only2": lambda r: float(r == 2), "only1": lambda r: float(r == 1)}

    def comp(ds, s, g):
        R = P.qrels(ds)
        return np.array([[np.mean([R[q].get(d) == g for d in P.ranked(ds, n, q)[:10]] or [0.0]) for q in sorted(R)] for n in P.SYS[s][2]])

    def nd(ds, s, gain, judged=False):
        R = P.qrels(ds)
        return np.array([[P.ndcg(R[q], [d for d in P.ranked(ds, n, q) if not judged or d in R[q]], 10, gain) for q in sorted(R)] for n in P.SYS[s][2]])
    for ds in ("trec-covid", "trec-ct"):
        r = {"share": {}, "vs": {}, "ndcg": {}}
        for s in (M, "bert", "biobert", "electra", "bge_base", "bge_large", "bge_m3", "mxbai", "monot5", "q4b_old", "gpt", "jev", "bioq", "biokw", "finq", "finnear", "finfar", "finrand", "nfcite"):
            if any(P.run(ds, n) is None for n in P.SYS[s][2]):
                continue
            c = {str(g): comp(ds, s, g) for g in (2, 1, 0, None)}
            r["share"][s] = {g: 100 * float(v.mean()) for g, v in c.items()}
            if s != M:
                r["vs"][s] = {g: P.compare(comp(ds, M, None if g == "None" else int(g)), v) for g, v in c.items()}
        k = [(s, g) for s in show for g in r["vs"][s]]             # Holm: bốn đối thủ in trong bảng × bốn loại bài
        for (s, g), p in zip(k, holm([r["vs"][s][g]["p"] for s, g in k])):
            r["vs"][s][g]["p_holm"] = p
        for nm, g, j in (*((n, g, False) for n, g in one.items()), ("judged", lambda r: max(r, 0), True), ("bin_judged", one["bin"], True)):
            m = nd(ds, M, g, j)
            r["ndcg"][nm] = {"main": 100 * float(m.mean()), "vs": {s: P.compare(m, nd(ds, s, g, j)) for s in show}}
        k = [(n, s) for n in r["ndcg"] for s in show]
        for (n, s), p in zip(k, holm([r["ndcg"][n]["vs"][s]["p"] for n, s in k])):
            r["ndcg"][n]["vs"][s]["p_holm"] = p
        out[ds] = r
    ds = "trec-covid"                                               # bài "rộng": cũng nằm trong BM25 top-100 của ít nhất một chủ đề khác
    R, cnt = P.qrels(ds), defaultdict(int)
    for q in R:
        for d in P.run(ds, "bm25").get(q, {}):
            cnt[d] += 1
    broad = lambda s: np.array([[np.mean([cnt[d] > 1 for d in P.ranked(ds, n, q)[:10]]) for q in sorted(R)] for n in P.SYS[s][2]])
    ids = [s for s in out[ds]["share"] if s != M]
    b = {"pool": 100 * float(np.mean([np.mean([cnt[d] > 1 for d in P.run(ds, "bm25")[q]]) for q in R])), "share": {s: 100 * float(broad(s).mean()) for s in [M] + ids}, "vs": {s: P.compare(broad(M), broad(s)) for s in ids},
         "full": 100 * float(np.mean([cnt[d] > 1 for q in R for d in P.run(ds, "bm25")[q] if R[q].get(d) == 2])), "wrong": {s: 100 * float(np.mean([cnt[d] > 1 for n in P.SYS[s][2] for q in R for d in P.ranked(ds, n, q)[:10] if R[q].get(d, 0) < 1])) for s in [M] + ids}}
    k = [s for s in ids if s not in ("bioq", "biokw", "finq", "finnear", "finfar", "finrand", "nfcite")]
    for s, p in zip(k, holm([b["vs"][s]["p"] for s in k])):
        b["vs"][s]["p_holm"] = p
    by = {}                                                         # tỷ lệ bài rộng trong từng loại bài của top-10
    for s in (M, *show):
        v = defaultdict(list)
        for n in P.SYS[s][2]:
            for q in R:
                for d in P.ranked(ds, n, q)[:10]:
                    v[str(R[q].get(d))].append(cnt[d] > 1)
        by[s] = {g: 100 * float(np.mean(x)) for g, x in v.items()}
    out["broad"] = {**b, "_n": len(k), "by_grade": by}
    out["pair20"] = {s: P.compare(_pair_prob(ds, M, 2, 0), _pair_prob(ds, s, 2, 0)) for s in show}
    return out


def saturation():
    """Dồn điểm sát trần: số ứng viên có điểm trong 5% dải điểm trên cùng của truy vấn (trung vị), và khoảng cách điểm hạng 1–10 so với dải."""
    from scipy.stats import spearmanr

    def stat(ds, n):
        r, k, g = P.run(ds, n), [], []
        for q in P.qrels(ds):
            v = np.sort(np.array(list((r.get(q) or {}).values())))[::-1]
            if len(v) >= 50 and v[0] > v[-1]:
                k.append(int((v > v[0] - .05 * (v[0] - v[-1])).sum()))
                g.append((v[0] - v[9]) / (v[0] - v[-1]))
        return {"near_top": float(np.median(k)), "drop10": 100 * float(np.median(g)), "n": len(k)}
    out = {"ds": {}, "variants": {}}
    for d in P.BIO + P.CTRL:
        for s in (M, "bert", "biobert", "bge_base", "bge_large", "bge_m3", "mxbai", "bioq", "biokw", "finq", "finnear", "finfar", "finrand", "nfcite", "q4b_old"):
            ns = P.SYS[s][2]
            if all(P.run(d, n) is not None for n in ns):
                v = [stat(d, n) for n in ns]
                out["ds"].setdefault(s, {})[d] = {k: float(np.mean([x[k] for x in v])) for k in v[0]}
    for t in ("", ".Q-auto", ".Q-cov", ".Q-autocov", ".Q-kw"):
        for s in (M, "bge_m3"):
            if P.run("trec-covid", P.SYS[s][2][0] + t) is not None:
                out["variants"].setdefault(s, {})[t or "question"] = {**stat("trec-covid", P.SYS[s][2][0] + t), "ndcg": 100 * float(mat("trec-covid", s, t).mean())}
    for r in ("bert", "bge_m3", "mxbai"):                       # 9 bộ: MedCPT-CE càng dồn điểm thì càng thua?
        dss = [d for d in P.BIO + P.CTRL if mat(d, r) is not None]
        x, y = [out["ds"][M][d]["drop10"] for d in dss], [100 * float(mat(d, M).mean() - mat(d, r).mean()) for d in dss]
        rho, p = spearmanr(x, y)
        out.setdefault("across", {})[r] = {"rho": float(rho), "p": float(p), "n": len(dss)}
    ds = "trec-covid"                                           # trong một bộ: chủ đề nào bị dồn điểm nhiều hơn thì thua nhiều hơn?
    r = P.run(ds, P.SYS[M][2][0])
    k = [sum(v > max(r[q].values()) - .05 * np.ptp(list(r[q].values())) for v in r[q].values()) for q in sorted(P.qrels(ds))]
    rho, p = spearmanr(k, mat(ds, M).mean(0) - mat(ds, "bge_m3").mean(0))
    out["within_covid"] = {"rho": float(rho), "p": float(p), "n": len(k)}
    return out


def negatives():
    """Dạy thêm bằng cùng câu hỏi FiQA và cùng bài đúng, bài sai ở hạng BM25 1–50 (gần) hoặc 51–100 (xa). Dự đoán ghi trước ở report/paper/predictions.md."""
    if any(mat(d, s) is None for d in P.BIO for s in ("finnear", "finfar")):
        return None
    out, prs = {}, (("near", "finnear", M), ("far", "finfar", M), ("near_minus_far", "finnear", "finfar"))
    for nm, a, b in prs:
        out[nm] = {"ds": {d: P.compare(mat(d, a), mat(d, b)) for d in P.BIO}, "bio6": P.compare([mat(d, a) for d in P.BIO], [mat(d, b) for d in P.BIO])}
        no = [d for d in P.BIO if d != "trec-covid"]
        out[nm]["bio5"] = P.compare([mat(d, a) for d in no], [mat(d, b) for d in no])
        out[nm]["grade21"] = P.compare(_pair_prob("trec-covid", a, 2, 1), _pair_prob("trec-covid", b, 2, 1))
        for d, p in zip(P.BIO, holm([out[nm]["ds"][d]["p"] for d in P.BIO])):
            out[nm]["ds"][d]["p_holm"] = p
    out["covid_mean"] = {s: 100 * float(mat("trec-covid", s).mean()) for s in (M, "finnear", "finfar", "finq", "bge_m3")}
    return out


def arms():
    """Mọi nhánh tinh chỉnh so với bản gốc, và các cặp nhánh chỉ khác một yếu tố trên TREC-COVID. Dự đoán ghi trước: report/paper/predictions.md."""
    out, ids = {"arms": {}, "pairs": {}}, [s for s in ("bioq", "biokw", "finq", "finnear", "finfar", "finrand", "nfcite") if mat("trec-covid", s) is not None]
    for s in ids:
        ds = {d: P.compare(x, mat(d, M)) for d in P.BIO + P.CTRL if (x := mat(d, s)) is not None}
        out["arms"][s] = {"ds": ds, **({"bio6": P.compare([mat(d, s) for d in P.BIO], [mat(d, M) for d in P.BIO])} if all(d in ds for d in P.BIO) else {}), "covid": 100 * float(mat("trec-covid", s).mean()),
                          "vs_bge": P.compare(mat("trec-covid", s), mat("trec-covid", "bge_m3")), "grade21": P.compare(_pair_prob("trec-covid", s, 2, 1), _pair_prob("trec-covid", M, 2, 1))}
    k = [(s, d) for s in ids for d in out["arms"][s]["ds"]]
    for (s, d), p in zip(k, holm([out["arms"][s]["ds"][d]["p"] for s, d in k])):
        out["arms"][s]["ds"][d]["p_holm"] = p
    out["_n"] = len(k)
    for a, b in (("bioq", "biokw"), ("bioq", "finq"), ("finnear", "finfar"), ("finnear", "finrand"), ("finfar", "finrand"), ("nfcite", "finq")):
        if a in ids and b in ids:
            both = [d for d in P.BIO if mat(d, a) is not None and mat(d, b) is not None]
            out["pairs"][f"{a}|{b}"] = {"covid": P.compare(mat("trec-covid", a), mat("trec-covid", b)), "ds": {d: P.compare(mat(d, a), mat(d, b)) for d in both}, "grade21": P.compare(_pair_prob("trec-covid", a, 2, 1), _pair_prob("trec-covid", b, 2, 1))}
    two = [s for s in ("nfcite", "finrand") if s in ids]        # tiêu chí chính ghi trước của tune_label: hai phép thử trên TREC-COVID
    for s, p in zip(two, holm([out["arms"][s]["ds"]["trec-covid"]["p"] for s in two])):
        out["arms"][s]["p_holm2"] = p
    return out


def clinical():
    """Vì sao MedCPT-CE thắng trên OHSUMED và TREC-CT: rút gọn truy vấn (src/data/mesh.py::parts) và xem khoảng cách với mô hình khác đổi ra sao."""
    out = {}
    term = ".Q-term" if all(P.run(d, P.SYS[s][2][0] + ".Q-term") is not None for d in ("ohsumed", "trec-ct") for s in (M, "bert", "bge_base", "bge_m3", "mxbai")) else ".Q-mesh"
    for ds, tags in (("ohsumed", (".Q-need", term)), ("trec-ct", (".Q-lead", term))):
        for tag in tags:
            if P.run(ds, P.SYS[M][2][0] + tag) is None:
                continue
            sub = changed(ds, tag)
            m0, m1, r = mat(ds, M, "", sub), mat(ds, M, tag, sub), {"n": len(sub), "sys": {}}
            for s in (M, "bert", "bge_base", "bge_m3", "mxbai"):
                a, b = mat(ds, s, "", sub), mat(ds, s, tag, sub)
                if b is None:
                    continue
                r["sys"][s] = {"before": 100 * float(a.mean()), "after": 100 * float(b.mean()), "change": P.compare(b, a, paired=True)}
                if s != M:
                    r["sys"][s] |= {"gap_before": P.compare(m0, a), "gap_after": P.compare(m1, b), "gap_change": P.compare(m1 - m0, b - a)}
            out[ds + tag] = r
    k = [(x, s) for x in out for s in out[x]["sys"] if s != M]
    for (x, s), p in zip(k, holm([out[x]["sys"][s]["gap_change"]["p"] for x, s in k])):
        out[x]["sys"][s]["gap_change"]["p_holm"] = p
    for (x, s), p in zip(k, holm([out[x]["sys"][s]["gap_after"]["p"] for x, s in k])):
        out[x]["sys"][s]["gap_after"]["p_holm"] = p
    out["_n"], out["_term"] = len(k), term
    return out


def precision():
    """Hiện tượng bão hòa có phải do tính ở fp16? So run fp16 với fp32 của cùng mô hình."""
    out = {}
    for s in (M, "bge_m3"):
        for ds, tag in (("trec-covid", ""), ("trec-covid", ".Q-kw"), ("nq", ""), ("fiqa", ""), ("scifact", "")):
            a = P.SYS[s][2][0] + tag
            b = a + ".fp32"
            if P.run(ds, b) is None:
                continue
            near = lambda n: float(np.median([sum(x > max(v.values()) - .05 * np.ptp(list(v.values())) for x in v.values()) for v in P.run(ds, n).values() if len(v) >= 50]))
            out[f"{s}|{ds}{tag}"] = {"fp32_minus_fp16": 100 * float(np.mean([P.per_query(ds, b)[q] - x for q, x in P.per_query(ds, a).items()])), "near16": near(a), "near32": near(b),
                                     "same_top10": 100 * float(np.mean([P.ranked(ds, a, q)[:10] == P.ranked(ds, b, q)[:10] for q in P.run(ds, a)]))}
    return out


def named():
    """TREC-CT: MedCPT-CE có thắng nhờ đoán ra bệnh mà hồ sơ không nêu tên? Đo bằng bệnh MeSH trong mục Conditions của các thử nghiệm đúng."""
    import re

    from scipy.stats import spearmanr

    from src.data import mesh
    from src.kaggle_tasks.common import Pack
    ds, pk = "trec-ct", Pack()
    corp, qs, rel, cand = pk.corpus(ds), pk.queries(ds, "test"), P.qrels(ds), P.run(ds, "bm25")
    tree = mesh.descriptors()[0]
    dis = {h for h, r in tree.items() if any(t.startswith(("C", "F03")) for t in r["tree"]) and not all(t.startswith("C23") for t in r["tree"])}      # bệnh, bỏ mục chỉ là triệu chứng (C23)
    heads = lambda t: {h for _, _, h, _ in mesh.match(t)[0] if h in dis}

    def cond(d):
        m = re.search(r"Conditions: (.*?)\. (?:Gender|Age|Summary)", corp[d]["text"])
        return heads(m[1]) if m else set()
    ids, share = sorted(rel), {}
    for q in ids:
        hs = [h for d in cand.get(q, {}) if rel[q].get(d, 0) > 0 and (h := cond(d))]
        if hs:
            share[q] = float(np.mean([bool(h & heads(qs[q])) for h in hs]))
    v = np.array([share.get(q, np.nan) for q in ids])
    ok = ~np.isnan(v)
    lo, hi = (np.nanquantile(v, x) for x in (1 / 3, 2 / 3))
    out = {"n": int(ok.sum()), "none_named": int((v == 0).sum()), "vs": {}}
    for s in ("bert", "bge_base", "bge_m3", "mxbai"):
        d = 100 * (mat(ds, M).mean(0) - mat(ds, s).mean(0))
        rho, p = spearmanr(v[ok], d[ok])
        out["vs"][s] = {"rho": float(rho), "p": float(p), "low": float(d[ok & (v <= lo)].mean()), "high": float(d[ok & (v >= hi)].mean())}
    return out


def h1_pooled():
    """H1 ngoài SciFact: tương quan mức trùng từ – chênh lệch, gộp năm bộ còn lại (hạng tính trong từng bộ, mỗi bộ nặng như nhau)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from paper_analysis import features
    from scipy.stats import spearmanr

    from src.kaggle_tasks.common import Pack
    pk, rng, out = Pack(), np.random.default_rng(0), {}
    F_ = {d: features(d, pk) for d in P.BIO}
    for r in ("bge_m3", "bert"):
        X = {}
        for d in P.BIO:
            y = dict(zip(sorted(P.qrels(d)), mat(d, M).mean(0) - mat(d, r).mean(0)))
            ids = sorted(F_[d])
            X[d] = np.array([F_[d][q]["overlap_pos"] for q in ids]), np.array([y[q] for q in ids])
        stat = lambda idx: float(np.mean([spearmanr(X[d][0][idx[d]], X[d][1][idx[d]])[0] for d in idx]))
        for nm, dss in (("other5", [d for d in P.BIO if d != "scifact"]), ("scifact", ["scifact"])):
            bt = [stat({d: rng.integers(0, len(X[d][0]), len(X[d][0])) for d in dss}) for _ in range(500)]
            out.setdefault(r, {})[nm] = {"rho": stat({d: np.arange(len(X[d][0])) for d in dss}), "lo": float(np.percentile(bt, 2.5)), "hi": float(np.percentile(bt, 97.5))}
    return out


def rewrites():
    """Hai phép đổi truy vấn bằng luật, gộp qua các bộ: từ khóa (.Q-auto) và thay thuật ngữ bằng đồng nghĩa MeSH (.Q-syn)."""
    out = {}
    for tag, dss in ((".Q-auto", ["bioasq", "trec-covid", "ohsumed", "scifact"]), (".Q-syn", P.BIO)):
        sub = {d: changed(d, tag) for d in dss}
        g = lambda s, t: [mat(d, s, t, sub[d]) for d in dss]
        m0, m1 = g(M, ""), g(M, tag)
        if any(x is None for x in m0 + m1):
            continue
        out[tag] = {"n": {d: len(sub[d]) for d in dss}, "sys": {}}
        for s in (M, "bert", "biobert", "bge_base", "bge_m3", "mxbai"):
            a, b = g(s, ""), g(s, tag)
            if any(x is None for x in a + b):
                continue
            out[tag]["sys"][s] = {"change": P.compare(b, a, paired=True), "per_ds": {d: 100 * float((y - x).mean()) for d, x, y in zip(dss, a, b)}}
            if s != M:
                out[tag]["sys"][s]["main_minus_this"] = P.compare([y - x for x, y in zip(m0, m1)], [y - x for x, y in zip(a, b)])
        ks = [s for s in out[tag]["sys"] if s != M]
        for s, p in zip(ks, holm([out[tag]["sys"][s]["main_minus_this"]["p"] for s in ks])):
            out[tag]["sys"][s]["main_minus_this"]["p_holm"] = p
    return out


BAND = .05          # "sát trần": 5% trên cùng của dải điểm trong một truy vấn (cùng ngưỡng với saturation)


def _band(ds, n, q, width=None):
    """(danh sách xếp hạng, số bài sát trần) của một run cho một truy vấn."""
    r = P.run(ds, n)[q]
    v = np.array(list(r.values()))
    return P.ranked(ds, n, q), int((v > v.max() - (width or BAND) * np.ptp(v)).sum())


def band():
    """Thứ tự bên trong nhóm sát trần của MedCPT-CE có giá trị gì? Giữ nguyên phần còn lại, thay thứ tự trong nhóm bằng BM25, ngẫu nhiên, hoặc bge-v2-m3."""
    rng, out, acc = np.random.default_rng(0), {}, {}
    a, g = P.SYS[M][2][0], P.SYS["bge_m3"][2][0]
    for ds in P.BIO + P.CTRL:
        R, cols, extra = P.qrels(ds), {"own": [], "bm25": [], "random": [], "bge": []}, []
        for q in sorted(R):
            if not P.run(ds, a).get(q):
                for c in cols.values():
                    c.append(0.0)
                continue
            o, k = _band(ds, a, q)
            top, rest, b, gr = o[:k], o[k:], P.bm25_rank(ds)[q], P.run(ds, g)[q]
            extra.append(k)
            cols["own"].append(P.ndcg(R[q], o))
            cols["bm25"].append(P.ndcg(R[q], sorted(top, key=b.get) + rest))
            cols["bge"].append(P.ndcg(R[q], sorted(top, key=lambda d: -gr[d]) + rest))
            cols["random"].append(float(np.mean([P.ndcg(R[q], list(rng.permutation(top)) + rest) for _ in range(50)])) if k > 1 else cols["own"][-1])
        acc[ds] = {c: np.array([v]) for c, v in cols.items()}
        out[ds] = {"mean": {c: 100 * float(v.mean()) for c, v in acc[ds].items()}, "band_mean": float(np.mean(extra)),
                   **{f"{x}-{y}": P.compare(acc[ds][x], acc[ds][y]) for x, y in (("own", "bm25"), ("own", "random"), ("bge", "own"))}}
    ds, R = "trec-covid", P.qrels("trec-covid")
    out["order_value"], gain = {}, {}
    for s in (M, "bert", "biobert", "bge_base", "bge_m3", "mxbai"):          # k = số bài sát trần của MedCPT-CE ở chủ đề đó
        if mat(ds, s) is None:
            continue
        o = {q: (P.ranked(ds, P.SYS[s][2][0], q), _band(ds, a, q)[1]) for q in sorted(R)}
        own = np.array([[P.ndcg(R[q], v) for q, (v, _) in o.items()]])
        bm = np.array([[P.ndcg(R[q], sorted(v[:k], key=P.bm25_rank(ds)[q].get) + v[k:]) for q, (v, k) in o.items()]])
        out["order_value"][s] = P.compare(own, bm)
        gain[s] = own - bm
    out["order_value_minus_main"] = {s: P.compare(v, gain[M]) for s, v in gain.items() if s != M}
    out["width"] = {}
    for w in (.02, .05, .10):                                   # ngưỡng khác của nhóm bão hòa: bge-v2-m3 xếp lại nhóm này
        res = {}
        for d in P.BIO:
            Rd, v, ks = P.qrels(d), [], []
            for q in sorted(Rd):
                if not P.run(d, a).get(q):
                    v.append(0.0)
                    continue
                o, k = _band(d, a, q, w)
                ks.append(k)
                v.append(P.ndcg(Rd[q], sorted(o[:k], key=lambda x: -P.run(d, g)[q][x]) + o[k:]))
            res[d] = (np.array([v]), float(np.mean(ks)))
        o5 = [d for d in P.BIO if d != "trec-covid"]
        out["width"][str(w)] = {"covid": P.compare(res["trec-covid"][0], acc["trec-covid"]["own"]), "bio5": P.compare([res[d][0] for d in o5], [acc[d]["own"] for d in o5]), "k_covid": res["trec-covid"][1], "k_bio6": float(np.mean([x[1] for x in res.values()]))}
    no = [d for d in P.BIO if d != "trec-covid"]
    out["bio5_minus_main"] = P.compare([acc[d]["bge"] for d in no], [acc[d]["own"] for d in no])
    for nm, dss in (("bio6", P.BIO), ("ctrl3", P.CTRL)):
        x = [acc[d]["bge"] for d in dss]
        out[nm] = {"mean": 100 * float(np.mean([v.mean() for v in x])), "minus_main": P.compare(x, [acc[d]["own"] for d in dss]), "minus_bge": P.compare(x, [mat(d, "bge_m3") for d in dss]),
                   "band_mean": float(np.mean([out[d]["band_mean"] for d in dss]))}
    return out


def rrf_merge(lists, tie=None, k=60):
    """Gộp nhiều danh sách theo thứ hạng (Cormack 2009): điểm = Σ 1/(k + hạng); hòa thì theo `tie` (mặc định: thứ tự của danh sách đầu)."""
    s = defaultdict(float)
    for o in lists:
        for i, d in enumerate(o, 1):
            s[d] += 1 / (k + i)
    tie = tie or {d: i for i, d in enumerate(lists[0])}
    return sorted(s, key=lambda d: (-s[d], tie.get(d, 999)))


def _fusion_dev(ids):
    """Cùng phép gộp trên tập dev (chỉ NFCorpus và SciFact có dev): nếu chọn cặp bằng dev thì được cặp nào?"""
    from itertools import combinations

    from src.kaggle_tasks.common import Pack
    from src.utils.io import read_run
    pk, acc = Pack(), defaultdict(list)
    for ds in ("nfcorpus", "scifact"):
        R = {q: v for q, v in pk.qrels(ds, "dev").items() if any(x > 0 for x in v.values())}
        o, bm = {}, read_run(P.RUNS / ds / "dev" / "bm25.trec")
        for s in ids:
            f = P.RUNS / ds / "dev" / f"{P.SYS[s][2][0].replace('.fix', '')}.trec"
            if f.exists():
                r = read_run(f)
                o[s] = {q: sorted(r[q], key=lambda d: (-r[q][d], -bm[q].get(d, 0))) for q in r}
        for a, b in combinations(o, 2):
            v = [P.ndcg(R[q], rrf_merge([o[a].get(q, []), o[b].get(q, [])], {d: i for i, d in enumerate(sorted(bm.get(q, {}), key=lambda d: -bm[q][d]))})) for q in R]
            acc[f"{a}|{b}"].append(100 * float(np.mean(v)))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def fusion():
    """Gộp thứ hạng hai reranker (RRF, k = 60, không dò tham số). Đối chứng: gộp hai mô hình tổng quát với nhau."""
    def rrf(ds, a, b):
        R, out = P.qrels(ds), []
        for q in sorted(R):
            if not P.run(ds, a).get(q):
                out.append(0.0)
                continue
            out.append(P.ndcg(R[q], rrf_merge([P.ranked(ds, a, q), P.ranked(ds, b, q)], P.bm25_rank(ds)[q])))
        return np.array([out])
    ids = [s for s in (M, "bert", "bge_base", "bge_large", "bge_m3", "mxbai", "monot5") if all(mat(d, s) is not None for d in P.BIO + P.CTRL)]
    F_ = {(a, b): {d: rrf(d, P.SYS[a][2][0], P.SYS[b][2][0]) for d in P.BIO + P.CTRL} for i, a in enumerate(ids) for b in ids[i + 1:]}
    out = {"pairs": {}, "tests": {}}
    for (a, b), v in F_.items():
        r = {"ds": {d: 100 * float(x.mean()) for d, x in v.items()}}
        for nm, dss in (("bio6", P.BIO), ("ctrl3", P.CTRL), ("old3", P.OLD3)):
            r[nm] = 100 * float(np.mean([v[d].mean() for d in dss]))
        best = max((a, b), key=lambda s: np.mean([mat(d, s).mean() for d in P.BIO]))
        r["best"], r["minus_best"] = best, P.compare([v[d] for d in P.BIO], [mat(d, best) for d in P.BIO])
        out["pairs"][f"{a}|{b}"] = r
    for p in F_:
        if p != (M, "bge_m3"):
            out["tests"]["|".join(p)] = P.compare([F_[M, "bge_m3"][d] for d in P.BIO], [F_[p][d] for d in P.BIO])
    for nm in ("medcpt", "bge_m3"):
        for g, dss in (("bio6", P.BIO), ("ctrl3", P.CTRL)):
            out[f"minus_{nm}_{g}"] = P.compare([F_[M, "bge_m3"][d] for d in dss], [mat(d, nm) for d in dss])
    k = list(out["tests"])
    for a, p in zip(k, holm([out["tests"][a]["p"] for a in k])):
        out["tests"][a]["p_holm"] = p
    no = [d for d in P.BIO if d != "trec-covid"]
    out["bio5_minus_medcpt"] = P.compare([F_[M, "bge_m3"][d] for d in no], [mat(d, M) for d in no])
    out["scifact_minus_medcpt"] = P.compare(F_[M, "bge_m3"]["scifact"], mat("scifact", M))
    out["dev"] = _fusion_dev(ids)
    k = list(out["pairs"])
    for a, p in zip(k, holm([out["pairs"][a]["minus_best"]["p"] for a in k])):
        out["pairs"][a]["minus_best"]["p_holm"] = p
    return out


PARTS = {"versus": versus, "inputs": inputs, "nist_names": nist_names, "fix": fix, "fix_judged": fix_judged, "docfmt": docfmt, "labelcheck": labelcheck, "depth": depth, "strata": strata, "claims": claims, "form": form2x2, "decompose": decompose, "chain": chain, "chain_full": chain_full, "reversal": reversal, "h1": h1_pairs, "h2": h2_robust,
         "grades": grades, "top10": top10, "saturation": saturation, "rewrites": rewrites, "band": band, "fusion": fusion, "h1_pooled": h1_pooled, "negatives": negatives, "arms": arms, "clinical": clinical, "named": named, "precision": precision}


def _part(k):
    return k, PARTS[k]()


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    pick = sys.argv[1:] or list(PARTS)
    res = (P.load("core") or {}) if sys.argv[1:] else {}
    with ProcessPoolExecutor(4) as ex:                          # các phần độc lập với nhau
        res.update(dict(ex.map(_part, pick)))
    P.dump("core", res)
    v = res["versus"]
    print("phép thử:", v["n_tests"], "| macro:", {r: {k: round(x["delta"], 1) for k, x in m.items()} for r, m in v["macro"].items()})
