"""Phụ lục về hai mô hình tự huấn luyện (RQ2): dữ liệu của hai công thức khác nhau ở đâu, và mô hình học được gì từ đó.

  python scripts/paper_msmarco.py        # cần mạng: đọc 20.000 bộ ba chính thức và 2.000 dòng của bộ BM25 top-50 → results/paper/msmarco.json
"""
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from scripts.paper_analysis import Pack  # noqa: E402
from src.eval import paper as P  # noqa: E402
from src.kaggle_tasks import ce_tune  # noqa: E402
from src.kaggle_tasks.common import doc_text  # noqa: E402

words = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
share = lambda q, d: len(q & words(d)) / len(q)


def overlap():
    """Tỷ lệ từ của truy vấn có trong bài đúng và bài sai, ở hai nguồn bài sai."""
    import fsspec
    import pyarrow.parquet as pq
    ce_tune.MS_LINES, out = 20_000, {}
    f = pq.ParquetFile(fsspec.open("https://huggingface.co/datasets/sentence-transformers/msmarco-bm25/resolve/main/triplet-50/train-00000-of-00018.parquet").open())
    top50 = [(r["query"], [r["positive"], *(r[f"negative_{j}"] for j in range(1, 51))]) for r in f.read_row_group(0).slice(0, 2000).to_pylist()]
    for nm, rows in (("triples", ce_tune.triples()), ("top50", top50)):
        rows = [(words(q), d) for q, d in rows if words(q)]
        out[nm] = {"n": len(rows), "pos": float(np.mean([share(q, d[0]) for q, d in rows])), "neg": float(np.mean([np.mean([share(q, x) for x in d[1:]]) for q, d in rows]))}
    return out


def _tend(job):
    ds, names = job
    pk, T, out = Pack(), {}, {}
    corp, qs = pk.corpus(ds), pk.queries(ds, "test")
    for n in names:
        a = []
        for q, r in (P.run(ds, n) or {}).items():
            w = words(qs[q])
            if len(r) < 10 or not w:
                continue
            for d in r:
                if d not in T:
                    T[d] = words(doc_text(corp[d]))
            o, s = rankdata([len(w & T[d]) for d in r]), rankdata(list(r.values()))
            if o.std() and s.std():
                a.append(np.corrcoef(o, s)[0, 1])
        if a:
            out[n] = float(np.mean(a))
    return ds, out


def tendency(names):
    """Tương quan Spearman trong từng truy vấn giữa điểm mô hình và số từ của truy vấn có trong tài liệu; trung bình qua truy vấn rồi qua chín bộ."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as ex:
        res = dict(ex.map(_tend, [(d, names) for d in P.BIO + P.CTRL]))
    out = {n: {d: res[d][n] for d in res if n in res[d]} for n in names}
    return {n: {"ds": v, "mean": float(np.mean(list(v.values())))} for n, v in out.items() if v}


def score(names):
    m = lambda n, d: 100 * float(np.mean([P.per_query(d, n)[q] for q in sorted(P.qrels(d))]))
    out = {}
    for n in names:
        if all(P.run(d, n) is not None for d in P.BIO + P.CTRL):
            v = {d: m(n, d) for d in P.BIO + P.CTRL}
            out[n] = {"ds": v, "bio6": float(np.mean([v[d] for d in P.BIO])), "ctrl3": float(np.mean([v[d] for d in P.CTRL]))}
    return out


if __name__ == "__main__":
    first = ["msmarco_top50_bert_s1", "msmarco_top50_pubmedbert_s0", "msmarco_top50_pubmedbert_s2"]
    names = ["bm25", "bert_msmarco", "medcpt_ce", *first, *(f"msmarco_{b}_s{i}" for b in ("bert", "pubmedbert") for i in range(3))]
    old = P.load("msmarco") or {}
    P.dump("msmarco", {"overlap": old.get("overlap") or overlap(), "tendency": tendency(names), "score": score(names)})
    r = P.load("msmarco")
    print(r["overlap"])
    for n in r["score"]:
        print(f"{n:30s} y sinh {r['score'][n]['bio6']:.1f}  đối chứng {r['score'][n]['ctrl3']:.1f}  tương quan trùng từ {r['tendency'][n]['mean']:.2f}")
