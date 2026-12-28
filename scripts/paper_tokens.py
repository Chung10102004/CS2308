"""Mỗi cross-encoder đọc được bao nhiêu phần của tài liệu trong 512 token? Bộ từ vựng khác nhau nên cùng giới hạn token không có nghĩa là cùng lượng văn bản.

  python scripts/paper_tokens.py        # cần tải bộ tách từ ở lần đầu → results/paper/tokens.json
Cách cắt giống src/kaggle_tasks/crossenc.py: truy vấn tối đa 256 token, phần còn lại của 512 dành cho tài liệu.
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from src.eval import paper as P  # noqa: E402
from src.kaggle_tasks.common import Pack, doc_text  # noqa: E402

TOK = {"medcpt": "ncbi/MedCPT-Cross-Encoder", "bert": "google/bert_uncased_L-2_H-128_A-2", "bge": "BAAI/bge-reranker-base"}      # BERT: cùng bộ từ vựng bert-base-uncased; bge: XLM-R, dùng chung cho cả ba mô hình bge


def _one(job):
    from transformers import AutoTokenizer
    ds, sid = job
    tk, pk = AutoTokenizer.from_pretrained(TOK[sid]), Pack()
    corp, qs, run = pk.corpus(ds), pk.queries(ds, "test"), P.run(ds, "bm25")
    n = lambda xs: [len(x) for x in tk(xs, add_special_tokens=False).input_ids]
    ids = sorted({d for q in qs for d in run.get(q, {})})
    D = dict(zip(ids, n([doc_text(corp[d]) for d in ids])))
    Q, sep = dict(zip(qs, n(list(qs.values())))), tk.num_special_tokens_to_add(pair=True)
    share = [np.mean([min(1.0, (512 - sep - min(Q[q], 256)) / max(1, D[d])) for d in run[q]]) for q in qs if run.get(q)]
    return ds, sid, {"read": 100 * float(np.mean(share)), "query_cut": 100 * float(np.mean([Q[q] > 256 for q in qs]))}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for ds, sid, r in ex.map(_one, [(d, s) for d in P.BIO for s in TOK]):
            out.setdefault(ds, {})[sid] = r
    P.dump("tokens", out)
    for d, r in out.items():
        print(d, {s: (round(v["read"], 1), round(v["query_cut"], 1)) for s, v in r.items()})
