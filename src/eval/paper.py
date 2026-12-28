"""Hạ tầng đánh giá cho bản báo cáo mới: danh mục hệ thống, nạp run/nhãn, nDCG@10 với MỘT quy tắc phá hòa, kiểm định.

Quy tắc phá hòa (áp cho mọi hệ thống): hai bài cùng điểm giữ thứ tự BM25 — đúng hành vi của một reranker sắp xếp ổn định.
Cần quy định rõ vì Jev chỉ trả điểm 2 chữ số thập phân nên hòa rất nhiều (xem `tie_range`).
"""
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.stats import t as student

from ..utils.io import read_run
from ..utils.paths import ROOT, RUNS

BIO = ["bioasq", "trec-covid", "ohsumed", "trec-ct", "scifact", "nfcorpus"]     # 6 bộ y sinh
OLD3 = ["trec-covid", "nfcorpus", "scifact"]                                  # 3 bộ có kết quả API
HOME = "bioasq"                                                               # nguồn huấn luyện của mô hình chính
OUT5 = [d for d in BIO if d != HOME]                                          # 5 bộ y sinh không có trong dữ liệu huấn luyện → kiểm định chính
NEUTRAL = ["scidocs", "nq"]                                                   # ngoài y sinh, không thuộc miền huấn luyện của nhánh nào
CTRL = NEUTRAL + ["fiqa"]                                                     # fiqa: "sân nhà" của nhánh đối chứng tài chính
DS_NAME = {"bioasq": "BioASQ", "trec-covid": "TREC-COVID", "ohsumed": "OHSUMED", "trec-ct": "TREC-CT", "scifact": "SciFact",
           "nfcorpus": "NFCorpus", "fiqa": "FiQA", "scidocs": "SciDocs", "nq": "NQ"}
S3 = lambda p: [f"{p}_s{i}" for i in range(3)]
SYS = {  # id: (tên, nhóm, run)
    "bm25": ("BM25", "Từ vựng", ["bm25"]),
    "biencoder": ("MedCPT bi-encoder", "Bi-encoder y sinh", ["medcpt_bi"]),
    "ltr": ("LambdaMART", "Learning-to-rank", S3("lambdamart")),
    "ltr_nomed": ("LambdaMART − MedCPT", "Learning-to-rank", S3("lambdamart_nomed")),
    "lstm": ("BiLSTM-ESIM (gốc)", "LSTM", S3("bilstm")),
    "lstm_ctrl": ("BiLSTM-ESIM (mẫu cũ, cùng số nhóm)", "LSTM", S3("bilstm3_ctrl")),
    "lstm_pool": ("BiLSTM-ESIM (sửa mẫu)", "LSTM", S3("bilstm3_pool")),
    "lstm_bio": ("BiLSTM-ESIM (BioASQ)", "LSTM", S3("bilstm3_bioasq")),
    "medcpt": ("MedCPT-CE", "Cross-encoder y sinh", ["medcpt_ce"]),
    "bert": ("BERT (nboost)", "Cross-encoder, cùng cỡ", ["bert_msmarco"]),
    "biobert": ("BioBERT (nboost)", "Cross-encoder, cùng cỡ", ["biobert_msmarco"]),       # cấu hình mặc định của checkpoint: đổi sang chữ thường
    "biobert_cased": ("BioBERT (giữ chữ hoa)", "Cross-encoder, cùng cỡ", ["biobert_cased"]),    # chỉ để kiểm nguyên nhân (phụ lục)
    "ms_bert": ("BERT (tự huấn luyện)", "Cross-encoder, cùng cỡ", ["msmarco_bert_s1", "msmarco_bert_s2"]),   # seed 0 huấn luyện xong nhưng hỏng trước khi chấm điểm
    "ms_pub": ("PubMedBERT (tự huấn luyện)", "Cross-encoder, cùng cỡ", S3("msmarco_pubmedbert")),
    "ms_full": ("PubMedBERT toàn văn (tự huấn luyện)", "Cross-encoder, cùng cỡ", ["msmarco_pubmedfull_s0"]),
    "electra": ("ELECTRA (MS MARCO)", "Cross-encoder, cùng cỡ", ["electra_msmarco"]),
    "bioq": ("MedCPT-CE + câu hỏi BioASQ", "MedCPT-CE dạy thêm", S3("medcpt_bioq")),
    "biokw": ("MedCPT-CE + từ khóa BioASQ", "Đối chứng dạng truy vấn", S3("medcpt_biokw")),
    "finq": ("MedCPT-CE + câu hỏi FiQA", "Đối chứng nội dung", S3("medcpt_finq")),
    "finnear": ("MedCPT-CE + FiQA, bài sai gần", "Đối chứng bài sai", S3("medcpt_finnear")),
    "finfar": ("MedCPT-CE + FiQA, bài sai xa", "Đối chứng bài sai", S3("medcpt_finfar")),
    "finrand": ("MedCPT-CE + FiQA, bài sai ngẫu nhiên", "Đối chứng ứng viên", S3("medcpt_finrand")),
    "nfcite": ("MedCPT-CE + nhãn trích dẫn NFCorpus", "Đối chứng loại nhãn", S3("medcpt_nfcite")),
    "bge_base": ("bge-reranker-base", "Cross-encoder", ["bge_base"]),
    "bge_large": ("bge-reranker-large", "Cross-encoder", ["bge_large"]),
    "bge_m3": ("bge-reranker-v2-m3", "Cross-encoder", ["bge_v2_m3"]),
    "mxbai": ("mxbai-rerank-base", "Cross-encoder", ["mxbai_base"]),
    "monot5": ("MonoT5-base", "Seq2seq", ["monot5_base.fix"]),
    "q4b": ("Qwen3-4B", "LLM", ["qwen3_4b_v2"]),
    "jev": ("Jev", "API", ["jev"]),
    "gpt": ("GPT-6 Luna", "API", ["gpt_small"]),
}
MAIN = "medcpt"        # mô hình trung tâm của bài: reranker chuyên y sinh, phân tích sâu mạnh/yếu
FIX = "bioq"           # nhánh dạy thêm chính: MedCPT-CE + câu hỏi BioASQ


@lru_cache(None)
def qrels(ds, split="test"):
    out = defaultdict(dict)
    beir = ROOT / "data" / "raw" / "beir" / ds / "qrels" / f"{split}.tsv"
    if beir.exists():
        for r in csv.DictReader(open(beir), delimiter="\t"):
            out[r["query-id"]][r["corpus-id"]] = int(r["score"])
    else:
        for line in open(ROOT / "data" / "pack2" / "qrels_test" / f"{ds}__{split}.tsv"):
            q, d, r = line.rstrip("\n").split("\t")
            out[q][d] = int(r)
    return {q: v for q, v in out.items() if any(x > 0 for x in v.values())}


@lru_cache(None)
def run(ds, name):
    p = RUNS / ds / "test" / f"{name}.trec"
    return read_run(p) if p.exists() else None


@lru_cache(None)
def bm25_rank(ds):
    return {q: {d: i for i, d in enumerate(sorted(v, key=lambda x: -v[x]))} for q, v in run(ds, "bm25").items()}


def ranked(ds, name, q, tie=None):
    """Danh sách docid sau rerank; hòa điểm → theo hạng BM25 (hoặc khóa `tie` để khảo sát độ nhạy)."""
    r = run(ds, name).get(q)
    if not r:
        return []
    b = bm25_rank(ds)[q]
    key = tie or (lambda d: b.get(d, 999))
    return sorted(r, key=lambda d: (-r[d], key(d)))


def ndcg(rel: dict, docs: list, k=10, gain=lambda r: max(r, 0)):
    ideal = sorted((gain(r) for r in rel.values()), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return sum(gain(rel.get(d, 0)) / math.log2(i + 2) for i, d in enumerate(docs[:k])) / idcg if idcg else 0.0


def per_query(ds, name, k=10, depth=None, rel=None, gain=lambda r: max(r, 0), tie=None):
    """qid → nDCG@k. `depth`: chỉ rerank `depth` ứng viên BM25 đầu, phần còn lại giữ nguyên thứ tự BM25."""
    rel = rel or qrels(ds)
    out = {}
    for q, v in rel.items():
        docs = ranked(ds, name, q, tie) if run(ds, name) else []
        if depth and docs:
            b = bm25_rank(ds)[q]
            docs = [d for d in docs if b.get(d, 999) < depth] + sorted((d for d in docs if b.get(d, 999) >= depth), key=b.get)
        out[q] = ndcg(v, docs, k, gain)
    return out


def matrix(ds, sid, **kw):
    """(seed × truy vấn) nDCG@10 theo thứ tự truy vấn cố định; None nếu thiếu bất kỳ run nào."""
    names = SYS[sid][2] if sid in SYS else [sid]
    if any(run(ds, n) is None for n in names):
        return None
    qs = sorted(kw.get("rel") or qrels(ds))
    return np.array([[pq[q] for q in qs] for pq in (per_query(ds, n, **kw) for n in names)])


def compare(A, B, paired=False, n=4000, seed=0, extra=()):
    """Chênh lệch trung bình A − B (macro qua các bộ nếu truyền danh sách ma trận seed × truy vấn).

    Phương sai = phương sai do truy vấn (bootstrap ghép cặp, chọn lại truy vấn trong từng bộ) + phương sai do seed (ddof=1, tính trên
    điểm macro của từng seed, vì một checkpoint dùng chung cho mọi bộ). KTC và p theo phân phối t với bậc tự do Welch–Satterthwaite.
    extra: [(phương sai, bậc tự do), …] cộng thêm, dùng khi một vế chỉ có một seed và ta mượn dao động seed của mô hình cùng loại.
    paired=True khi hai vế dùng CÙNG checkpoint (vd. cùng mô hình, đổi đầu vào): seed được ghép cặp.
    """
    A, B = (A if isinstance(A, list) else [A]), (B if isinstance(B, list) else [B])
    rng = np.random.default_rng(seed)
    d = [a.mean(0) - b.mean(0) for a, b in zip(A, B)]
    q = sum(x[rng.integers(0, len(x), (n, len(x)))].mean(1) for x in d) / len(d)
    obs = float(np.mean([x.mean() for x in d]))
    sa, sb = (np.mean([m.mean(1) for m in X], 0) for X in (A, B))
    parts = [sa - sb] if paired else [sa, sb]
    vs = [(x.var(ddof=1) / len(x), len(x) - 1) for x in parts if len(x) > 1] + [(100 ** -2 * x, k) for x, k in extra]
    vq = q.var(ddof=1)
    v = vq + sum(x for x, _ in vs)
    if v <= 0:
        return {"delta": obs * 100, "lo": obs * 100, "hi": obs * 100, "p": 1.0, "n": int(sum(map(len, d)))}
    df = v ** 2 / (vq ** 2 / max(1, min(map(len, d)) - 1) + sum(x ** 2 / k for x, k in vs))
    h = student.ppf(.975, df) * math.sqrt(v)
    return {"delta": obs * 100, "lo": (obs - h) * 100, "hi": (obs + h) * 100, "p": float(2 * student.sf(abs(obs) / math.sqrt(v), df)),
            "n": int(sum(map(len, d)))}


def dump(name, obj):
    p = ROOT / "results" / "paper" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float))


def load(name):
    p = ROOT / "results" / "paper" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None
