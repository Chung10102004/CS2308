"""R3 MedCPT-CE, R4 bge-reranker-v2-m3 và 4 reranker phụ (zero-shot) trên BM25 top-100.

Ra: out/runs/<bộ>/test/<model>[.<biến thể>][.M1].trec, out/latency.jsonl
Biến thể (E2, chỉ TREC-COVID, chỉ R3/R4): Q-kw, Q-qn (đổi truy vấn), M1 (chèn dòng metadata trước bài).
"""
import json
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, T5ForConditionalGeneration

from .common import CONTROL, E2_VARIANTS, NEW_BIO, SMOKE, TEST_SETS, Pack, Timer, doc_text, gpu_name, QUERY_RULES, out_dir, run_name, write_run

MODELS = {  # tên: (HF id, kiểu, fp16?)
    "medcpt_ce": ("ncbi/MedCPT-Cross-Encoder", "ce", True),
    "bge_v2_m3": ("BAAI/bge-reranker-v2-m3", "ce", True),
    "bge_base": ("BAAI/bge-reranker-base", "ce", True),
    "bge_large": ("BAAI/bge-reranker-large", "ce", True),
    "mxbai_base": ("mixedbread-ai/mxbai-rerank-base-v1", "ce", False),   # DeBERTa-v3: fp16 dễ tràn số
    # cặp đối chứng với MedCPT-CE: cùng cỡ (~110M, 12 lớp), cùng bộ từ vựng WordPiece, nhưng học từ MS MARCO (truy vấn web)
    "electra_msmarco": ("cross-encoder/ms-marco-electra-base", "ce", True),
    # tách hai yếu tố y sinh: BERT → BioBERT (chỉ khác tiền huấn luyện, cùng học MS MARCO) → MedCPT-CE (thêm dữ liệu xếp hạng PubMed)
    "bert_msmarco": ("nboost/pt-bert-base-uncased-msmarco", "ce", True),
    "biobert_msmarco": ("nboost/pt-biobert-base-msmarco", "ce", True),
    # cùng checkpoint, tách từ GIỮ chữ hoa: từ vựng BioBERT phân biệt hoa/thường nhưng tokenizer_config.json trên Hub để trống,
    # nên mặc định thư viện đổi hết sang chữ thường ("DNA" → "d", "##na")
    "biobert_cased": ("nboost/pt-biobert-base-msmarco", "ce", True),
    "monot5_base": ("castorini/monot5-base-msmarco", "monot5", False),  # T5: fp16 dễ tràn số
}
E2_MODELS = ("medcpt_ce", "bge_v2_m3")
MAX_Q = 256
MAX_LEN, BATCH = 512, int(os.environ.get("CE_BATCH", "32"))
# Chế độ "giống Rankify" (để kiểm E0): chỉ đưa abstract (không tiêu đề), fp32, không cắt ở 512 với cross-encoder.
DOCFMT = os.environ.get("CE_DOCFMT", "title_text")          # title_text | text
FP32 = os.environ.get("CE_FP32", "0") == "1"
MAXLEN_MODEL = os.environ.get("CE_MAXLEN", "512") == "model"
TAG = os.environ.get("CE_TAG", "")                          # hậu tố tên run, vd. ".rk"
SETS = os.environ.get("CE_SETS")                           # vd. "trec-covid,nfcorpus,scifact"
WITH_E2 = os.environ.get("CE_E2", "1") == "1"
SPLIT = os.environ.get("CE_SPLIT", "test")                 # test | dev (dev: cho bước chọn tổ hợp RRF)
DEV_SETS = [("nfcorpus", "dev"), ("scifact", "dev")]
EXTRA = os.environ.get("CE_EXTRA", "0") == "1"             # chạy các bộ mở rộng (3 y sinh mới + 2 đối chứng)
PARALLEL = os.environ.get("CE_PARALLEL")                   # "a,b|c,d": mỗi nhóm model một GPU
# MonoT5: cắt riêng phần tài liệu để đuôi " Relevant:" không bị mất ở bài dài (bản đầu cắt cuối chuỗi)
T5_KEEP = os.environ.get("CE_T5_KEEP", "0") == "1"


class CrossEncoder:
    def __init__(self, hf_id, kind, fp16, cased=False):
        self.kind = kind
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(hf_id, **({"do_lower_case": False} if cased else {}))
        if cased and self.tok.tokenize("the DNA") != ["the", "DNA"]:
            raise RuntimeError(f"tokenizer vẫn đổi chữ thường: {self.tok.tokenize('the DNA')}")
        if kind == "monot5":
            self.model = T5ForConditionalGeneration.from_pretrained(hf_id)
            self.true_id = self.tok.convert_tokens_to_ids("▁true")
            self.false_id = self.tok.convert_tokens_to_ids("▁false")
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(hf_id)
        if fp16 and self.dev == "cuda" and not FP32:
            self.model = self.model.half()
        self.max_len = MAX_LEN
        if MAXLEN_MODEL and kind != "monot5":
            self.max_len = min(int(self.tok.model_max_length), 8192)
        self.model.to(self.dev).eval()

    def _cut(self, query, doc):
        if not T5_KEEP:
            return doc
        room = self.max_len - len(self.tok(f"Query: {query} Document:  Relevant:").input_ids) - 2
        ids = self.tok(doc, add_special_tokens=False, truncation=True, max_length=max(room, 32)).input_ids
        return self.tok.decode(ids, skip_special_tokens=True)

    @torch.inference_mode()
    def score(self, query: str, docs: list) -> list:
        q_ids = self.tok(query, add_special_tokens=False).input_ids
        if len(q_ids) > MAX_Q:                # hồ sơ bệnh nhân dài (TREC-CT): chừa chỗ cho tài liệu
            query = self.tok.decode(q_ids[:MAX_Q], skip_special_tokens=True)
        order = sorted(range(len(docs)), key=lambda i: -len(docs[i]))
        out = [0.0] * len(docs)
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            if self.kind == "monot5":
                texts = [f"Query: {query} Document: {self._cut(query, docs[i])} Relevant:" for i in idx]
                enc = self.tok(texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt").to(self.dev)
                dec = torch.full((len(idx), 1), self.model.config.decoder_start_token_id, device=self.dev)
                logits = self.model(**enc, decoder_input_ids=dec).logits[:, 0, [self.false_id, self.true_id]]
                sc = torch.log_softmax(logits.float(), dim=-1)[:, 1]
            else:
                enc = self.tok([query] * len(idx), [docs[i] for i in idx], truncation="only_second",
                               max_length=self.max_len, padding=True, return_tensors="pt").to(self.dev)
                sc = self.model(**enc).logits.float()
                sc = sc[:, 1] - sc[:, 0] if sc.shape[1] == 2 else sc.view(-1)      # đầu ra 2 lớp: hiệu logit (liên quan − không)
            for i, v in zip(idx, sc.tolist()):
                out[i] = v
        return out


def main():
    if PARALLEL:
        import subprocess
        import sys
        ps = [subprocess.Popen([sys.executable, "-c", f"import sys; sys.path[:0]={sys.path[:1]!r}; "
                                "from src.kaggle_tasks import crossenc as c; c.main()"],
                               env={**{k: v for k, v in os.environ.items() if k != "CE_PARALLEL"}, "CE_MODELS": g,
                                    "CUDA_VISIBLE_DEVICES": str(i)}) for i, g in enumerate(PARALLEL.split("|"))]
        if any([p.wait() for p in ps]):
            raise SystemExit("một nhóm model lỗi")
        return
    pack, out = Pack(), out_dir("crossenc")
    lat = open(out / f"latency{'_' + os.environ['CE_MODELS'].split(',')[0] if EXTRA else ''}.jsonl", "a")
    gpu = gpu_name()
    only = os.environ.get("CE_MODELS")
    names = only.split(",") if only else list(MODELS)
    for name in names:
        hf_id, kind, fp16 = MODELS[name]
        ce = CrossEncoder(hf_id, kind, fp16, cased=name.endswith("_cased"))
        base_sets = DEV_SETS if SPLIT == "dev" else (NEW_BIO + CONTROL if EXTRA else TEST_SETS)
        if EXTRA and kind == "monot5":
            base_sets = TEST_SETS + NEW_BIO          # bản sửa lỗi cắt cần chạy lại cả bộ cũ (tên run: monot5_base.fix)
        jobs = [(ds, split, "Q-q", False) for ds, split in base_sets if not SETS or ds in SETS.split(",")]
        if name in E2_MODELS and WITH_E2 and SPLIT == "test":
            jobs += [("trec-covid", "test", v, m) for v, m in E2_VARIANTS]
        if name in E2_MODELS and EXTRA and not SETS:                    # truy vấn thay thuật ngữ bằng đồng nghĩa MeSH
            jobs += [(ds, "test", "Q-syn", False) for ds in ("bioasq", "trec-covid", "ohsumed", "trec-ct", "scifact", "nfcorpus")]
        if pick := os.environ.get(f"CE_JOBS_{name}") or os.environ.get("CE_JOBS"):   # chọn tay: "bộ[:biến thể]" cách nhau bởi dấu phẩy
            jobs = [(j.split(":")[0], "test", (j.split(":") + ["Q-q"])[1], False) for j in pick.split(",")]
        for ds, split, variant, meta in jobs:
            corpus, cand = pack.corpus(ds), pack.run(ds, split)
            queries = pack.queries(ds, split, "Q-q" if variant in QUERY_RULES else variant)
            if variant in QUERY_RULES:                      # biến thể sinh bằng luật, không cần mô hình
                queries = {q: QUERY_RULES[variant](t) for q, t in queries.items()}
            run = {}
            for qid, qtext in queries.items():
                dids = [d for d, _ in cand.get(qid, [])]
                if not dids:          # BM25 không trả về bài nào (vd. 15 truy vấn NFCorpus) → bỏ qua, tính 0 khi chấm
                    continue
                texts = [(corpus[d].get("text") or corpus[d].get("title") or "") if DOCFMT == "text"
                         else doc_text(corpus[d], with_meta=meta) for d in dids]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                with Timer() as t:
                    sc = ce.score(qtext, texts)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                run[qid] = dict(zip(dids, sc))
                lat.write(json.dumps({"model": name, "ds": ds, "variant": run_name(name, variant, meta) + TAG, "qid": qid,
                                      "n_docs": len(dids), "ms": round(t.ms, 2), "device": gpu}) + "\n")
            rn = run_name(name, variant, meta) + TAG + (".fix" if kind == "monot5" and T5_KEEP else "")
            write_run(out / "runs" / ds / split / f"{rn}.trec", run, rn)
            print(f"{name:12s} {ds:13s} {rn:22s} {len(run)} truy vấn", flush=True)
        del ce
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    lat.close()
    (out / "DONE_crossenc").write_text(json.dumps({"models": names, "smoke": SMOKE, "device": gpu}))


if __name__ == "__main__":
    main()
