"""Tiện ích dùng chung cho các task chạy trên Kaggle (cũng chạy được local để thử với SMOKE=1)."""
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

SMOKE = os.environ.get("BIORERANK_SMOKE", "0") == "1"
ON_KAGGLE = Path("/kaggle/working").exists()


def find_pack() -> Path:
    env = os.environ.get("BIORERANK_PACK")
    if env:
        return Path(env)
    roots = [Path("/kaggle/input")] if ON_KAGGLE else [Path(__file__).resolve().parents[2] / "data" / "kaggle_pack"]
    for r in roots:
        if (r / "PACK_MANIFEST.json").exists():
            return r
        for p in sorted(r.rglob("PACK_MANIFEST.json")):
            return p.parent
    raise FileNotFoundError("Không tìm thấy PACK_MANIFEST.json trong " + ", ".join(map(str, roots)))


def out_dir(task: str) -> Path:
    base = Path("/kaggle/working/out") if ON_KAGGLE else Path(__file__).resolve().parents[2] / "results" / "kaggle_local" / task
    base.mkdir(parents=True, exist_ok=True)
    return base


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find_extra() -> list:
    """Mọi gói mở rộng (output của prep_bio, prep_nq) được gắn vào kernel hoặc có trong data/pack2."""
    env = os.environ.get("BIORERANK_PACK2")
    if env:
        return [Path(x) for x in env.split(":")]
    r = Path("/kaggle/input") if ON_KAGGLE else Path(__file__).resolve().parents[2] / "data" / "pack2"
    return [p.parent for p in sorted(r.rglob("PACK2_MANIFEST.json"))] if r.exists() else []


class Pack:
    def __init__(self, root: Path | None = None):
        self.root = root or find_pack()
        self.extra = find_extra()
        self.manifest = json.loads((self.root / "PACK_MANIFEST.json").read_text())
        self._corpus = {}

    def _path(self, sub: str, name: str) -> Path:
        """Tìm trong gói gốc trước, rồi tới gói mở rộng."""
        for r in [self.root, *self.extra]:
            if (r / sub / name).exists():
                return r / sub / name
        q = Path(__file__).resolve().parents[2] / "extra_queries" / name       # đi kèm gói code trên Kaggle
        return q if sub == "queries" and q.exists() else self.root / sub / name

    def corpus(self, ds) -> dict:
        if ds not in self._corpus:
            self._corpus[ds] = {d["docid"]: d for d in read_jsonl(self._path("corpus", f"{ds}.jsonl"))}
            if ds == "ohsumed":                    # tiêu đề MEDLINE đã có dấu chấm cuối; doc_text sẽ thêm lại
                for d in self._corpus[ds].values():
                    d["title"] = d["title"].rstrip(" .")
        return self._corpus[ds]

    def queries(self, ds, split, variant="Q-q") -> dict:
        p = self._path("queries", f"{ds}__{split}__{variant}.jsonl")
        q = {r["qid"]: r["text"] for r in read_jsonl(p)}
        return dict(list(q.items())[:3]) if SMOKE else q

    def run(self, ds, split) -> dict:
        """qid -> [(docid, bm25)] theo thứ tự BM25."""
        r = defaultdict(list)
        with open(self._path("runs", f"{ds}__{split}.trec")) as f:
            for line in f:
                qid, _, did, rank, score, _ = line.split()
                r[qid].append((did, float(score)))
        return dict(r)

    def qrels(self, ds, split) -> dict:
        q = defaultdict(dict)
        p = self._path("qrels", f"{ds}__{split}.tsv")
        if p.exists():
            for line in open(p):
                qid, did, rel = line.split("\t")
                q[qid][did] = int(rel)
        return dict(q)


def doc_text(doc: dict, with_meta: bool = False) -> str:
    t = (doc.get("title") or "").strip()
    x = (doc.get("text") or "").strip()
    s = f"{t}. {x}" if t else x
    if with_meta and doc.get("meta"):
        s = f"{doc['meta']} {s}"
    return s


def write_run(path: Path, run: dict, tag: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid, scores in run.items():
            for rank, (did, s) in enumerate(sorted(scores.items(), key=lambda x: (-x[1], x[0])), 1):
                f.write(f"{qid} Q0 {did} {rank} {s:.6f} {tag}\n")


def ndcg10(qrels: dict, run: dict) -> float:
    """nDCG@10 (gain tuyến tính như trec_eval) — chỉ dùng để early stopping trên dev."""
    tot, n = 0.0, 0
    for qid, rel in qrels.items():
        if not any(v > 0 for v in rel.values()):
            continue
        n += 1
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: -x[1])[:10]
        dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, (d, _) in enumerate(ranked))
        ideal = sorted((v for v in rel.values() if v > 0), reverse=True)[:10]
        idcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
        tot += dcg / idcg if idcg else 0
    return tot / max(n, 1)


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t) * 1000


# Ứng viên dùng chung: run BM25 Q-q; biến thể truy vấn chỉ đổi văn bản truy vấn đưa vào reranker (E2)
TEST_SETS = [("trec-covid", "test"), ("nfcorpus", "test"), ("scifact", "test"), ("scifact-open", "test")]
# Gói mở rộng (prep_bio): 3 bộ y sinh nhãn chuyên gia + 2 bộ đối chứng ngoài y sinh
NEW_BIO = [("bioasq", "test"), ("trec-ct", "test"), ("ohsumed", "test")]
CONTROL = [("fiqa", "test"), ("scidocs", "test"), ("nq", "test")]


FUNCTION_WORDS = set("""a an the of in on at by for from to with without and or as is are was were be been being am do does did done has have had
how what which who whom whose when where why whether can could may might must shall should will would this that these those there here it its
their his her they them he she we you i my our your if than then so such into about between among through during within also any some""".split())


def keywordize(text: str) -> str:
    """Rút câu hỏi thành dạng từ khóa: bỏ từ chức năng, từ để hỏi và dấu câu cuối; giữ nguyên thứ tự và cách viết của từ nội dung."""
    out = [w for w in re.findall(r"[^\s?!,;]+", text) if re.sub(r"[^a-z]", "", w.lower()) not in FUNCTION_WORDS or any(c.isdigit() for c in w)]
    return " ".join(out).strip(" .") or text


def rename_covid(text: str) -> str:
    """Thay tên gọi mới (COVID-19, SARS-CoV-2) bằng từ đã có trước đại dịch, giữ nguyên dạng câu."""
    return re.sub(r"\b(?:covid(?:[- ]?19)?|sars[- ]?cov[- ]?2|2019[- ]?ncov)\b", "coronavirus", text, flags=re.I)


# biến thể truy vấn sinh bằng luật; 2×2 trên TREC-COVID: {câu hỏi, từ khóa} × {COVID-19, coronavirus}
QUERY_RULES = {"Q-auto": keywordize, "Q-cov": rename_covid, "Q-autocov": lambda t: rename_covid(keywordize(t))}


def _grams(text, n=10, upto=80):
    w = re.findall(r"[a-z0-9]+", text.lower())[:upto]
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def clean_train(pack, ds, home=True):
    """Chống rò rỉ train → test, dùng chung cho mọi mô hình học trên `ds`. Trả về (truy vấn train giữ lại, tài liệu bị cấm, thống kê).

    Nhãn test chỉ được đọc để LOẠI dữ liệu train:
      (1) bỏ câu hỏi train có chung ít nhất một bài đúng với câu hỏi test (thường là cùng câu hỏi được diễn đạt lại);
      (2) cấm mọi bài đúng của test, dù làm mẫu đúng hay mẫu sai;
      (3) cấm bài trùng văn bản (≥ 5 cụm 10 từ chung trong 80 từ đầu) với ứng viên của các bộ test khác.
    home=False: mô hình không được chấm trên test của chính `ds`, nên chỉ cần luật (3).
    """
    gold = set()
    if home:
        qt = next(p for r in pack.extra for p in [r.parent / "qrels_test" / f"{ds}__test.tsv"] if p.exists())
        gold = {l.split("\t")[1] for l in open(qt) if int(l.split("\t")[2]) > 0}
    rel, qs = pack.qrels(ds, "train"), pack.queries(ds, "train")
    keep = {q: t for q, t in qs.items() if not any(r > 0 and d in gold for d, r in rel.get(q, {}).items())}
    other = set()
    for o, _ in TEST_SETS + NEW_BIO + CONTROL:
        if o != ds and pack._path("corpus", f"{o}.jsonl").exists():
            for d in pack.corpus(o).values():
                other |= _grams(d.get("text") or "")
    dup = {i for i, d in pack.corpus(ds).items() if len(_grams(d.get("text") or "") & other) >= 5}
    return keep, gold | dup, {"train_queries_all": len(qs), "dropped_shared_gold": len(qs) - len(keep), "test_gold_docs": len(gold),
                              "cross_dataset_dups": len(dup)}


E2_VARIANTS = [("Q-kw", False), ("Q-qn", False), ("Q-q", True), ("Q-kw", True), ("Q-qn", True)]


def run_name(model: str, variant: str = "Q-q", meta: bool = False) -> str:
    s = model
    if variant != "Q-q":
        s += f".{variant}"
    if meta:
        s += ".M1"
    return s
