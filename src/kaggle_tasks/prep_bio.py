"""Chuẩn bị gói dữ liệu mở rộng (chạy trên Kaggle CPU): 3 bộ y sinh mới + 2 bộ đối chứng ngoài y sinh, BM25 top-100.

Y sinh:    bioasq   — câu hỏi chuyên gia BioASQ → abstract PubMed (enelpol/rag-mini-bioasq; train/dev/test)
           trec-ct  — hồ sơ bệnh nhân → thử nghiệm lâm sàng (TREC Clinical Trials 2021 + 2022, nhãn NIST 0/1/2)
           ohsumed  — câu hỏi lâm sàng của bác sĩ → MEDLINE 1988–91 (TREC-9 Filtering, nhãn người 1/2)
           (CUREv1 đã xét và loại: phần lớn nhãn trong qrels ghi "judge": "model" — LLM chấm)
Đối chứng: fiqa (tài chính; có train để fine-tune đối chứng); trung lập: scidocs (khoa học, chủ yếu ngoài y sinh), nq (bách khoa)

Ra (cùng bố cục với data/kaggle_pack): out/pack2/{corpus,queries,runs,qrels}/, vocab.txt, stats.json, PACK2_MANIFEST.json
Nhãn test để riêng ở out/qrels_test/ — các task suy luận/huấn luyện không đọc thư mục này.
"""
import csv
import glob
import io
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import requests

from .common import Pack, out_dir

HF = "https://huggingface.co/datasets"
UKP = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
CT_PARTS = [f"https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part{i}.zip" for i in range(1, 6)]
DEPTH, SEED = 100, 13
N_TEST = {"bioasq": 400, "fiqa": 300, "scidocs": 300}
N_TRAIN_FIQA, N_DEV = 5500, 150
TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
OHSU = "https://trec.nist.gov/data/filtering/t9.filtering.tar.gz"
TMP = Path("/kaggle/tmp/prep") if Path("/kaggle").exists() else Path("/tmp/prep")


def fetch(url, tries=5):
    for i in range(tries):
        try:
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            return r.content
        except Exception as e:  # mạng chập chờn: thử lại
            err = e
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"Không tải được {url}: {err}")


def fetch_curl(url):
    """trec-cds.org trả 406 cho thư viện requests nhưng phục vụ curl bình thường."""
    return subprocess.run(["curl", "-fsSL", "--retry", "5", url], check=True, capture_output=True).stdout


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


# ------------------------------------------------------------------ các bộ dữ liệu: trả về (corpus, splits)
# corpus: {docid: (title, text)}; splits: {split: ({qid: text}, {qid: {docid: rel}})}
def near_dups(train_q: dict, test_texts: list, thr=0.9):
    from sklearn.feature_extraction.text import TfidfVectorizer
    ids = list(train_q)
    v = TfidfVectorizer().fit([train_q[i] for i in ids] + test_texts)
    S = (v.transform([train_q[i] for i in ids]) @ v.transform(test_texts).T).max(axis=1).toarray().ravel()
    return {i for i, s in zip(ids, S) if s > thr}


def bioasq():
    import pandas as pd
    base = f"{HF}/enelpol/rag-mini-bioasq/resolve/main"
    rd = lambda p: pd.read_parquet(io.BytesIO(fetch(f"{base}/{p}-00000-of-00001.parquet")))
    corpus = {}
    for s in ("train", "test"):
        for r in rd(f"text-corpus/{s}").itertuples():
            t = clean(str(r.passage))
            if t and t.lower() != "nan":
                corpus[str(r.id)] = ("", t)
    out = {}
    for s in ("train", "test"):
        d = rd(f"question-answer-passages/{s}")
        q = {f"b{r.id}": clean(r.question) for r in d.itertuples()}
        rel = {f"b{r.id}": {str(x): 1 for x in r.relevant_passage_ids if str(x) in corpus} for r in d.itertuples()}
        out[s] = ({k: v for k, v in q.items() if rel[k]}, {k: v for k, v in rel.items() if v})
    rng = random.Random(SEED)
    keep = sorted(rng.sample(sorted(out["test"][0]), N_TEST["bioasq"]))
    full_test = list(out["test"][0].values())
    dup = near_dups(out["train"][0], full_test)
    tr = [q for q in sorted(out["train"][0]) if q not in dup]
    dev = set(rng.sample(tr, N_DEV))
    pick = lambda s, ids: ({i: out[s][0][i] for i in ids}, {i: out[s][1][i] for i in ids})
    return corpus, {"test": pick("test", keep), "dev": pick("train", sorted(dev)),
                    "train": pick("train", [q for q in tr if q not in dev])}, {"near_dup_removed": len(dup)}


def _parse_ct(blob):
    r = ET.fromstring(blob)
    g = lambda p: clean(" ".join("".join(e.itertext()) for e in r.findall(p)))
    nct = g("id_info/nct_id")
    summ = " ".join(g("brief_summary/textblock").split()[:120])
    text = (f"Conditions: {'; '.join(clean(''.join(e.itertext())) for e in r.findall('condition'))}. "
            f"Gender: {g('eligibility/gender')}. Age: {g('eligibility/minimum_age')} to {g('eligibility/maximum_age')}. "
            f"Summary: {summ} Eligibility: {g('eligibility/criteria/textblock')}")
    full = f"{text} {g('detailed_description/textblock')}"
    return nct, g("brief_title"), text, full


def _ct_part(path):
    out = []
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith(".xml"):
                try:
                    out.append(_parse_ct(z.read(n)))
                except ET.ParseError:
                    pass
    return out


def trec_ct():
    d = TMP / "ct"
    d.mkdir(parents=True, exist_ok=True)

    def dl(u):
        p = d / u.rsplit("/", 1)[1]
        if not p.exists():
            subprocess.run(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", str(p), u], check=True)
        return p
    with ThreadPoolExecutor(5) as ex:
        paths = list(ex.map(dl, CT_PARTS))
    corpus, index_text = {}, {}
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex:
        for part in ex.map(_ct_part, paths):
            for nct, title, text, full in part:
                corpus[nct] = (title, text)
                index_text[nct] = f"{title}\n{full}"
    qs, rel = {}, {}
    for y in (2021, 2022):
        root = ET.fromstring(fetch_curl(f"https://www.trec-cds.org/topics{y}.xml"))
        for t in root.iter("topic"):
            qs[f"{y}-{t.get('number')}"] = clean("".join(t.itertext()))
        for line in fetch_curl(f"https://trec.nist.gov/data/trials/qrels{y}.txt").decode().splitlines():
            if line.strip():
                q, _, did, r = line.split()
                rel.setdefault(f"{y}-{q}", {})[did] = int(r)
    qs = {q: t for q, t in qs.items() if any(v > 0 for v in rel.get(q, {}).values())}
    return corpus, {"test": (qs, {q: rel[q] for q in qs})}, {"index_text": index_text}


def ohsumed():
    p = TMP / "t9.tgz"
    p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sSL", "--retry", "5", "-o", str(p), OHSU], check=True)
    with tarfile.open(p) as t:
        rd = lambda n: t.extractfile(f"ohsu-trec/{n}").read().decode("latin-1")
        docs, topics, qr = rd("trec9-test/ohsumed.88-91"), rd("trec9-train/query.ohsu.1-63"), rd("trec9-test/qrels.ohsu.88-91")
    corpus = {}
    for rec in re.split(r"(?m)^\.I \d+\s*$", docs)[1:]:
        f = {m[0]: clean(m[1]) for m in re.findall(r"(?ms)^\.([USMTPWA])[ \t]*\n(.*?)(?=^\.[USMTPWA][ \t]*$|\Z)", rec)}
        if f.get("U"):
            corpus[f["U"]] = (f.get("T", ""), f.get("W", ""))
    qs = {}
    for m in re.finditer(r"<num> Number: (\S+)\s*<title>(.*?)<desc> Description:(.*?)</top>", topics, flags=re.S):
        qs[m[1]] = f"{clean(m[2])}. {clean(m[3])}"
    rel = defaultdict(dict)
    for line in qr.splitlines():
        if line.strip():
            q, d, r = line.split()[:3]
            rel[q][d] = int(r)
    qs = {q: t for q, t in qs.items() if rel.get(q)}
    return corpus, {"test": (qs, {q: rel[q] for q in qs})}, {
        "no_abstract": round(sum(not x for _, x in corpus.values()) / len(corpus), 4)}


def beir(ds, with_train=False):
    z = zipfile.ZipFile(io.BytesIO(fetch(f"{UKP}/{ds}.zip")))
    rd = lambda n: (json.loads(l) for l in io.TextIOWrapper(z.open(f"{ds}/{n}"), encoding="utf-8") if l.strip())
    corpus = {str(r["_id"]): (clean(r.get("title")), clean(r.get("text"))) for r in rd("corpus.jsonl")}
    q = {str(r["_id"]): clean(r["text"]) for r in rd("queries.jsonl")}

    def qrels(split):
        o = defaultdict(dict)
        for r in csv.DictReader(io.TextIOWrapper(z.open(f"{ds}/qrels/{split}.tsv"), encoding="utf-8"), delimiter="\t"):
            o[r["query-id"]][r["corpus-id"]] = int(r["score"])
        return {k: v for k, v in o.items() if any(x > 0 for x in v.values())}
    rng = random.Random(SEED)
    te = qrels("test")
    keep = sorted(rng.sample(sorted(te), min(N_TEST[ds], len(te))))
    out = {"test": ({i: q[i] for i in keep}, {i: te[i] for i in keep})}
    info = {}
    if with_train:
        tr = qrels("train")
        dup = near_dups({i: q[i] for i in tr}, [q[i] for i in te])
        ids = rng.sample(sorted(set(tr) - dup), min(N_TRAIN_FIQA, len(set(tr) - dup)))
        out["train"] = ({i: q[i] for i in ids}, {i: tr[i] for i in ids})
        info["near_dup_removed"] = len(dup)
    return corpus, out, info


# ------------------------------------------------------------------ BM25 (Lucene, cấu hình "flat" như BEIR/Pyserini)
def setup_pyserini():
    if subprocess.run("java -version 2>&1 | grep -q '\"21'", shell=True).returncode != 0:
        subprocess.run("apt-get update -qq; apt-get install -y -qq openjdk-21-jdk-headless", shell=True, check=True)
    home = sorted(glob.glob("/usr/lib/jvm/java-21*"))[0]
    os.environ["JAVA_HOME"] = home
    os.environ["PATH"] = f"{home}/bin:" + os.environ["PATH"]
    os.environ["JVM_PATH"] = f"{home}/lib/server/libjvm.so"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyserini==2.4.0"], check=True)


def bm25(name, docs: dict, queries: dict):
    col, idx = TMP / f"col_{name}", TMP / f"idx_{name}"
    col.mkdir(parents=True, exist_ok=True)
    with open(col / "docs.jsonl", "w", encoding="utf-8") as f:
        for d, t in docs.items():
            f.write(json.dumps({"id": d, "contents": t}, ensure_ascii=False) + "\n")
    subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection", "--input", str(col),
                    "--index", str(idx), "--generator", "DefaultLuceneDocumentGenerator", "--threads", "4"],
                   check=True, stdout=subprocess.DEVNULL)
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(str(idx))
    ids = list(queries)
    hits = s.batch_search([queries[q] for q in ids], ids, k=DEPTH, threads=4)
    return {q: [(h.docid, float(h.score)) for h in hits[q]] for q in ids}


def nq():
    """Natural Questions (BEIR) — bộ trung lập: không thuộc miền của nhánh tinh chỉnh nào. Dùng index flat dựng sẵn của Pyserini."""
    import pandas as pd
    from pyserini.search.lucene import LuceneSearcher
    q = pd.read_parquet(io.BytesIO(fetch(f"{HF}/BeIR/nq/resolve/main/queries/queries-00000-of-00001.parquet")))
    q = {str(a): clean(b) for a, b in zip(q["_id"], q["text"])}
    rel = defaultdict(dict)
    for r in csv.DictReader(io.StringIO(fetch(f"{HF}/BeIR/nq-qrels/resolve/main/test.tsv").decode()), delimiter="\t"):
        if int(r["score"]) > 0:
            rel[r["query-id"]][r["corpus-id"]] = int(r["score"])
    keep = sorted(random.Random(SEED).sample(sorted(rel), 300))
    s = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-nq.flat")
    hits = s.batch_search([q[i] for i in keep], keep, k=DEPTH, threads=4)
    corpus = {}
    for h in {x.docid for v in hits.values() for x in v}:
        d = json.loads(s.doc(h).raw())
        corpus[h] = (clean(d.get("title")), clean(d.get("text")))
    run = {i: [(h.docid, float(h.score)) for h in hits[i]] for i in keep}
    return corpus, {"test": ({i: q[i] for i in keep}, {i: rel[i] for i in keep})}, {"run": run, "corpus_size": s.num_docs}


LOADERS = {"nq": nq, "bioasq": bioasq, "ohsumed": ohsumed, "fiqa": lambda: beir("fiqa", True), "scidocs": lambda: beir("scidocs"),
           "trec-ct": trec_ct}


def build(name):
    """Một bộ: tải → BM25 → ghi gói. Trả về (manifest, thống kê, bảng đếm từ). Chạy trong tiến trình riêng."""
    out = out_dir("prep_bio")
    P2, QT, t0 = out / "pack2", out / "qrels_test", time.time()
    corpus, splits, info = LOADERS[name]()
    print(f"{name}: đọc xong {time.time() - t0:.0f}s", flush=True)
    idx_text = info.pop("index_text", None) or {d: f"{t}\n{x}".strip() for d, (t, x) in corpus.items()}
    run = info.pop("run", None) or bm25(name, idx_text, {q: t for s in splits.values() for q, t in s[0].items()})
    need, runs, vocab, stats = set(), [], Counter(), {}
    for sp, (qs, rel) in splits.items():
        with open(P2 / "queries" / f"{name}__{sp}__Q-q.jsonl", "w", encoding="utf-8") as f:
            for q, t in qs.items():
                f.write(json.dumps({"qid": q, "text": t}, ensure_ascii=False) + "\n")
                vocab.update(TOKEN.findall(t.lower()))
        with open(P2 / "runs" / f"{name}__{sp}.trec", "w") as f:
            for q in qs:
                for r, (d, s) in enumerate(run[q], 1):
                    f.write(f"{q} Q0 {d} {r} {s:.6f} bm25\n")
                    need.add(d)
        with open((QT if sp == "test" else P2 / "qrels") / f"{name}__{sp}.tsv", "w") as f:
            for q, v in rel.items():
                for d, r in v.items():
                    f.write(f"{q}\t{d}\t{r}\n")
                    if sp != "test" and r > 0 and d in corpus:
                        need.add(d)
        runs.append(f"{name}__{sp}")
        pos = [{d for d, r in rel[q].items() if r > 0} for q in qs]
        rec = [len(p & {d for d, _ in run[q]}) / len(p) for q, p in zip(qs, pos)]
        stats[f"{name}__{sp}"] = {"queries": len(qs), "corpus": info.get("corpus_size", len(corpus)), "rel_per_q": sum(map(len, pos)) / len(pos),
                                  "recall100": sum(rec) / len(rec), "no_hits": sum(not run[q] for q in qs),
                                  "q_words": sum(len(t.split()) for t in qs.values()) / len(qs)}
        print(name, sp, stats[f"{name}__{sp}"], flush=True)
    with open(P2 / "corpus" / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for d in sorted(need):
            t, x = corpus[d]
            f.write(json.dumps({"docid": d, "title": t, "text": x}, ensure_ascii=False) + "\n")
            vocab.update(TOKEN.findall(f"{t} {x}".lower()))
    stats[name] = {"info": info, "docs_in_pack": len(need), "seconds": round(time.time() - t0)}
    return name, {"runs": runs}, stats, vocab


SETS = os.environ.get("PREP_SETS", "bioasq,ohsumed,fiqa,scidocs,trec-ct").split(",")


def main():
    out = out_dir("prep_bio")
    P2, QT = out / "pack2", out / "qrels_test"
    for d in ("corpus", "queries", "runs", "qrels"):
        (P2 / d).mkdir(parents=True, exist_ok=True)
    QT.mkdir(parents=True, exist_ok=True)
    setup_pyserini()
    vocab, stats, man = Counter(), {}, {"datasets": {}}
    code = f"import sys, pickle; sys.path[:0]={sys.path[:1]!r}; from src.kaggle_tasks import prep_bio as p; pickle.dump(p.build(sys.argv[1]), open(sys.argv[2], 'wb'))"
    TMP.mkdir(parents=True, exist_ok=True)
    procs = {n: subprocess.Popen([sys.executable, "-c", code, n, str(TMP / f"{n}.pkl")]) for n in SETS}
    bad = [n for n, p in procs.items() if p.wait()]
    if bad:
        raise SystemExit(f"Bộ dữ liệu lỗi: {bad}")
    for n in SETS:
        name, m, st, v = pickle.load(open(TMP / f"{n}.pkl", "rb"))
        man["datasets"][name] = m
        stats.update(st)
        vocab.update(v)
    old = (Pack().root / "vocab.txt").read_text(encoding="utf-8").split("\n")
    seen = set(old)
    new = [w for w, _ in vocab.most_common() if w not in seen][:250_000]
    (P2 / "vocab.txt").write_text("\n".join(old + new), encoding="utf-8")
    stats["vocab"] = {"old": len(old), "new": len(new)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    (P2 / "PACK2_MANIFEST.json").write_text(json.dumps(man, indent=1))
    print("XONG", stats["vocab"], flush=True)


if __name__ == "__main__":
    main()
