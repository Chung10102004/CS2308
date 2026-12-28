"""Huấn luyện cross-encoder cho báo cáo. Chạy được trên GPU (2×T4) hoặc CPU.

Nhánh (TUNE_JOBS="nhánh:seed,…"), cùng mô hình nền, số nhóm, siêu tham số, lịch học, bộ lọc rò rỉ và luôn lấy checkpoint cuối:
  bioq   BioASQ, câu hỏi đầy đủ                → medcpt_bioq_s<seed>
  biokw  BioASQ, cùng câu hỏi rút thành từ khóa → medcpt_biokw_s<seed>  (chỉ khác DẠNG truy vấn lúc học)
  finq   FiQA, câu hỏi đầy đủ                  → medcpt_finq_s<seed>   (chỉ khác NỘI DUNG dữ liệu)
  finnear, finfar, finrand   như finq, cùng câu hỏi và cùng bài đúng, nhưng bài sai lấy ở hạng BM25 1–50 (gần), 51–100 (xa), hoặc ngẫu nhiên ngoài top-100
  nfcite  NFCorpus: nhãn là liên kết trích dẫn, không phải câu trả lời; ứng viên BM25 như finq. Không chấm trên test của NFCorpus.
Hai nhánh tách tác động của tiền huấn luyện (TUNE_NAME=msmarco): cùng dữ liệu MS MARCO, cùng công thức, chỉ khác điểm khởi đầu:
  bert        BERT-base        → msmarco_bert_s<seed>
  pubmedbert  PubMedBERT, bản học từ tóm tắt PubMed       → msmarco_pubmedbert_s<seed>
  pubmedfull  PubMedBERT, bản học từ tóm tắt và toàn văn  → msmarco_pubmedfull_s<seed>      (bộ từ vựng trùng khít với MedCPT-CE)
Ra: out/runs/<bộ>/test/<tên>[.<biến thể>].trec, out/train_log_<tên>.json, out/latency_<tên>.jsonl
"""
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from .common import CONTROL, NEW_BIO, SMOKE, TEST_SETS, Pack, Timer, doc_text, clean_train, gpu_name, keywordize, ndcg10, out_dir, run_name, write_run

BASE = os.environ.get("TUNE_BASE", "ncbi/MedCPT-Cross-Encoder")
NAME = os.environ.get("TUNE_NAME", "medcpt")
ACC, LR, MAXLEN, TRAINLEN = 4, float(os.environ.get("TUNE_LR", "2e-5")), 512, 320
GROUPS, NEG = int(os.environ.get("BR_GROUPS", "5000")), 7      # số nhóm; mỗi nhóm 1 bài đúng + 7 bài sai từ BM25 top-100
SRC = {"bioq": "bioasq", "biokw": "bioasq", "finq": "fiqa", "finnear": "fiqa", "finfar": "fiqa", "finrand": "fiqa", "nfcite": "nfcorpus", "bert": "msmarco", "pubmedbert": "msmarco", "pubmedfull": "msmarco"}
BASES = {"bert": "google-bert/bert-base-uncased", "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
         "pubmedfull": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"}      # nhánh khác: BASE
MS_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/triples.train.small.tar.gz"
MS_SOURCE = os.environ.get("MS_SOURCE", "triples")             # triples | top50
MS_LINES, MS_GROUPS = 600_000, int(os.environ.get("MS_GROUPS", "256000"))      # đọc 600.000 bộ ba đầu; mỗi seed rút MS_GROUPS cặp
MS_BATCH, MS_MICRO, MS_LEN, MS_HELD = *((64, 32) if MS_SOURCE == "triples" else (16, 8)), 256, 500      # 128 đoạn văn mỗi bước, chia hai lô nhỏ; 500 truy vấn giữ lại để đo
REF = ("nboost/pt-bert-base-uncased-msmarco", "ncbi/MedCPT-Cross-Encoder")     # chấm trên cùng tập giữ lại để so
START, DEADLINE = time.time(), float(os.environ.get("TUNE_DEADLINE", "1e9"))      # giây
WINDOW = {"finnear": (0, 50), "finfar": (50, 100)}             # hạng BM25 của bài sai; finrand: ngoài top-100; nhánh khác: cả top-100
SETS = os.environ.get("TUNE_SETS", ",".join(d for d, _ in NEW_BIO + TEST_SETS + CONTROL)).split(",")


def windowed_groups(pack, ds, seed, arm):
    """Như make_groups, nhưng bài sai chỉ lấy trong một khoảng hạng. Các nhánh cùng seed có ĐÚNG cùng câu hỏi, bài đúng và thứ tự:
    chỉ giữ truy vấn đủ NEG bài sai ở cả hai khoảng, và dùng bộ sinh số riêng cho việc rút bài sai."""
    rng, pick = random.Random(seed), random.Random(1000 + seed)
    cand, rel, corpus = pack.run(ds, "train"), pack.qrels(ds, "train"), pack.corpus(ds)
    qs, bad, info = clean_train(pack, ds)
    per_q = []
    for qid, text in qs.items():
        top, r = [d for d, _ in cand.get(qid, [])], rel.get(qid, {})
        pos = [d for d in top if r.get(d, 0) > 0 and d not in bad]
        neg = {a: [d for d in top[lo:hi] if r.get(d, 0) <= 0 and d not in bad] for a, (lo, hi) in WINDOW.items()}
        if pos and min(map(len, neg.values())) >= NEG:
            rng.shuffle(pos)
            per_q.append([(text, p, neg[arm] if arm in WINDOW else {*top, *(d for d, v in r.items() if v > 0)}) for p in pos])
    rng.shuffle(per_q)
    flat, k = [], 0
    while len(flat) < GROUPS and any(len(p) > k for p in per_q):
        flat += [p[k] for p in per_q if len(p) > k]
        k += 1
    flat = flat[:GROUPS if not SMOKE else 24]
    rng.shuffle(flat)
    if arm not in WINDOW:                                       # finrand: rút trong kho, bỏ top-100 và bài đúng của chính câu hỏi
        ids = sorted(d for d in corpus if d not in bad)
        flat = [(t, p, [d for d in pick.sample(ids, NEG + 110) if d not in skip][:NEG]) for t, p, skip in flat]
    out = [(t, [doc_text(corpus[d]) for d in [p] + pick.sample(neg, NEG)]) for t, p, neg in flat]
    return out, {**info, "train_queries": len(per_q), "groups": len(out), "max_pos_per_query": k, "neg_ranks": WINDOW.get(arm, "ngoài top-100")}


def make_groups(pack, ds, seed, home=True):
    rng = random.Random(seed)
    cand, rel, corpus = pack.run(ds, "train"), pack.qrels(ds, "train"), pack.corpus(ds)
    qs, bad, info = clean_train(pack, ds, home)
    per_q = []
    for qid, text in qs.items():
        top = [d for d, _ in cand.get(qid, []) if d not in bad]
        r = rel.get(qid, {})
        pos = [d for d in top if r.get(d, 0) > 0]            # chỉ bài đúng nằm trong BM25 top-100 (đúng phân phối lúc rerank)
        neg = [d for d in top if r.get(d, 0) <= 0]
        if not pos or len(neg) < NEG:
            continue
        rng.shuffle(pos)
        per_q.append([(text, p, neg) for p in pos])
    rng.shuffle(per_q)
    flat, k = [], 0
    while len(flat) < GROUPS and any(len(p) > k for p in per_q):   # vòng tròn: mỗi truy vấn 1 bài đúng, rồi bài thứ 2, …
        flat += [p[k] for p in per_q if len(p) > k]
        k += 1
    flat = flat[:GROUPS if not SMOKE else 24]
    out = [(t, [doc_text(corpus[d]) for d in [p] + rng.sample(neg, NEG)]) for t, p, neg in flat]
    rng.shuffle(out)
    return out, {**info, "train_queries": len(per_q), "groups": len(out), "max_pos_per_query": k}


def triples():
    """Bộ ba huấn luyện chính thức của MS MARCO (triples.train.small: truy vấn, bài đúng, một bài sai lấy từ BM25 top-1000), đọc MS_LINES dòng đầu của luồng nén."""
    import tarfile
    import urllib.request
    for attempt in range(3):
        try:
            tf = tarfile.open(fileobj=urllib.request.urlopen(MS_URL, timeout=120), mode="r|gz")
            out = []
            for line in tf.extractfile(tf.next()):
                q, pos, neg = line.decode("utf-8").rstrip("\n").split("\t")
                out.append((q, [pos, neg]))
                if len(out) >= (MS_LINES if not SMOKE else 400):
                    return out
        except OSError as e:
            print("đọc lại MS MARCO:", e, flush=True)
            time.sleep(20)
    raise RuntimeError("không đọc được MS MARCO")


def msmarco_groups(seed):
    """Cặp (1 bài đúng, 1 bài sai) từ bộ ba chính thức. Trả thêm MS_HELD truy vấn giữ lại, mỗi truy vấn 1 bài đúng và 50 bài sai đứng đầu BM25.

    Lần chạy đầu lấy cả bài sai huấn luyện từ 50 bài đứng đầu BM25: bài đúng khi đó trùng từ với truy vấn ÍT hơn bài sai, nên mô hình học cách hạ điểm bài
    trùng từ và thua cả BM25 ở mọi bộ ngoài MS MARCO (report/paper/predictions.md)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = pq.ParquetFile(hf_hub_download("sentence-transformers/msmarco-bm25", "triplet-50/train-00000-of-00018.parquet", repo_type="dataset"))
    rows = next(f.iter_batches(MS_HELD if not SMOKE else 4)).to_pylist()
    held = [(r["query"], [r["positive"], *(r[f"negative_{j}"] for j in range(1, 51))]) for r in rows]
    seen, rng = {q for q, _ in held}, random.Random(seed)
    if MS_SOURCE == "top50":                                   # công thức lần đầu: 1 bài đúng + NEG bài sai trong 50 bài đứng đầu BM25
        rows = [r for i in range(2 if not SMOKE else 1) for r in pq.read_table(hf_hub_download("sentence-transformers/msmarco-bm25", f"triplet-50/train-{i:05d}-of-00018.parquet", repo_type="dataset")).to_pylist()]
        pool = [(r["query"], [r["positive"], *rng.sample([r[f"negative_{j}"] for j in range(1, 51)], NEG)]) for r in rows]
    else:
        pool = triples()
    train = [g for g in pool if g[0] not in seen]
    rng.shuffle(train)
    train = train[:MS_GROUPS if not SMOKE else 64]
    return train, held, {"source": MS_SOURCE, "pool": len(pool), "groups": len(train), "queries": len({q for q, _ in train}), "held": len(held)}


def held_mrr(ce, held):
    """MRR@10 của bài đúng (vị trí 0) giữa 50 bài sai; hòa điểm tính bất lợi cho mô hình."""
    out = []
    for q, docs in held:
        s = ce.score(q, docs, MS_LEN)
        r = sum(x >= s[0] for x in s[1:]) + 1
        out.append(1 / r if r <= 10 else 0.0)
    return sum(out) / len(out)


class CE:
    def __init__(self, dev, base=BASE, labels=1):
        """labels=None: giữ đầu ra của checkpoint (bản nboost có hai nhãn; điểm liên quan là nhãn cuối)."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dev, self.tok = dev, AutoTokenizer.from_pretrained(base)
        self.model = AutoModelForSequenceClassification.from_pretrained(base, **({"num_labels": labels} if labels else {})).to(dev)
        self.amp, self.kind = dev.startswith("cuda"), dev.split(":")[0]

    def group_loss(self, groups, maxlen):
        """Hàm mất mát trung bình trên nhiều nhóm cùng cỡ, tính trong một lượt."""
        e = self.tok([q for q, d in groups for _ in d], [x for _, d in groups for x in d], truncation="only_second", max_length=maxlen, padding=True, return_tensors="pt").to(self.dev)
        with torch.autocast(self.kind, dtype=torch.float16, enabled=self.amp):
            sc = self.model(**e).logits.float().view(len(groups), -1)
        return F.cross_entropy(sc, torch.zeros(len(groups), dtype=torch.long, device=self.dev))

    def logits(self, query, docs, maxlen):
        q = self.tok(query, add_special_tokens=False).input_ids
        if len(q) > 256:                                   # hồ sơ bệnh nhân dài: chừa chỗ cho tài liệu
            query = self.tok.decode(q[:256], skip_special_tokens=True)
        e = self.tok([query] * len(docs), docs, truncation="only_second", max_length=maxlen, padding=True, return_tensors="pt").to(self.dev)
        with torch.autocast(self.kind, dtype=torch.float16, enabled=self.amp):
            x = self.model(**e).logits.float()
        return x.view(-1) if x.shape[-1] == 1 else x[:, -1] - x[:, 0]

    @torch.inference_mode()
    def score(self, query, docs, maxlen=MAXLEN):
        self.model.eval()
        order, out = sorted(range(len(docs)), key=lambda i: -len(docs[i])), [0.0] * len(docs)
        bs = 64 if self.amp else 8
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            for i, v in zip(idx, self.logits(query, [docs[i] for i in idx], maxlen).tolist()):
                out[i] = v
        return out


def dev_score(ce, pack, n=60):
    qs, cand, corpus, rel = pack.queries("bioasq", "dev"), pack.run("bioasq", "dev"), pack.corpus("bioasq"), pack.qrels("bioasq", "dev")
    ids = [q for q in qs if cand.get(q)][:n if not SMOKE else 3]
    return ndcg10({q: rel[q] for q in ids}, {q: dict(zip([d for d, _ in cand[q]], ce.score(qs[q], [doc_text(corpus[d]) for d, _ in cand[q]], TRAINLEN))) for q in ids})


def pair_step(ces, now):
    """Gradient của một bước (MS_BATCH cặp chia thành lô nhỏ MS_MICRO). Có hai bản sao trên hai GPU thì mỗi bản tính một lô nhỏ rồi cộng gradient về bản đầu:
    đúng phép tính cộng dồn trên một GPU, chỉ nhanh hơn. Trả hàm mất mát của từng lô nhỏ (chưa đồng bộ GPU)."""
    ces[0].model.train()
    out = []
    for j, i in enumerate(range(0, len(now), MS_MICRO)):
        part, c = now[i:i + MS_MICRO], ces[j % len(ces)]
        loss = c.group_loss(part, MS_LEN)
        c.scaler.scale(loss * len(part) / len(now)).backward()
        out.append(loss.detach())
    for c in ces[1:]:
        for p, q in zip(ces[0].model.parameters(), c.model.parameters()):
            if q.grad is not None:
                p.grad = q.grad.to(p.device) if p.grad is None else p.grad.add_(q.grad.to(p.device, non_blocking=True))
                q.grad = None
    return out


@torch.no_grad()
def copy_weights(ces):
    for c in ces[1:]:
        for p, q in zip(ces[0].model.parameters(), c.model.parameters()):
            q.copy_(p, non_blocking=True)


def run_job(job):
    arm, seed = job.split(":")
    torch.manual_seed(int(seed))
    pack, out, name = Pack(), out_dir("ce_tune"), f"{NAME}_{arm}_s{seed}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ms, base = SRC[arm] == "msmarco", BASES.get(arm, BASE)
    ce, held = CE(dev, base), []
    ces = [ce]
    if ms and os.environ.get("TUNE_DP") and torch.cuda.device_count() > 1:      # một job dùng cả hai GPU
        ces.append(CE("cuda:1", base))
        copy_weights(ces)
    unk = [ce.tok.unk_token_id in ce.tok(x).input_ids for x in ("The DNA of COVID-19 patients", "What is Myocardial Infarction?")]
    if any(unk):                                                # tách từ sai (hoa/thường) làm hỏng mô hình mà không báo lỗi
        raise RuntimeError(f"tokenizer của {base} cho [UNK] trên câu thử")
    if ms:                                                      # cùng seed → hai nhánh học ĐÚNG cùng các nhóm, cùng thứ tự
        groups, held, info = msmarco_groups(int(seed))
    else:                                                       # cùng seed → bioq và biokw học ĐÚNG cùng các nhóm tài liệu
        groups, info = windowed_groups(pack, SRC[arm], int(seed), arm) if arm in WINDOW or arm == "finrand" else make_groups(pack, SRC[arm], int(seed), home=arm != "nfcite")
    if arm == "biokw":
        groups = [(keywordize(t), d) for t, d in groups]
    per = MS_BATCH if ms else ACC
    steps = math.ceil(len(groups) / per)
    opt = torch.optim.AdamW(ce.model.parameters(), lr=LR, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, .1 * steps), max(0.0, (steps - s) / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=ce.amp)
    for c in ces:
        c.scaler = scaler
        c.model.train()
    log = {"name": name, "config": {"base": base, "arm": arm, "groups": len(groups), "acc": per, "lr": LR, "warmup": .1, "train_len": MS_LEN if ms else TRAINLEN, "device": gpu_name()},
           "data": info, "examples": [g[0] for g in groups[:5]], "loss": [], "bioasq_dev": [dev_score(ce, pack)], **({"msmarco_held_mrr10": [held_mrr(ce, held)]} if ms else {})}
    print(name, info, "dev trước", log["bioasq_dev"], log["examples"][:2], flush=True)
    t0, acc = time.time(), []
    ce.model.train()
    for st in range(steps):
        now = groups[st * per:(st + 1) * per]
        now = sorted(now, key=lambda g: max(map(len, g[1]))) if ms else now      # xếp theo độ dài để lô nhỏ ít phần đệm; bước học không đổi
        if ms:
            acc += pair_step(ces, now)                          # một bước vẫn 128 đoạn văn, nhưng lô toàn bài dài không tràn 15 GB của T4
        for text, docs in [] if ms else now:
            loss = F.cross_entropy(ce.logits(text, docs, TRAINLEN)[None], torch.zeros(1, dtype=torch.long, device=dev)) / ACC
            scaler.scale(loss).backward()
            acc.append(loss.item() * ACC)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ce.model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sch.step()
        copy_weights(ces)
        if (st + 1) % (100 if ms else 25) == 0 or st + 1 == steps:
            log["loss"].append({"step": st + 1, "loss": sum(map(float, acc)) / len(acc), "sec": round(time.time() - t0)})
            print(name, f"{st + 1}/{steps}", log["loss"][-1], flush=True)
            acc = []
    log["bioasq_dev"].append(dev_score(ce, pack))
    if ms:
        log["msmarco_held_mrr10"].append(held_mrr(ce, held))
    log["seconds"], log["gpus"] = round(time.time() - t0), len(ces)
    save_log = lambda: (out / f"train_log_{name}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    save_log()
    print(name, "dev sau", log["bioasq_dev"], log.get("msmarco_held_mrr10"), flush=True)
    jobs = [(d, "Q-q") for d in SETS] + ([("trec-covid", "Q-kw"), ("trec-covid", "Q-qn")] if "trec-covid" in SETS else [])
    lat = open(out / f"latency_{name}.jsonl", "w")

    def test(ce, todo):
        while todo:
            ds, variant = todo.pop(0)
            if time.time() - START > DEADLINE:                  # quota GPU sắp hết: kết thúc bình thường để giữ những bộ đã chấm
                print("bỏ qua vì hết giờ:", ds, variant, flush=True)
                continue
            corpus, cand, qs, run, t1, rn = pack.corpus(ds), pack.run(ds, "test"), pack.queries(ds, "test", variant), {}, time.time(), run_name(name, variant)
            for q, text in qs.items():
                dids = [d for d, _ in cand.get(q, [])]
                if dids:
                    with Timer() as t:
                        run[q] = dict(zip(dids, ce.score(text, [doc_text(corpus[d]) for d in dids])))
                    lat.write(json.dumps({"model": name, "ds": ds, "variant": rn, "qid": q, "n_docs": len(dids), "ms": round(t.ms, 1), "device": gpu_name()}) + "\n")
            write_run(out / "runs" / ds / "test" / f"{rn}.trec", run, rn)
            print(f"{rn:24s} {ds:13s} {len(run):4d} truy vấn {time.time() - t1:6.0f}s", flush=True)
    with ThreadPoolExecutor(len(ces)) as ex:                    # hai GPU: hai luồng cùng rút việc từ một danh sách
        list(ex.map(lambda c: test(c, jobs), ces))
    if job == "bert:0":                                         # hai mô hình công khai trên cùng tập giữ lại; làm sau cùng để lỗi ở đây không làm mất mô hình
        for ref in REF:
            log.setdefault("held_ref", {})[ref] = held_mrr(CE(dev, ref, labels=None), held)
            save_log()
            torch.cuda.empty_cache()
    (out / f"DONE_{name}").write_text("ok")


def main():
    dp = bool(os.environ.get("TUNE_DP"))                        # mỗi job dùng mọi GPU, thay vì mỗi GPU một job
    jobs, n, running, bad = os.environ["TUNE_JOBS"].split(","), 1 if dp else max(1, torch.cuda.device_count()), {}, []
    out_dir("ce_tune")
    while jobs or running:
        for g in range(n):
            if g not in running and jobs:
                j = jobs.pop(0)
                running[g] = (j, subprocess.Popen([sys.executable, "-c", f"import sys; sys.path[:0]={sys.path[:1]!r}; from src.kaggle_tasks import ce_tune as c; c.run_job({j!r})"],
                                                  env={**os.environ, **({"CUDA_VISIBLE_DEVICES": str(g)} if torch.cuda.is_available() and not dp else {})}))
        time.sleep(3)
        for g, (j, p) in list(running.items()):
            if p.poll() is not None:
                bad += [j] if p.returncode else []
                del running[g]
    if bad:
        raise SystemExit(f"Job lỗi: {bad}")


if __name__ == "__main__":
    main()
