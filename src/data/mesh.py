"""Từ điển MeSH 2026 (NLM): (1) đo mật độ thuật ngữ y sinh của từng bộ; (2) thay thuật ngữ trong truy vấn bằng đồng nghĩa;
(3) cắt truy vấn lâm sàng thành từng phần (hàm `clinical`), để biết mô hình dựa vào phần nào.

Đồng nghĩa chỉ lấy trong khái niệm ưu tiên (PreferredConcept) của cùng một mục MeSH, nên giữ nguyên nghĩa; không dùng LLM.
Phép đo mật độ và phép cắt truy vấn (1, 3) thì nhận MỌI thuật ngữ của mục, vì tên thường gọi như "cancer" nằm ở khái niệm không ưu tiên.
Chạy: python -m src.data.mesh   → data/pack2/pack2/queries/<bộ>__test__Q-syn.jsonl, results/paper/mesh.json
"""
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

from ..eval import paper as P
from ..kaggle_tasks.common import Pack, doc_text
from ..utils.paths import ROOT

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
BRANCH = ("A", "B", "C", "D", "E01", "E02", "E03", "E04", "F03")   # giải phẫu, sinh vật, bệnh, hóa chất/thuốc, chẩn đoán/điều trị, rối loạn tâm thần
GENERIC = {"humans", "human", "men", "women", "animals", "population", "groups", "solutions", "gold", "lead", "air", "water", "plants", "tin", "iron",
           "gas", "oil", "face", "hand", "back", "head", "foot", "disease", "diseases", "syndrome", "therapeutics", "diagnosis", "treatment", "therapy", "animal", "death", "drug", "drugs", "adult", "child", "children", "infant", "patient", "patients"}
NMAX = 7


def norm_tok(t):
    return t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t


MESH = ROOT / "data/raw/mesh"


@lru_cache(None)
def descriptors():
    """(mục → nhánh cây và thuật ngữ của khái niệm ưu tiên,  mục → thuật ngữ của các khái niệm khác), đọc desc2026.gz của NLM một lần rồi lưu lại."""
    f, g = MESH / "mesh2026.json", MESH / "mesh2026_other.json"
    if not (f.exists() and g.exists()):
        import gzip
        import xml.etree.ElementTree as ET
        main_, other = {}, {}
        with gzip.open(MESH / "desc2026.gz") as z:
            for _, e in ET.iterparse(z):
                if e.tag != "DescriptorRecord":
                    continue
                h, terms = e.findtext("DescriptorName/String"), {"Y": [], "N": []}
                for c in e.iterfind("ConceptList/Concept"):
                    terms[c.get("PreferredConceptYN")] += [[x.findtext("String"), x.get("LexicalTag"), x.get("IsPermutedTermYN")] for x in c.iterfind("TermList/Term")]
                main_[h] = {"tree": [x.text for x in e.iterfind("TreeNumberList/TreeNumber")], "terms": terms["Y"]}
                if terms["N"]:
                    other[h] = [x[0] for x in terms["N"]]
                e.clear()
        f.write_text(json.dumps(main_))
        g.write_text(json.dumps(other))
    return json.loads(f.read_text()), json.loads(g.read_text())


@lru_cache(None)
def lexicon(full=False):
    """chuỗi token chuẩn hóa → mục MeSH;  mục → [(thuật ngữ, là hoán vị/số nhiều?)]. full: thêm thuật ngữ của khái niệm không ưu tiên."""
    M, more = descriptors()
    more = more if full else {}
    lex, syn = {}, {}
    for h, r in M.items():
        if not any(t.startswith(BRANCH) for t in r["tree"]):
            continue
        syn[h] = [t for t, tag, perm in r["terms"] if perm == "N" and "," not in t and tag not in ("ABB", "ABX")]

    def add(h, terms):
        for t in terms:
            if "," in t:
                continue
            k = tuple(norm_tok(x) for x in TOKEN.findall(t.lower()))
            if k and len(k) <= NMAX and not (len(k) == 1 and (len(k[0]) < 4 or t.lower() in GENERIC or k[0] in GENERIC)):
                lex.setdefault(k, h)
    for h in syn:
        add(h, [t for t, _, _ in M[h]["terms"]])
    for h in syn:                                             # sau, để thuật ngữ ưu tiên luôn được giữ khi trùng chuỗi
        add(h, more.get(h, []))
    return lex, syn


def match(text, full=True):
    """Khớp dài nhất từ trái sang: [(đầu, cuối theo ký tự, mục MeSH, số token)]"""
    lex, _ = lexicon(full)
    ms = list(TOKEN.finditer(text.lower()))
    tk = [norm_tok(m[0]) for m in ms]
    i, out = 0, []
    while i < len(tk):
        for n in range(min(NMAX, len(tk) - i), 0, -1):
            h = lex.get(tuple(tk[i:i + n]))
            if h:
                out.append((ms[i].start(), ms[i + n - 1].end(), h, n))
                i += n
                break
        else:
            i += 1
    return out, len(tk)


def swap(text):
    """Thay mọi thuật ngữ có đồng nghĩa khác hẳn (Jaccard token ≤ 1/3) bằng đồng nghĩa ít trùng từ nhất. → (truy vấn mới, [(cũ, mới)])"""
    _, syn = lexicon()
    ms, _ = match(text, full=False)
    ch, out, last = [], "", 0
    for a, b, h, _ in ms:
        old = {norm_tok(x) for x in TOKEN.findall(text[a:b].lower())}
        best = None
        for s in syn[h]:
            new = {norm_tok(x) for x in TOKEN.findall(s.lower())}
            j = len(old & new) / len(old | new)
            squash = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
            if SequenceMatcher(None, squash(text[a:b]), squash(s)).ratio() > .75:      # biến thể chính tả, không phải đồng nghĩa
                continue
            if j <= 1 / 3 and (best is None or (j, len(s)) < best[0]):
                best = ((j, len(s)), s)
        if best:
            s = best[1] if best[1].isupper() or any(c.isdigit() for c in best[1]) else best[1].lower()
            out += text[last:a] + s
            last = b
            ch.append((text[a:b], s))
    return out + text[last:], ch


def parts(ds, text):
    """Các bản rút gọn của một truy vấn lâm sàng, sinh bằng luật.

    Q-term  chỉ giữ thuật ngữ MeSH, theo thứ tự xuất hiện (bỏ câu chữ, phủ định, tuổi, giới, số đo)
    Q-mesh  bản đầu của Q-term, bộ khớp chỉ biết thuật ngữ của khái niệm ưu tiên nên sót tên thường gọi như "breast cancer"
    Q-need  OHSUMED: chỉ nhu cầu thông tin của bác sĩ (phần sau), bỏ mô tả bệnh nhân (phần trước)
    Q-lead  TREC-CT: chỉ câu đầu của hồ sơ
    """
    out = {k: ", ".join(dict.fromkeys(text[a:b].lower() for a, b, _, _ in match(text, full)[0])) for k, full in (("Q-term", True), ("Q-mesh", False))}
    if ds == "ohsumed":
        out["Q-need"] = re.split(r"(?<!vs)\. ", text.rstrip(" ."))[-1]
    else:
        out["Q-lead"] = re.split(r"(?<=[a-z0-9)\]])[.?!]\s+(?=[A-Z])", text)[0].rstrip(" .") + "."
    return {k: v for k, v in out.items() if v.strip()}


def clinical():
    """Ghi các bản rút gọn của OHSUMED và TREC-CT (truy vấn không có thuật ngữ nào thì không có bản Q-term)."""
    pk = Pack()
    for ds in ("ohsumed", "trec-ct"):
        rows = defaultdict(list)
        for q, t in pk.queries(ds, "test").items():
            for k, v in parts(ds, t).items():
                rows[k].append({"qid": q, "text": v})
        for k, v in rows.items():
            with open(ROOT / "data/pack2/pack2/queries" / f"{ds}__test__{k}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in v)
            print(ds, k, len(v), "truy vấn, trung vị", int(np.median([len(r["text"].split()) for r in v])), "từ")


def main():
    pk, res = Pack(), {"density": {}, "swap": {}}
    rng = np.random.default_rng(0)
    for ds in P.BIO + P.CTRL:
        try:
            qs, corp = pk.queries(ds, "test"), pk.corpus(ds)
        except FileNotFoundError:
            continue
        ids = sorted({d for v in P.bm25_rank(ds).values() for d in v} & set(corp))
        docs = [doc_text(corp[d]) for d in rng.choice(ids, min(1500, len(ids)), replace=False)]
        cov = lambda T: float(100 * np.mean([sum(m[3] for m in r) / max(n, 1) for r, n in map(match, T)]))
        res["density"][ds] = {"query": cov(qs.values()), "query_any": float(100 * np.mean([bool(match(t)[0]) for t in qs.values()])), "doc": cov(docs)}
        if ds in P.BIO:
            rows, ex = [], []
            for q, t in qs.items():
                new, ch = swap(t)
                if ch:
                    rows.append({"qid": q, "text": new})
                    ex.append((t, new))
            with open(ROOT / "data/pack2/pack2/queries" / f"{ds}__test__Q-syn.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            res["swap"][ds] = {"changed": len(rows), "total": len(qs), "examples": ex[:6]}
        print(ds, {k: round(v, 1) for k, v in res["density"][ds].items()}, res["swap"].get(ds, {}).get("changed"), flush=True)
    P.dump("mesh", res)
    clinical()


if __name__ == "__main__":
    main()
