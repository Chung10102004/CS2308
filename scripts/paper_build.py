"""Bảng LaTeX song ngữ của báo cáo. Đọc results/paper/*.json, ghi report/paper/tables/ (Việt) và report/paper/en/tables/ (Anh).

  python scripts/paper_build.py
Hai bản dùng cùng một nguồn số; chỉ nhãn chữ và dấu thập phân khác nhau.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.eval import paper as P  # noqa: E402
from src.eval import published as PUB  # noqa: E402
from src.eval.significance import holm  # noqa: E402
import paper_core  # noqa: E402,F401  (đăng ký q4b_old)

VI = True
L = {n: P.load(n) for n in ("main", "core", "polarity", "lstm", "labels", "cost", "mesh", "regress")}
NAME_EN = {"lstm": "BiLSTM-ESIM (original)", "lstm_ctrl": "BiLSTM-ESIM (old sampling)", "lstm_pool": "BiLSTM-ESIM (fixed sampling)", "lstm_bio": "BiLSTM-ESIM (BioASQ)",
           "bioq": "MedCPT-CE + BioASQ questions", "biokw": "MedCPT-CE + BioASQ keywords", "finq": "MedCPT-CE + FiQA questions"}


def t(vi, en):
    return vi if VI else en


def name(s):
    n = P.SYS[s][0]
    return (n if VI else NAME_EN.get(s, n)).replace("−", "$-$")


def f(x, nd=1, sign=False):
    if x is None:
        return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("+-")
    return (s.replace(".", "{,}") if VI else s).replace("-", "$-$").replace("+", "$+$")


def n0(x):
    return f"{x:,}".replace(",", "." if VI else "{,}")


def pv(p):
    return f"$<${f(.001, 3)}" if p < .001 else f(p, 3)


SEP = lambda: ";" if VI else ","          # tiếng Việt dùng dấu phẩy thập phân nên ngăn hai đầu KTC bằng dấu chấm phẩy


def ci(r, nd=1):
    return f"{f(r['delta'], nd, True)} [{f(r['lo'], nd)}{SEP()} {f(r['hi'], nd)}]"


def star(r, k="p_holm"):
    p = r.get(k)
    return "\\sig" if p is not None and p < .05 else ""


APPENDIX = {"inputs", "overlap", "sat", "pairs", "cases", "api", "e0", "leak", "labels", "cost", "reversal", "lstm", "lstm_sampling", "h1sets_all", "form", "rewrites", "grades", "fulltext", "docfmt", "steps", "labelcheck", "depth"}      # phụ lục in một cột, bảng đặt đúng chỗ gọi


def tab(fn, spec, head, rows, caption, label, wide=False, note=None):
    app = fn in APPENDIX
    env, w, pos = ("table", "\\textwidth", "!tp" if fn == "cases" else "H") if app else ("table*", "\\textwidth", "t") if wide else ("table", "\\columnwidth", "t")
    body = "\n".join(r if r.startswith("\\midrule") else r + r" \\" for r in rows)
    d = ROOT / "report/paper" / ("" if VI else "en") / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{fn}.tex").write_text(
        f"% Sinh bởi scripts/paper_build.py — không sửa tay\n\\begin{{{env}}}[{pos}]\n\\centering\\small\\setlength{{\\tabcolsep}}{{4pt}}\n\\caption{{{caption}}}\n\\label{{tab:{label}}}\n"
        f"\\resizebox{{\\ifdim\\width>{w}{w}\\else\\width\\fi}}{{!}}{{%\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}\n"
        + (f"\\par\\vspace{{2pt}}\\begin{{minipage}}{{{w}}}\\footnotesize {note}\\end{{minipage}}\n" if note else "") + f"\\end{{{env}}}\n", encoding="utf-8")


def data():
    st, c, D = json.loads((ROOT / "data/pack2/stats.json").read_text()), L["main"]["ceiling"], L["mesh"]["density"]
    info = {"bioasq": (t("Câu hỏi nghiên cứu", "Research questions"), t("Abstract PubMed", "PubMed abstracts"), 40221, t("Chuyên gia BioASQ", "BioASQ experts")),
            "trec-covid": (t("Câu hỏi về đại dịch", "Pandemic questions"), "CORD-19", 171332, t("Người chấm TREC, 0/1/2", "TREC assessors, 0/1/2")),
            "ohsumed": (t("Mô tả bệnh nhân, câu hỏi", "Patient and question"), "MEDLINE 1988--91", 293856, t("Bác sĩ, 1/2", "Physicians, 1/2")),
            "trec-ct": (t("Hồ sơ bệnh nhân", "Patient records"), t("Thử nghiệm lâm sàng", "Clinical trials"), 375580, t("Người chấm TREC, 0/1/2", "TREC assessors, 0/1/2")),
            "scifact": (t("Mệnh đề khoa học", "Scientific claims"), t("Abstract y sinh", "Biomedical abstracts"), 5183, t("Chuyên gia, 0/1", "Experts, 0/1")),
            "nfcorpus": (t("Thẻ chủ đề, tiêu đề", "Topic tags, titles"), t("Bài PubMed", "PubMed articles"), 3633, t("Liên kết tự động, 1/2", "Automatic links, 1/2")),
            "fiqa": (t("Câu hỏi tài chính", "Finance questions"), t("Bài đăng diễn đàn", "Forum posts"), 57638, t("Người dùng, 0/1", "Users, 0/1")),
            "scidocs": (t("Tiêu đề bài báo", "Paper titles"), t("Abstract khoa học", "Scientific abstracts"), 25657, t("Trích dẫn, 0/1", "Citations, 0/1")),
            "nq": (t("Câu hỏi bách khoa", "General questions"), "Wikipedia", 2681468, t("Người chú thích, 0/1", "Annotators, 0/1"))}
    ql, rows = {"trec-covid": 10.6, "scifact": 12.5, "nfcorpus": 3.3}, []
    for ds in P.BIO + P.CTRL:
        if ds == P.CTRL[0]:
            rows.append("\\midrule")
        q, k, n, lab = info[ds]
        w = st[f"{ds}__test"]["q_words"] if f"{ds}__test" in st else ql[ds]
        rows.append(f"{P.DS_NAME[ds]} & {q} & {k} & {n0(n)} & {c[ds]['n_q']} & {f(w)} & {f(c[ds]['rel_per_q'])} & {f(D[ds]['query'])} & {f(D[ds]['doc'])} & {lab} & {f(c[ds]['recall100'])} & {f(c[ds]['oracle'])}")
    tab("data", "lllrrrrrrlrr", t(" & & & Số & Truy & Từ mỗi & Bài đúng & \\multicolumn{2}{c}{\\% từ là MeSH} & & & \\\\ Bộ & Truy vấn là & Kho & tài liệu & vấn & truy vấn & mỗi truy vấn & truy vấn & tài liệu & Nguồn nhãn & R@100 & Trần",
                                  " & & & & & Words & Relevant & \\multicolumn{2}{c}{\\% MeSH tokens} & & & \\\\ Dataset & Queries are & Collection & Documents & Queries & per query & per query & query & document & Label source & R@100 & Ceiling"), rows,
        t("Sáu bộ y sinh và ba bộ đối chứng (dưới vạch). \\emph{\\% từ là MeSH}: tỷ lệ token thuộc thuật ngữ y sinh trong bộ thuật ngữ y khoa MeSH 2026, đo trên mọi truy vấn và tối đa 1.500 tài liệu ứng viên mỗi bộ. \\emph{R@100}: phần bài đúng (\\%) nằm trong BM25 top-100. \\emph{Trần}: nDCG@10 của một reranker hoàn hảo trên top-100 đó. Với TREC-CT, ``bài đúng'' gồm cả thử nghiệm mà bệnh nhân bị loại (mức 1).",
          "Six biomedical datasets and three controls (below the rule). \\emph{\\% MeSH tokens}: share of tokens belonging to biomedical terms in the 2026 MeSH thesaurus, measured on all queries and at most 1,500 candidate documents per dataset. \\emph{R@100}: share of relevant documents (\\%) inside the BM25 top 100. \\emph{Ceiling}: nDCG@10 of a perfect reranker over that top 100. For TREC-CT, ``relevant'' includes trials from which the patient is excluded (grade 1)."), "data", wide=True)


def corpus():
    R = L["regress"]["describe"]
    rows = [f"{P.DS_NAME[d]} & {f(math.expm1(R[d]['q_len']))} & {f(math.exp(R[d]['doc_len']) - 1, 0)} & {f(R[d]['overlap_pos'], 2)} & {f(R[d]['overlap_neg'], 2)} & {f(R[d]['overlap_pos'] - R[d]['overlap_neg'], 2)}" for d in P.BIO]
    tab("corpus", "lrrrrr", t(" & Từ & Từ & \\multicolumn{3}{c}{Trùng từ với truy vấn} \\\\ Bộ & truy vấn & bài đúng & bài đúng & bài sai & chênh",
                               " & Query & Rel.\\ doc. & \\multicolumn{3}{c}{Overlap with query} \\\\ Dataset & words & words & rel. & non-rel. & gap"), rows,
        t("Đặc điểm ngữ liệu, tính trên ứng viên BM25 của các truy vấn có cả bài đúng và bài sai trong top-100. Trùng từ: tỷ lệ từ nội dung của truy vấn xuất hiện trong tài liệu. Độ dài là trung bình nhân.",
          "Corpus properties, computed on the BM25 candidates of queries with both relevant and non-relevant documents in the top 100. Overlap: share of the query's content words found in the document. Lengths are geometric means."), "corpus")


SIZE = {"bm25": "--", "lstm_bio": "--", "ltr": "--", "biencoder": "2$\\times$110 tr.", "medcpt": "110 tr.", "bert": "110 tr.", "biobert": "108 tr.", "electra": "110 tr.", "bge_base": "278 tr.", "bge_large": "560 tr.",
        "bge_m3": "568 tr.", "mxbai": "184 tr.", "monot5": "223 tr.", "q4b_old": "4,0 tỷ", "jev": "--", "gpt": "--"}      # đếm từ tệp trọng số công khai
ORDER = ["bm25", None, "lstm_bio", "ltr", "biencoder", None, "medcpt", "bert", "biobert", "electra", "bge_base", "bge_large", "bge_m3", "mxbai", "monot5", None, "q4b_old", "jev", "gpt"]


def main():
    C, cap, all_ = L["core"]["versus"], L["main"]["ceiling"], P.BIO + P.CTRL
    mean = lambda s, d: None if (m := paper_core.mat(d, s)) is None else 100 * m.mean()
    val = {(s, d): mean(s, d) for s in ORDER if s for d in all_}
    shown = [s for s in ORDER if s is None or any(val[s, d] is not None for d in P.BIO)]
    avg = lambda s, ds: None if any(val[s, d] is None for d in ds) else sum(val[s, d] for d in ds) / len(ds)
    best = {d: max(round(v, 1) for (s, x), v in val.items() if x == d and v is not None) for d in all_}
    bavg = {i: max(round(v, 1) for s in ORDER if s and (v := avg(s, ds)) is not None) for i, ds in enumerate((P.BIO, P.CTRL))}
    bold = lambda v, b: "--" if v is None else f"\\textbf{{{f(v)}}}" if round(v, 1) == b else f(v)
    rows = []
    for s in shown:
        if s is None:
            rows.append("\\midrule")
            continue

        def cell(d):
            r = C["cells"].get(s, {}).get(d)
            mk = "" if val[s, d] is None or not r or r["p_holm"] is None or r["p_holm"] >= .05 else "\\textsuperscript{$\\triangledown$}" if r["delta"] > 0 else "\\textsuperscript{$\\blacktriangle$}"
            return bold(val[s, d], round(val[s, d], 1) if (s, d) == ("gpt", "trec-covid") else best[d]) + mk
        rows.append(("\\rowcolor{mainc!10}" if s == P.MAIN else "") + f" {'BiLSTM-ESIM' if s == 'lstm_bio' else name(s)} & {t(SIZE[s], SIZE[s].replace(',', '.').replace(' tỷ', 'B').replace(' tr.', 'M'))} & " + " & ".join(map(cell, P.BIO)) + f" & {bold(avg(s, P.BIO), bavg[0])} & " + " & ".join(map(cell, P.CTRL)) + f" & {bold(avg(s, P.CTRL), bavg[1])}")
    e = lambda x: f"\\emph{{{f(x)}}}"
    o = lambda ds: [cap[d]["oracle"] for d in ds]
    rows += ["\\midrule", f"\\emph{{{t('Trần', 'Ceiling')}}} & & " + " & ".join(map(e, o(P.BIO))) + f" & {e(sum(o(P.BIO)) / 6)} & " + " & ".join(map(e, o(P.CTRL))) + f" & {e(sum(o(P.CTRL)) / 3)}"]
    n, q_ = C["n_tests"], val["q4b_old", P.CTRL[0]] is None
    tab("main", "lr" + "r" * 6 + "r|rrrr", t(" & Số & \\multicolumn{7}{c|}{Y sinh} & \\multicolumn{4}{c}{Đối chứng} \\\\ Hệ thống & tham số", " & Para- & \\multicolumn{7}{c|}{Biomedical} & \\multicolumn{4}{c}{Controls} \\\\ System & meters") + " & " + " & ".join(P.DS_NAME[d] for d in P.BIO) + t(" & TB", " & Mean") + " & " + " & ".join(P.DS_NAME[d] for d in P.CTRL) + t(" & TB", " & Mean"), rows,
        t("nDCG@10 ($\\times$100) trên cùng ứng viên BM25 top-100. In đậm: cao nhất cột.", "nDCG@10 ($\\times$100) over the same BM25 top-100 candidates. Bold: best in column."), "main", wide=True,
        note=t(f"$\\triangledown$: kém MedCPT-CE; $\\blacktriangle$: hơn MedCPT-CE, có ý nghĩa ($p<0{{,}}05$ sau hiệu chỉnh Holm trong ba nhóm riêng: {n['old3']} phép thử trên ba bộ xem trước, {n['new3']} trên ba bộ thêm sau, {n['ctrl']} trên đối chứng). "
               "LambdaMART học trên NFCorpus và SciFact, BiLSTM-ESIM học trên BioASQ (bản tốt nhất, Phụ lục~\\ref{app:esim}); các hệ thống khác dùng nguyên trạng. ``--'': không chạy, vì API trả phí" + (" hoặc vì hết ngân sách GPU (Qwen3-4B)" if q_ else "") + ". Hòa điểm giữ thứ tự BM25. Lệch lớn nhất so với trec\\_eval là ở TREC-COVID: Jev 86,1 so với 84,4 và MedCPT-CE 69,4 so với 68,8 (Phụ lục~\\ref{app:ties}); các ô khác lệch không quá 0,4. Vì vậy, ở cột TREC-COVID, cả Jev và GPT-6 Luna được in đậm.",
               f"$\\triangledown$: worse than MedCPT-CE; $\\blacktriangle$: better than MedCPT-CE, significant ($p<0.05$ after Holm within three separate families: {n['old3']} tests on the three datasets seen first, {n['new3']} on the three added later, {n['ctrl']} on the controls). "
               "LambdaMART was trained on NFCorpus and SciFact, BiLSTM-ESIM on BioASQ (the best variant, Appendix~\\ref{app:esim}); all other systems are used as released. ``--'': not run, because the API is paid" + (" or because the GPU budget ran out (Qwen3-4B)" if q_ else "") + ". Ties keep BM25 order. The largest differences from trec\\_eval are on TREC-COVID: Jev 86.1 against 84.4 and MedCPT-CE 69.4 against 68.8 (Appendix~\\ref{app:ties}); other cells differ by at most 0.4. In the TREC-COVID column, both Jev and GPT-6 Luna are therefore in bold."))


def inputs():
    H, X = L["core"]["h2"], L["core"]["inputs"][".Q-kw"]["trec-covid"]["sys"]
    nm = lambda s: name(s).replace(" (nboost)", "").replace(" (MS MARCO)", "").replace("bge-reranker-", "bge-").replace("mxbai-rerank-base", "mxbai")
    row = lambda n, m, r, d, ph, a, b: f"{n} & {f(m, 1, True)} & {f(r, 1, True)} & {ci(d)} & {pv(d['p'])} & {ph} & {f(a['delta'], 1, True)} $\\to$ {f(b['delta'], 1, True)}"
    rows = [row(nm(s), X["medcpt"]["delta"], X[s]["delta"], X[s]["main_minus_this"], f(X[s]["main_minus_this"]["p_holm"], 3 if X[s]["main_minus_this"]["p_holm"] < .1 else 2) + star(X[s]["main_minus_this"]), X[s]["gap_before"], X[s]["gap_after"]) for s in ("bert", "biobert", "electra", "bge_base", "bge_m3", "mxbai")]
    lab = [("drop_top2", t("bỏ 2 chủ đề có hiệu lớn nhất", "drop the 2 topics with the largest difference")), ("condensed", t("bỏ bài chưa được chấm", "drop unjudged documents")),
           ("depth50", t("chỉ xếp lại 50 ứng viên", "rerank the top 50 only")), ("depth30", t("chỉ xếp lại 30 ứng viên", "rerank the top 30 only"))]
    for s, h in (("bert", H["vs_bert"]), ("bge_m3", H)):
        rows += ["\\midrule"] + [row(f"{nm(s)}: {n}", h[k]["main_change"]["delta"], h[k]["rival_change"]["delta"], h[k]["did"], "--", h[k]["gap_before"], h[k]["gap_after"]) for k, n in lab]
    n_ = L["core"]["inputs"]["_n"]["diffs"]
    tab("inputs", "lrrrrrr", t(" & \\multicolumn{2}{c}{Mức đổi của} & Hiệu của hai & & $p$ sau & Khoảng cách \\\\ So với & MedCPT-CE & đối thủ & mức đổi [KTC 95\\%] & $p$ & Holm & trước $\\to$ sau",
                               " & \\multicolumn{2}{c}{Change of} & Difference of & & $p$ after & Gap \\\\ Compared with & MedCPT-CE & rival & changes [95\\% CI] & $p$ & Holm & before $\\to$ after"), rows,
        t(f"TREC-COVID: thay câu hỏi bằng bản từ khóa do NIST viết, giữ nguyên ứng viên và nhãn. Trên: so với từng đối thủ; Holm tính trên {n_} so sánh của mọi phép đổi đầu vào ở mọi bộ. Dưới: các phép kiểm độ vững, $p$ chưa hiệu chỉnh.",
          f"TREC-COVID: replacing the question by the keyword version written at NIST, with candidates and labels fixed. Top: against each rival; Holm over the {n_} comparisons of every input change on every dataset. Bottom: robustness checks, uncorrected $p$."), "inputs", wide=True)


def form():
    F_ = L["core"]["form"]
    ids = [s for s in ("medcpt", "bert", "biobert", "bge_base", "bge_m3", "mxbai") if "form" in F_.get(s, {})]
    if not ids:
        return
    rows = []
    for s in ids:
        r, m = F_[s], F_[s]["mean"]
        rows.append(("\\rowcolor{mainc!10}" if s == P.MAIN else "") + f" {name(s)} & " + " & ".join(f(m[k]) for k in ("q_covid", "kw_covid", "q_corona", "kw_corona")) + f" & {ci(r['form'])}{star(r['form'])} & {ci(r['name'])}{star(r['name'])}")
    tab("form", "lrrrrrr", t(" & \\multicolumn{2}{c}{Giữ ``COVID-19''} & \\multicolumn{2}{c}{Đổi thành ``coronavirus''} & \\multicolumn{2}{c}{Tác động chính [KTC 95\\%]} \\\\ Hệ thống & câu hỏi & từ khóa & câu hỏi & từ khóa & dạng câu & tên gọi",
                             " & \\multicolumn{2}{c}{Keep ``COVID-19''} & \\multicolumn{2}{c}{Rename to ``coronavirus''} & \\multicolumn{2}{c}{Main effect [95\\% CI]} \\\\ System & question & keywords & question & keywords & query form & disease name"), rows,
        t("TREC-COVID, thiết kế 2$\\times$2 sinh bằng luật: tách tác động của dạng câu (câu hỏi hay từ khóa) khỏi tác động của tên gọi bệnh. nDCG@10, ứng viên giữ cố định. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + str(2 * len(ids)) + " tác động.",
          "TREC-COVID, rule-generated 2$\\times$2 design separating the effect of query form (question or keywords) from the effect of the disease name. nDCG@10, fixed candidates. \\sig: $p<0.05$ after Holm over " + str(2 * len(ids)) + " effects."), "form", wide=True)


def decompose():
    D = L["core"]["decompose"]
    if "pretrain" not in D:
        return
    ds = [d for d in P.BIO + P.CTRL if d in D["pretrain"]["ds"]]
    lab = {"pretrain": t("Bước 1: tiền huấn luyện y sinh", "Step 1: biomedical pre-training"), "ranking": t("Bước 2: huấn luyện xếp hạng", "Step 2: MedCPT ranking training"), "total": t("Cả hai bước", "Both steps")}
    rng = lambda r: f"[{f(r['lo'])}{SEP()} {f(r['hi'])}]"
    cell = lambda r: f(r["delta"], 1, True) + star(r)
    rows = []
    for k in ("pretrain", "ranking", "total"):                  # KTC của trung bình ở dòng riêng để giữ cỡ chữ
        rows += [f"{lab[k]} & " + " & ".join(cell(D[k]["ds"][d]) for d in P.BIO) + f" & {f(D[k]['bio6']['delta'], 1, True)} & " + " & ".join(cell(D[k]["ds"][d]) for d in P.CTRL) + f" & {f(D[k]['ctrl3']['delta'], 1, True)}",
                 "\\multicolumn{7}{l}{} & " + rng(D[k]["bio6"]) + " & & & & " + rng(D[k]["ctrl3"])]
    v = lambda m, d: 100 * paper_core.mat(d, m).mean()
    ab = [("ms_bert", t("BERT, tự huấn luyện", "BERT, ours")), ("ms_pub", t("PubMedBERT, tự huấn luyện", "PubMedBERT, ours")), ("medcpt", "MedCPT-CE")]
    rows = [f"{n} & " + " & ".join(f(v(m, d)) for d in P.BIO) + f" & {f(D['mean'][m]['bio6'])} & " + " & ".join(f(v(m, d)) for d in P.CTRL) + f" & {f(D['mean'][m]['ctrl3'])}" for m, n in ab] + ["\\midrule"] + rows
    tab("decompose", "l" + "r" * 7 + "|rrrr", t("Mô hình hoặc bước", "Model or step") + " & " + " & ".join(P.DS_NAME[d] for d in P.BIO) + t(" & TB", " & Mean") + " & " + " & ".join(P.DS_NAME[d] for d in P.CTRL) + t(" & TB", " & Mean"), rows,
        t("Tách hai yếu tố y sinh bằng ba cross-encoder cùng kiến trúc BERT-base: nDCG@10 (trên) và thay đổi ở từng bước (dưới). BERT và PubMedBERT ở đây do chúng tôi huấn luyện xếp hạng trên MS MARCO bằng cùng một quy trình (BERT hai seed, PubMedBERT ba). Bước 1: PubMedBERT trừ BERT; bước 2: MedCPT-CE trừ PubMedBERT. Ngoặc vuông: KTC 95\\% của trung bình. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + str(3 * len(ds)) + " ô.",
          "Separating two biomedical factors with three cross-encoders of the same BERT-base architecture: nDCG@10 (top) and the change at each step (bottom). BERT and PubMedBERT here are models we trained to rank on MS MARCO with one identical recipe (two seeds for BERT, three for PubMedBERT). Step 1: PubMedBERT minus BERT; step 2: MedCPT-CE minus PubMedBERT. Square brackets: 95\\% CI of the mean. \\sig: $p<0.05$ after Holm over " + str(3 * len(ds)) + " cells."), "decompose", wide=True)


def fulltext():
    """Phụ lục: hai bước với bản PubMedBERT học tóm tắt (kết quả chính) và bản học cả toàn văn (một seed)."""
    F, D = L["core"].get("chain_full"), L["core"]["decompose"]
    if not F:
        return
    ds = [d for d in P.BIO + P.CTRL if d in F["mean"]]
    k = [(s, d) for s in ("minus_bert", "main_minus") for d in ds]
    ph = dict(zip(k, holm([F[s][d]["p"] for s, d in k])))       # Holm trên mọi ô của hai cột mới
    cell = lambda x, p: f(x["delta"], 1, True) + ("\\sig" if p < .05 else "")
    row = lambda n, d: f"{n} & {f(F['mean'][d])} & " + " & ".join(x for a, b in (("pretrain", "minus_bert"), ("ranking", "main_minus")) for x in (cell(D[a]["ds"][d], D[a]["ds"][d]["p_holm"]), cell(F[b][d], ph[b, d])))
    rows = [row(P.DS_NAME[d], d) for d in ds if d in P.BIO]
    rows += [t("TB y sinh", "Biomedical mean") + f" & {f(F['mean']['bio6'])} & " + " & ".join(f(x, 1, True) for x in (D["pretrain"]["bio6"]["delta"], F["minus_bert"]["bio6"]["delta"], D["ranking"]["bio6"]["delta"], F["main_minus"]["bio6"]["delta"])), "\\midrule"]
    rows += [row(P.DS_NAME[d], d) for d in ds if d in P.CTRL]
    tab("fulltext", "lrrrrr", t(" & nDCG@10, & \\multicolumn{2}{c}{Bước 1} & \\multicolumn{2}{c}{Bước 2} \\\\ Bộ & toàn văn & tóm tắt & toàn văn & tóm tắt & toàn văn", " & nDCG@10, & \\multicolumn{2}{c}{Step 1} & \\multicolumn{2}{c}{Step 2} \\\\ Dataset & full text & abstract & full text & abstract & full text"), rows,
        t(f"Đổi điểm khởi đầu của PubMedBERT: nDCG@10 của bản học cả toàn văn (một seed), và hai bước của Bảng~\\ref{{tab:decompose}} tính với bản học tóm tắt hoặc bản toàn văn. \\sig: $p<0{{,}}05$ sau hiệu chỉnh Holm, trên 27 ô của Bảng~\\ref{{tab:decompose}} (bản tóm tắt) hoặc {len(k)} ô ở đây (bản toàn văn). Vì bản toàn văn chỉ có một seed, phép thử của nó cộng thêm phương sai giữa ba seed của bản tóm tắt.",
          f"Changing the starting point of PubMedBERT: nDCG@10 of the version trained on full texts as well (one seed), and the two steps of Table~\\ref{{tab:decompose}} computed with the abstract or the full-text version. \\sig: $p<0.05$ after Holm, over the 27 cells of Table~\\ref{{tab:decompose}} (abstract version) or the {len(k)} cells here (full-text version). Because the full-text version has only one seed, its tests add the variance between the three seeds of the abstract version."), "fulltext")


def steps():
    """Phụ lục: hai bước của RQ2 dưới mọi cách tính (xử lý nhãn, bỏ từng bộ, ba bộ dẫn đầu, mốc toàn văn)."""
    C, Lb, F = L["core"]["chain"], L["core"]["labelcheck"], L["core"].get("chain_full")
    c = lambda x: ci(x) + ("$^\\dagger$" if x["lo"] > 0 or x["hi"] < 0 else "")
    row = lambda n, a, b: f"{n} & {c(a)} & {c(b)}"
    lab = lambda m: (Lb["pretrain"]["bio6"][m], Lb["ranking"]["bio6"][m])
    rows = [row(t("Sáu bộ, như Bảng~\\ref{tab:decompose}", "Six datasets, as in Table~\\ref{tab:decompose}"), *lab("std")), "\\midrule",
            row(t("Bỏ bài chưa chấm", "Without unjudged documents"), *lab("judged")), row(t("Bỏ bài chưa chấm và gộp hai mức nhãn", "Without unjudged documents, two grades merged"), *lab("both")), "\\midrule"]
    rows += [row(t(f"Bỏ {P.DS_NAME[d]}", f"Without {P.DS_NAME[d]}"), C["leave_one"][d]["pretrain"], C["leave_one"][d]["ranking"]) for d in P.BIO] + ["\\midrule"]
    rows += [row(t("Chỉ OHSUMED, TREC-CT, SciFact", "Only OHSUMED, TREC-CT, SciFact"), C["top3"]["pretrain"], C["top3"]["ranking"]), "\\midrule"]
    if F:
        rows += [row(t("Mốc toàn văn: sáu bộ", "Full-text reference: six datasets"), F["minus_bert"]["bio6"], F["main_minus"]["bio6"]), row(t("Mốc toàn văn: bỏ TREC-COVID", "Full-text reference: without TREC-COVID"), F["minus_bert"]["bio5"], F["main_minus"]["bio5"]),
                 row(t("Mốc toàn văn: OHSUMED, TREC-CT, SciFact", "Full-text reference: OHSUMED, TREC-CT, SciFact"), F["minus_bert"]["top3"], F["main_minus"]["top3"])]
    tab("steps", "lrr", t("Cách tính", "Setting") + " & " + t("Bước 1: tiền huấn luyện", "Step 1: pre-training") + " & " + t("Bước 2: huấn luyện xếp hạng", "Step 2: ranking training"), rows,
        t("Hai bước của Bảng~\\ref{tab:decompose} dưới các cách tính khác nhau: thay đổi nDCG@10 trung bình [KTC 95\\%, chưa hiệu chỉnh]. $\\dagger$: KTC không chứa 0. Bỏ bài chưa chấm và gộp mức nhãn chỉ áp dụng cho TREC-COVID và TREC-CT, hai bộ có ghi bài đã chấm là sai. Ba bộ ở dòng riêng là nơi MedCPT-CE dẫn đầu nhóm, chọn sau khi thấy kết quả.",
          "The two steps of Table~\\ref{tab:decompose} under different settings: change in mean nDCG@10 [95\\% CI, uncorrected]. $\\dagger$: the CI excludes 0. Dropping unjudged documents and merging grades apply only to TREC-COVID and TREC-CT, the two datasets that record documents judged as non-relevant. The three datasets in a row of their own are those where MedCPT-CE leads its group, chosen after seeing the results."), "steps")


def labelcheck():
    """Phụ lục: mọi phép so chính dưới ba cách xử lý nhãn."""
    C = L["core"]["labelcheck"]
    c = lambda x: f(x["delta"], 1, True) + ("$^\\dagger$" if x["lo"] > 0 or x["hi"] < 0 else "")
    v = lambda s: "MedCPT-CE " + t("trừ", "minus") + " " + s
    nm = {"bert": v("BERT"), "bge_base": v("bge-base"), "bge_m3": v("bge-v2-m3"), "mxbai": v("mxbai"), "pretrain": t("Bước 1: tiền huấn luyện", "Step 1: pre-training"), "ranking": t("Bước 2: huấn luyện xếp hạng", "Step 2: ranking training"),
          "ranking_full": t("Bước 2, mốc toàn văn", "Step 2, full-text reference"), "finq": t("Tinh chỉnh bằng FiQA trừ bản gốc", "Fine-tuned on FiQA minus original")}
    rows = []
    for k in nm:
        if k in ("pretrain", "finq"):
            rows.append("\\midrule")
        rows.append(f"{nm[k]} & " + " & ".join(c(C[k][g][m]) for g in ("trec-covid", "trec-ct", "bio6") for m in ("std", "judged", "both")))
    h = t("chuẩn & đã chấm & +gộp", "standard & judged & +merged")
    tab("labelcheck", "l" + "rrr" * 3, " & \\multicolumn{3}{c}{TREC-COVID} & \\multicolumn{3}{c}{TREC-CT} & \\multicolumn{3}{c}{" + t("TB sáu bộ y sinh", "Mean of six") + "} \\\\ " + t("Phép so", "Comparison") + f" & {h} & {h} & {h}", rows,
        t("Các phép so chính dưới ba cách xử lý nhãn: hiệu nDCG@10. \\emph{Chuẩn}: như trong bài. \\emph{Đã chấm}: bỏ mọi bài chưa ai chấm khỏi danh sách. \\emph{+gộp}: ngoài ra còn coi mức nhãn 1 ngang mức 2. $\\dagger$: KTC 95\\% (chưa hiệu chỉnh) không chứa 0. Trung bình sáu bộ chỉ đổi TREC-COVID và TREC-CT.",
          "The main comparisons under three ways of handling labels: nDCG@10 difference. \\emph{Standard}: as in the paper. \\emph{Judged}: all unjudged documents are dropped from the list. \\emph{+merged}: in addition, grade 1 counts the same as grade 2. $\\dagger$: the 95\\% CI (uncorrected) excludes 0. In the mean of six, only TREC-COVID and TREC-CT change."), "labelcheck")


def depth():
    """Phụ lục: TREC-COVID khi chỉ xếp lại k ứng viên đầu, mọi hệ thống."""
    D = L["core"]["depth"]
    nm = lambda s: {"ms_bert": t("BERT, tự huấn luyện", "BERT, ours"), "ms_pub": t("PubMedBERT, tự huấn luyện", "PubMedBERT, ours"), "finq": t("MedCPT-CE tinh chỉnh bằng FiQA", "MedCPT-CE fine-tuned on FiQA"), "lstm_bio": "BiLSTM-ESIM"}.get(s) or name(s)
    row = lambda s: f"{nm(s)} & " + " & ".join(f(D["score"][s][k]) for k in ("20", "30", "50", "100")) + f" & {ci(D['all']['deeper'][s])} & " + ("--" if s == "medcpt" else ci(D["all"]["did"][s]) + star(D["all"]["did"][s])) + f" & {f(D['judged']['deeper'][s]['delta'], 1, True)}"
    ids = list(D["all"]["did"])
    rows = ["\\rowcolor{mainc!10} " + row("medcpt"), "\\midrule"] + [x for s in ids for x in (["\\midrule"] if s == "ms_bert" else []) + [row(s)]]
    tab("depth", "lrrrrrrr", " & \\multicolumn{4}{c}{" + t("nDCG@10 với số ứng viên", "nDCG@10 by number of candidates") + "} & \\multicolumn{2}{c}{" + t("từ 30 lên 100 [KTC 95\\%]", "from 30 to 100 [95\\% CI]") + "} & " + t("chỉ bài", "judged") + " \\\\ " + t("Hệ thống & 20 & 30 & 50 & 100 & thay đổi & MedCPT-CE trừ hệ thống & đã chấm", "System & 20 & 30 & 50 & 100 & change & MedCPT-CE minus system & only"), rows,
        t("TREC-COVID: nDCG@10 khi chỉ xếp lại 20, 30, 50 hoặc 100 ứng viên đầu của BM25, phần sau giữ thứ tự BM25; thay đổi khi tăng từ 30 lên 100 ứng viên; và thay đổi của MedCPT-CE trừ thay đổi của từng hệ thống. Cột cuối: thay đổi từ 30 lên 100 khi chỉ tính bài đã chấm. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + str(len(ids)) + " phép thử.",
          "TREC-COVID: nDCG@10 when only the first 20, 30, 50 or 100 BM25 candidates are reranked and the rest keep their BM25 order; the change from 30 to 100 candidates; and the change of MedCPT-CE minus that of each system. Last column: change from 30 to 100 when only judged documents are counted. \\sig: $p<0.05$ after Holm over " + str(len(ids)) + " tests."), "depth")


def docfmt():
    """Phụ lục: chỉ nhập abstract thay cho "tiêu đề. abstract"."""
    F = L["core"].get("docfmt") or {}
    ds = [d for d in ("trec-covid", "scifact", "nfcorpus") if d in F]
    if not ds:
        return
    rows = []
    for s in ("medcpt", "bge_base", "bge_large", "bge_m3", "mxbai", "monot5"):
        c = [f"{f(F[d]['score'][s][0])} $\\to$ {f(F[d]['score'][s][1])} & " + ("--" if s == "medcpt" else f"{f(F[d]['gap'][s]['before']['delta'], 1, True)} $\\to$ {f(F[d]['gap'][s]['after']['delta'], 1, True)}{star(F[d]['gap'][s]['after'])}") for d in ds]
        rows.append(("\\rowcolor{mainc!10} " if s == "medcpt" else "") + f"{name(s)} & " + " & ".join(c))
    tab("docfmt", "l" + "rr" * len(ds), " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{P.DS_NAME[d]}}}" for d in ds) + " \\\\ " + t("Hệ thống", "System") + "".join(t(" & nDCG@10 & MedCPT hơn", " & nDCG@10 & MedCPT margin") for _ in ds), rows,
        t(f"So sánh hai cấu hình đầu vào: nDCG@10 và khoảng cách của MedCPT-CE với từng mô hình, khi nhập ``tiêu đề. abstract'' $\\to$ chỉ abstract. Cấu hình chỉ dùng abstract chạy ở FP32, bỏ giới hạn 512 token với các mô hình hỗ trợ đầu vào dài hơn và dùng phiên bản MonoT5 ban đầu. \\sig: khoảng cách khi chỉ nhập abstract có $p<0{{,}}05$ sau hiệu chỉnh Holm trên {5 * len(ds)} phép thử.",
          f"Dropping the title and giving only the abstract: nDCG@10 and the margin of MedCPT-CE over each model, with ``title. abstract'' $\\to$ abstract only. \\sig: the margin with the abstract only has $p<0.05$ after Holm over {5 * len(ds)} tests."), "docfmt")


def clinical():
    C = L["core"].get("clinical") or {}
    if C.get("_n", 0) < 16:
        return
    nm = lambda s: name(s).replace(" (nboost)", "").replace("bge-reranker-", "bge-").replace("mxbai-rerank-base", "mxbai")
    cols = ["ohsumed.Q-need", "ohsumed" + C["_term"], "trec-ct.Q-lead", "trec-ct" + C["_term"]]
    rows = [f"\\rowcolor{{mainc!10}} MedCPT-CE & " + " & ".join(f"{f(C[c]['sys']['medcpt']['before'])} $\\to$ {f(C[c]['sys']['medcpt']['after'])} & --" for c in cols)]
    for s in ("bert", "bge_base", "bge_m3", "mxbai"):
        rows.append(f" {nm(s)} & " + " & ".join(f"{f(C[c]['sys'][s]['before'])} $\\to$ {f(C[c]['sys'][s]['after'])} & {f(C[c]['sys'][s]['gap_before']['delta'], 1, True)} $\\to$ {f(C[c]['sys'][s]['gap_after']['delta'], 1, True)}{'$^\\dagger$' if C[c]['sys'][s]['gap_after']['p_holm'] < .05 else ''}{star(C[c]['sys'][s]['gap_change'])}" for c in cols))
    h = t(["chỉ nhu cầu thông tin", "chỉ thuật ngữ", "chỉ câu đầu", "chỉ thuật ngữ"], ["information need only", "terms only", "first sentence only", "terms only"])
    tab("clinical", "l" + "rr" * 4, " & \\multicolumn{4}{c}{OHSUMED} & \\multicolumn{4}{c}{TREC-CT} \\\\ & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{x} ($n={C[c]['n']}$)}}" for x, c in zip(h, cols)) + " \\\\ " + t("Hệ thống", "System") + "".join(t(" & nDCG@10 & MedCPT hơn", " & nDCG@10 & MedCPT margin") for _ in cols), rows,
        t("Rút gọn truy vấn của hai bộ lâm sàng: nDCG@10 với truy vấn đầy đủ $\\to$ rút gọn, và khoảng cách của MedCPT-CE với từng mô hình trước $\\to$ sau. $\\dagger$: khoảng cách sau khi rút gọn vẫn khác 0; \\sig: khoảng cách đổi so với trước ($p<0{,}05$ sau hiệu chỉnh Holm trên 16 phép thử mỗi loại).",
          "Shortening the queries of the two clinical datasets: nDCG@10 with the full $\\to$ the shortened query, and the margin of MedCPT-CE before $\\to$ after. $\\dagger$: the margin after shortening still differs from 0; \\sig: the margin changed ($p<0.05$ after Holm over 16 tests of each kind)."), "clinical", wide=True)


def reversal():
    """Phụ lục: checkpoint BioBERT (nboost) xếp ngược, ở cả hai cách tách từ."""
    R = L["core"].get("reversal", {})
    ds = [d for d in P.BIO + P.CTRL if "biobert" in R.get(d, {}) and "biobert_cased" in R[d]]
    rows = [f"{P.DS_NAME[d]} & {f(R[d]['random'])} & {f(R[d]['biobert']['ndcg'])} & {f(R[d]['biobert_cased']['ndcg'])} & {ci(R[d]['cased_minus_default'])}{star(R[d]['cased_minus_default'])} & {f(R[d]['electra']['reversed'], 0)} & {f(R[d]['biobert']['reversed'], 0)} & {f(R[d]['biobert_cased']['reversed'], 0)}" for d in ds]
    if len(ds) >= 6:
        rows.insert(6, "\\midrule")
    tab("reversal", "lrrrrrrr", t(" & \\multicolumn{4}{c}{nDCG@10} & \\multicolumn{3}{c}{\\% truy vấn xếp ngược} \\\\ Bộ & ngẫu nhiên & chữ thường & giữ chữ hoa & hiệu [KTC 95\\%] & ELECTRA & chữ thường & giữ chữ hoa",
                                  " & \\multicolumn{4}{c}{nDCG@10} & \\multicolumn{3}{c}{\\% of queries in reversed order} \\\\ Dataset & random & lower-cased & cased & difference [95\\% CI] & ELECTRA & lower-cased & cased"), rows,
        t("Checkpoint BioBERT (nboost) với hai cách tách từ: chữ thường (mặc định của checkpoint) và giữ chữ hoa. ``Xếp ngược'': thứ tự có tương quan âm với thứ tự của BERT (nboost); cột ELECTRA là mốc so sánh. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên chín bộ.",
          "The BioBERT (nboost) checkpoint with two tokenisations: lower-cased (the checkpoint's default) and cased. ``Reversed order'': the ranking correlates negatively with that of BERT (nboost); the ELECTRA column is a reference. \\sig: $p<0.05$ after Holm over the nine datasets."), "reversal", wide=True)


EIGHT = ("tám", "eight")


def h1sets():
    """H1 trên cả sáu bộ: chênh lệch ở một phần ba truy vấn ít trùng từ và nhiều trùng từ nhất."""
    S = L["core"]["strata"]
    rows = []
    for d in P.BIO:
        c = []
        for r in ("bge_m3", "bert"):
            x = S[r][d]["overlap_pos"]
            c.append(f"{f(x['low'], 1, True)} & {f(x['high'], 1, True)} & {f(x['rho'], 2, True)}{star(x)}")
        rows.append(f"{P.DS_NAME[d]} & " + " & ".join(c))
    tab("h1sets", "lrrrrrr", t(" & \\multicolumn{3}{c}{MedCPT-CE $-$ bge-v2-m3} & \\multicolumn{3}{c}{MedCPT-CE $-$ BERT} \\\\ Bộ & ít trùng & nhiều trùng & $\\rho$ & ít trùng & nhiều trùng & $\\rho$",
                               " & \\multicolumn{3}{c}{MedCPT-CE $-$ bge-v2-m3} & \\multicolumn{3}{c}{MedCPT-CE $-$ BERT} \\\\ Dataset & low & high & $\\rho$ & low & high & $\\rho$"), rows,
        t("Kiểm H1 trong từng bộ: chênh nDCG@10 ở một phần ba truy vấn ít trùng từ nhất và nhiều trùng nhất với bài đúng. $\\rho$: tương quan Spearman giữa mức trùng và chênh lệch; H1 dự đoán $\\rho<0$. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + str(sum(len(v) for r in S.values() for v in r.values())) + " phép thử (" + EIGHT[0] + " đối thủ và năm đặc trưng truy vấn: độ dài, độ hiếm của từ, mật độ MeSH, mức trùng với bài đúng và với bài sai).",
          "Testing H1 within each dataset: nDCG@10 difference in the third of queries with the lowest and the highest word overlap with their relevant documents. $\\rho$: Spearman correlation between overlap and difference; H1 predicts $\\rho<0$. \\sig: $p<0.05$ after Holm over " + str(sum(len(v) for r in S.values() for v in r.values())) + " tests (" + EIGHT[1] + " rivals and five query features: length, word rarity, MeSH density, overlap with relevant and with non-relevant documents)."), "h1sets")


NQ = lambda G: ", ".join(f"{P.DS_NAME[d]} {'/'.join(str(G[k]['n']) for k in (d + '|2>1', d + '|1>0') if k in G)}" for d in ("trec-covid", "ohsumed", "trec-ct"))


def grades():
    G = L["core"]["grades"]
    rows = []
    nm = lambda s: name(s).replace(" (nboost)", "").replace(" (MS MARCO)", "").replace("bge-reranker-", "bge-").replace("mxbai-rerank-base", "mxbai")
    cell = lambda k, r: ci(G[k]["vs"][r]) + star(G[k]["vs"][r]) if k in G and r in G[k]["vs"] else "--"
    for d in ("trec-covid", "ohsumed", "trec-ct"):
        if rows:
            rows.append("\\midrule")
        base = f"{P.DS_NAME[d]} ({f(G[d + '|2>1']['main'])}" + (f"; {f(G[d + '|1>0']['main'])}" if d + "|1>0" in G else "") + ")"
        for i, r in enumerate(x for x in ("bert", "bge_base", "bge_m3", "mxbai", "q4b_old", "gpt") if x in G[d + "|2>1"]["vs"]):
            rows.append(f"{base if i == 0 else ''} & {nm(r)} & {cell(d + '|2>1', r)} & {cell(d + '|1>0', r)}")
    k = str(sum(len(v["vs"]) for k, v in G.items() if k[0] != "_"))
    tab("grades", "llrr", t("Bộ (MedCPT-CE) & MedCPT-CE trừ & Mức 2 trên mức 1 & Mức 1 trên mức 0", "Dataset (MedCPT-CE) & MedCPT-CE minus & Grade 2 above 1 & Grade 1 above 0"), rows,
        t("Khả năng tách các mức liên quan, tính trên cả 100 ứng viên: xác suất (\\%) xếp một bài mức cao trên một bài mức thấp. Trong ngoặc: xác suất của MedCPT-CE; 50 là ngẫu nhiên. Các cột sau: MedCPT-CE trừ đối thủ [KTC 95\\%]. OHSUMED không có nhãn mức 0. Số truy vấn dùng được: " + NQ(G) + ". \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + k + " phép thử, gồm cả BioBERT không in ở đây.",
          "Ability to separate relevance grades over all 100 candidates: probability (\\%) of ranking a higher-grade document above a lower-grade one. In brackets: MedCPT-CE; 50 is chance. Other columns: MedCPT-CE minus rival [95\\% CI]. OHSUMED has no grade-0 labels. Usable queries: " + NQ(G) + ". \\sig: $p<0.05$ after Holm over " + k + " tests, including BioBERT, which is not shown."), "grades")


def top():
    T, D = L["core"]["top10"], L["core"]["top10"]["trec-covid"]
    B, rows = T["broad"], []
    nm = lambda s: {"finq": "MedCPT-CE + FiQA", "bge_m3": "bge-v2-m3", "mxbai": "mxbai"}.get(s, name(s).replace(" (nboost)", ""))
    for s in ("medcpt", "bert", "bge_m3", "mxbai", "q4b_old", None, "finq"):
        if s is None:
            rows.append("\\midrule")
            continue
        v = D["vs"].get(s, {})
        rows.append(("\\rowcolor{mainc!10}" if s == P.MAIN else "") + f" {nm(s)} & " + " & ".join(f(D["share"][s][g]) + star(v.get(g, {})) for g in ("2", "1", "0", "None"))
                    + f" & {f(B['share'][s])}" + star(B["vs"].get(s, {})) + f" & {f(100 * paper_core.mat('trec-covid', s).mean())}")
    tab("top10", "lrrrr|r|r", t(" & \\multicolumn{4}{c|}{\\% số chỗ trong top-10} & Bài & nDCG \\\\ & Đủ & Một phần & Không & Chưa chấm & chung & @10", " & \\multicolumn{4}{c|}{\\% of top-10 places} & General & nDCG \\\\ & Full & Partial & None & Unjudged & (\\%) & @10"), rows,
        t(f"Mười bài đầu trên TREC-COVID gồm những gì. Đủ, một phần, không: trả lời trọn vẹn, trả lời một phần, không trả lời (mức nhãn 2, 1, 0). Bài chung: bài cũng nằm trong BM25 top-100 của ít nhất một chủ đề khác (trong toàn bộ ứng viên: {f(B['pool'])}\\%). \\sig: khác MedCPT-CE, $p<0{{,}}05$ sau hiệu chỉnh Holm (16 phép thử cho bốn cột đầu, {B['_n']} cho cột bài chung); dòng cuối không kiểm.",
          f"What the top ten contain on TREC-COVID. Full, partial, none: the document answers fully, in part, or not (label grades 2, 1, 0). General documents: also in the BM25 top 100 of at least one other topic (among all candidates: {f(B['pool'])}\\%). \\sig: different from MedCPT-CE, $p<0.05$ after Holm (16 tests for the first four columns, {B['_n']} for general documents); the last row is not tested."), "top10")


def sat():
    S, C = L["core"]["saturation"]["ds"], L["core"]["versus"]["cells"]["bge_m3"]
    all_ = P.BIO + P.CTRL
    rows = [("\\rowcolor{mainc!10}" if s == P.MAIN else "") + f" {name(s)} & " + " & ".join(f(S[s][d]["near_top"], 0 if s in ("bioq", "biokw", "finq") or S[s][d]["near_top"] % 1 == 0 else 1) + " / " + f(S[s][d]["drop10"], 1) for d in all_) for s in ("medcpt", "bert", "biobert", "bge_base", "bge_m3", "mxbai", "biokw", "bioq", "finq") if s in S and all(d in S[s] for d in all_)]
    rows += ["\\midrule", "MedCPT-CE $-$ bge-v2-m3 (nDCG@10) & " + " & ".join(f(C[d]["delta"], 1, True) for d in all_)]
    tab("sat", "l" + "r" * 6 + "|rrr", t("Hệ thống", "System") + " & " + " & ".join(P.DS_NAME[d] for d in all_), rows,
        t("Mức bão hòa điểm. Số đầu: số bài trong nhóm bão hòa (trên 100 ứng viên). Số sau: khoảng cách điểm giữa hạng 1 và hạng 10, tính theo \\% dải điểm; càng nhỏ thì mười bài đầu càng khó phân biệt. Cả hai là trung vị theo truy vấn; các bản tinh chỉnh lấy trung bình ba seed.",
          "Score saturation. First number: documents in the saturated group (out of 100 candidates). Second number: score gap between ranks 1 and 10 as a \\% of the range; the smaller it is, the less the model separates its top ten. Both are medians over queries; fine-tuned versions are averaged over three seeds."), "sat", wide=True)


def rewrites():
    R = L["core"]["rewrites"]
    if ".Q-syn" not in R or ".Q-auto" not in R:
        return
    a, y = R[".Q-auto"], R[".Q-syn"]
    rows = []
    for s in ("medcpt", "bert", "bge_base", "bge_m3", "mxbai"):
        x = y["sys"][s]
        rows.append(("\\rowcolor{mainc!10}" if s == P.MAIN else "") + f" {name(s)} & {ci(a['sys'][s]['change'])} & {ci(x['change'])} & " + ("--" if s == P.MAIN else f(x["main_minus_this"]["delta"], 1, True) + star(x["main_minus_this"])))
    tab("rewrites", "lrrr", t(" & Câu hỏi $\\to$ & Thuật ngữ $\\to$ & MedCPT-CE \\\\ Hệ thống & từ khóa (4 bộ) & đồng nghĩa (6 bộ) & bền hơn", " & Question $\\to$ & Term $\\to$ & MedCPT-CE \\\\ System & keywords (4 sets) & synonym (6 sets) & more robust by"), rows,
        t(f"Hai phép đổi truy vấn bằng luật: mức đổi nDCG@10 [KTC 95\\%], trung bình qua các bộ, trên {n0(sum(a['n'].values()))} và {n0(sum(y['n'].values()))} truy vấn bị đổi. Cột cuối: mức giảm của mô hình đó trừ mức giảm của MedCPT-CE khi thay thuật ngữ bằng từ đồng nghĩa MeSH. \\sig: $p<0{{,}}05$ sau hiệu chỉnh Holm trên năm phép thử, gồm cả BioBERT không in.",
          f"Two rule-based query rewrites: change in nDCG@10 [95\\% CI], averaged over datasets, on the {n0(sum(a['n'].values()))} and {n0(sum(y['n'].values()))} queries that change. Last column: that model's loss minus the loss of MedCPT-CE when terms are replaced by MeSH synonyms. \\sig: $p<0.05$ after Holm over five tests, including BioBERT, not shown."), "rewrites")


def fusion():
    X, B = L["core"]["fusion"], L["core"]["band"]
    solo = lambda s: [100 * paper_core.mat(d, s).mean() for d in P.BIO] + [100 * paper_core.mat(d, s).mean() for d in P.CTRL]
    line = lambda n, v, bg="": f"{bg}{n} & " + " & ".join(map(f, v[:6])) + f" & {f(sum(v[:6]) / 6)} & {f(sum(v[6:]) / 3)}"
    pair = lambda k: [X["pairs"][k]["ds"][d] for d in P.BIO + P.CTRL]
    sh = lambda s: name(s).replace(" (nboost)", "").replace("bge-reranker-", "bge-").replace("mxbai-rerank-base", "mxbai")
    rows = [line("MedCPT-CE", solo("medcpt")), line("bge-v2-m3", solo("bge_m3")), "\\midrule", line("\\textbf{MedCPT-CE + bge-v2-m3}", pair("medcpt|bge_m3"), "\\rowcolor{mainc!10} ")]
    rows += [line(" + ".join(map(sh, k.split("|"))), pair(k)) for k in ("medcpt|bert", "medcpt|mxbai", "bge_m3|mxbai", "bert|bge_m3")]
    rows += ["\\midrule", line(t("bge-v2-m3 chỉ xếp lại nhóm bão hòa", "bge-v2-m3 reorders only the saturated group"), [B[d]["mean"]["bge"] for d in P.BIO + P.CTRL])]
    tab("fusion", "lrrrrrr|rr", t("Hệ thống", "System") + " & " + " & ".join(P.DS_NAME[d] for d in P.BIO) + t(" & TB y sinh & TB đối chứng", " & Mean biomed. & Mean controls"), rows,
        t("Kết hợp mô hình chuyên miền với mô hình tổng quát (nDCG@10). Các dòng giữa gộp thứ hạng của hai mô hình bằng RRF với $k=60$, trọng số bằng nhau, không dò tham số. Dòng cuối giữ thứ tự của MedCPT-CE và chỉ để bge-v2-m3 xếp lại nhóm bão hòa.",
          "Combining the domain-specific and the general-purpose model (nDCG@10). The middle rows merge the ranks of two models by RRF with $k=60$, equal weights and no tuning. The last row keeps the order of MedCPT-CE and lets bge-v2-m3 reorder only the saturated group."), "fusion", wide=True)


def pairs():
    X = L["core"]["fusion"]["pairs"]
    sh = lambda s: name(s).replace(" (nboost)", "").replace("bge-reranker-", "bge-").replace("mxbai-rerank-base", "mxbai").replace("MonoT5-base", "MonoT5")
    rows = []
    for k, r in sorted(X.items(), key=lambda x: -x[1]["bio6"]):
        a, b = k.split("|")
        rows.append(("\\rowcolor{mainc!10}" if k == "medcpt|bge_m3" else "") + f" {sh(a)} + {sh(b)} & {f(r['bio6'])} & {ci(r['minus_best'])}{star(r['minus_best'])} & {f(r['ctrl3'])}")
    tab("pairs", "lrrr", t("Cặp & TB y sinh & Tăng so với mô hình tốt hơn [KTC 95\\%] & TB đối chứng", "Pair & Biomed. & Gain over the better member [95\\% CI] & Controls"), rows,
        t("Mọi cặp gộp bằng RRF ($k=60$): nDCG@10 trung bình, và mức tăng trên sáu bộ y sinh so với mô hình tốt hơn trong cặp. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + str(len(X)) + " cặp.",
          "All pairs merged by RRF ($k=60$): mean nDCG@10, and the gain on the six biomedical datasets over the better member of the pair. \\sig: $p<0.05$ after Holm over " + str(len(X)) + " pairs."), "pairs")


def overlap():
    rows = []
    sh = lambda s: name(s).replace(" (nboost)", "").replace("bge-reranker-", "bge-").replace("mxbai-rerank-base", "mxbai")
    H = [r for r in L["core"]["h1"] if r["a"] in ("medcpt", "gpt", "jev", "q4b_old") and r["b"] != "biobert"]
    for r in [x for x in H if x["a"] == "medcpt"] + [None] + [x for x in H if x["a"] != "medcpt"]:
        rows.append("\\midrule" if r is None else f"{sh(r['a'])} $-$ {sh(r['b'])} & {f(r['low'], 1, True)} & {f(r['high'], 1, True)} & {f(r['rho'], 2, True)}{star(r)} & {f(r['partial'], 2, True)} [{f(r['plo'], 2)}{SEP()} {f(r['phi'], 2)}]")
    tab("overlap", "lrrrr", t("Cặp & Ít trùng & Nhiều trùng & $\\rho$ & $\\rho$ riêng phần [KTC 95\\%]", "Pair & Low & High & $\\rho$ & Partial $\\rho$ [95\\% CI]"), rows,
        t("SciFact: chênh nDCG@10 của từng cặp trên một phần ba mệnh đề ít trùng từ nhất và nhiều trùng nhất với bài đúng ($n=279$). $\\rho$: tương quan Spearman giữa mức trùng và chênh lệch; $\\rho$ riêng phần giữ cố định điểm trung bình của cặp, tức độ khó. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + str(len(L["core"]["h1"])) + " cặp, gồm cả cặp không in.",
          "SciFact: nDCG@10 difference of each pair in the third of claims with the lowest and highest word overlap with their relevant abstract ($n=279$). $\\rho$: Spearman correlation between overlap and difference; partial $\\rho$ holds the pair's mean score, i.e.\\ difficulty, fixed. \\sig: $p<0.05$ after Holm over " + str(len(L["core"]["h1"])) + " pairs, including those not shown."), "overlap")


def claims():
    C, k = L["core"]["claims"], L["polarity"]["scifact_kind_n"]
    ev = 300 - k["NONE"]
    rows = []
    for r in ("bm25", "bert", "biobert", "electra", "bge_base", "bge_large", "bge_m3", "mxbai", "monot5", "q4b_old", "jev", "gpt"):
        if r in C:
            g = C[r]
            rows.append(f"{name(r)} & {ci(g['EVIDENCE'])}{star(g['EVIDENCE'])} & {ci(g['NONE'])}{star(g['NONE'])}")
            if r == "bm25":
                rows.append("\\midrule")
    tab("claims", "lrr", t(f"MedCPT-CE trừ & Có câu bằng chứng ({ev}) & Không có ({k['NONE']})", f"MedCPT-CE minus & Evidence sentence ({ev}) & No evidence ({k['NONE']})"), rows,
        t("SciFact theo loại nhãn: chênh nDCG@10 [KTC 95\\%] của MedCPT-CE với từng hệ thống, ở mệnh đề có và không có câu bằng chứng trong bài đúng. \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên " + str(2 * (len(rows) - 2)) + " phép thử (không tính BM25).",
          "SciFact by label type: nDCG@10 difference [95\\% CI] between MedCPT-CE and each system, for claims with and without an evidence sentence in the relevant document. \\sig: $p<0.05$ after Holm over " + str(2 * (len(rows) - 2)) + " tests (BM25 not included)."), "claims")


def fix():
    A = L["core"]["arms"]
    all_ = P.BIO + P.CTRL
    src = {"bioq": "bioasq", "biokw": "bioasq", "finq": "fiqa", "nfcite": "nfcorpus"}
    q, r_ = t("BioASQ, câu hỏi", "BioASQ, questions"), t("hạng", "ranks")
    lab = {"bioq": (q, f"{r_} 1--100"), "biokw": (t("BioASQ, từ khóa", "BioASQ, keywords"), f"{r_} 1--100"), "finq": (t("FiQA, câu hỏi", "FiQA, questions"), f"{r_} 1--100"),
           "finnear": (t("FiQA, câu hỏi", "FiQA, questions"), t("gần: ", "near: ") + f"{r_} 1--50"), "finfar": (t("FiQA, câu hỏi", "FiQA, questions"), t("xa: ", "far: ") + f"{r_} 51--100"),
           "finrand": (t("FiQA, câu hỏi", "FiQA, questions"), t("ngẫu nhiên", "random")), "nfcite": (t("NFCorpus, trích dẫn", "NFCorpus, citations"), f"{r_} 1--100")}
    ids, rows = [s for s in lab if s in A["arms"]], []
    for a in ids:
        r = A["arms"][a]
        rows += (["\\midrule"] if a in ("finnear", "nfcite") else []) + [f"{lab[a][0]} & {lab[a][1]} & " + " & ".join(("\\cellcolor{black!8}" if src.get(a) == d else "") + (f(r["ds"][d]["delta"], 1, True) + star(r["ds"][d]) if d in r["ds"] else "--") for d in P.BIO)
                                                                          + f" & {f(r['bio6']['delta'], 1, True) if 'bio6' in r else '--'} & " + " & ".join(("\\cellcolor{black!8}" if src.get(a) == d else "") + (f(r["ds"][d]["delta"], 1, True) + star(r["ds"][d]) if d in r["ds"] else "--") for d in P.CTRL)]
    tab("fix", "ll" + "r" * 6 + "|r|rrr", t("Học từ & Bài sai (BM25)", "Trained on & Negatives (BM25)") + " & " + " & ".join(P.DS_NAME[d] for d in P.BIO) + t(" & TB 6 bộ", " & Mean of 6") + " & " + " & ".join(P.DS_NAME[d] for d in P.CTRL), rows,
        t(f"Tinh chỉnh MedCPT-CE bằng 5.000 nhóm, ba seed mỗi nhánh: thay đổi nDCG@10 so với bản gốc. Ba nhánh FiQA ở giữa có cùng câu hỏi và cùng bài đúng, chỉ khác bài sai. Ô xám: bộ dùng để học; ``--'': không chấm. \\sig: $p<0{{,}}05$ sau hiệu chỉnh Holm trên {A['_n']} ô. Trên TREC-CT, khoảng 40 đến 50\\% mức mất của ba nhánh FiQA học trên ứng viên BM25 là do nhãn thiếu (mục~\\ref{{sec:h2}}).",
          f"Fine-tuning MedCPT-CE on 5{{,}}000 groups, three seeds per arm: change in nDCG@10 from the original model. The three FiQA arms in the middle share the same questions and relevant documents and differ only in the negatives. Grey cells: the training dataset; ``--'': not scored. \\sig: $p<0.05$ after Holm over {A['_n']} cells. On TREC-CT, about 40 to 50\\% of the loss of the three FiQA arms trained on BM25 candidates comes from missing labels (Section~\\ref{{sec:h2}})."), "fix", wide=True)


def lstm():
    from src.eval.paper import SYS
    SYS.setdefault("lstm_v2", ("BiLSTM v2", "LSTM", [f"bilstm2_s{i}" for i in range(3)]))
    E, dss = L["lstm"]["ablation"], ["trec-covid", "scifact", "nfcorpus"]
    val = lambda s, d: 100 * paper_core.mat(d, s).mean()
    rows = [f"{n} & " + " & ".join(f(val(s, d)) for d in dss) for s, n in (("bm25", "BM25"), ("lstm", t("Bản gốc", "Original")), ("lstm_v2", t("Bản mở rộng", "Extended")))]
    rows.append("\\midrule")
    for k, n in (("oov", t("Vector cho từ mới", "Vectors for new words")), ("match", t("Kênh khớp từ", "Exact-match channel"))):
        rows.append(f"{n} & " + " & ".join(ci(E[k][d]) for d in dss))
    tab("lstm", "lrrr", "BiLSTM-ESIM & " + " & ".join(P.DS_NAME[d] for d in dss), rows,
        t("BiLSTM-ESIM, ba seed mỗi bản. Trên: nDCG@10. Dưới: tác động [KTC 95\\%] của từng thành phần, đo bằng cách bỏ nó khỏi bản mở rộng (bản gốc cộng cả hai thành phần).",
          "BiLSTM-ESIM, three seeds per variant. Top: nDCG@10. Bottom: effect [95\\% CI] of each component, measured by removing it from the extended variant (the original plus both components)."), "lstm")
    M_ = L["lstm"].get("effect") or {}
    if len(M_) < len(P.BIO) or any(paper_core.mat(d, "lstm_bio") is None for d in P.BIO):
        return
    six = lambda s: [val(s, d) for d in P.BIO]
    rows = [f"{n} & " + " & ".join(f(x) for x in six(s)) + f" & {f(sum(six(s)) / 6)}" for s, n in (
        ("lstm_ctrl", t("Lấy mẫu gốc", "Original sampling")), ("lstm_pool", t("Bài đúng trong top-100", "Relevant documents from the top 100")), ("lstm_bio", t("Như trên, học từ BioASQ", "Same, trained on BioASQ")))]
    rows += ["\\midrule", t("Tác động của cách lấy mẫu", "Effect of the sampling") + " & " + " & ".join(f(M_[d]["delta"], 1, True) + ("\\sig" if M_[d]["p_holm"] < .05 else "") for d in P.BIO) + f" & {ci(L['lstm']['effect_macro'])}"]
    tab("lstm_sampling", "l" + "r" * 7, t("BiLSTM-ESIM", "BiLSTM-ESIM") + " & " + " & ".join(P.DS_NAME[d] for d in P.BIO) + t(" & TB", " & Mean"), rows,
        t("Phép thử về cách lấy mẫu của BiLSTM-ESIM, ba seed mỗi bản: nDCG@10 (trên) và hiệu giữa hai dòng đầu (dưới). \\sig: $p<0{,}05$ sau hiệu chỉnh Holm trên sáu bộ.",
          "Testing the training sample of BiLSTM-ESIM, three seeds per variant: nDCG@10 (top) and the difference between the first two rows (bottom). \\sig: $p<0.05$ after Holm over the six datasets."), "lstm_sampling")


def cases():
    """Ca do scripts/paper_cases.py chọn theo quy tắc cố định; ở đây chỉ in, không lựa lại."""
    X = P.load("cases")
    esc = lambda x: x.replace("&", "\\&").replace("%", "\\%").replace("‐", "-").replace("α", "$\\alpha$").replace("_", "\\_")
    cutw = lambda x, n: esc(x if len(x) <= n else x[:n].rsplit(" ", 1)[0] + " \\ldots")
    rows = []
    for ds in P.BIO:
        if rows:
            rows.append("\\midrule")
        for i, c in enumerate(X["sets"][ds]):
            g = c["first_rel"]
            rows.append(f"{P.DS_NAME[ds] if i == 0 else ''} & {cutw(c['query'], 64)} & {cutw(c['medcpt'][0]['title'], 50)}{'~\\checkmark' if (c['medcpt'][0]['rel'] or 0) > 0 else ''} & {cutw(c[X['rival']][0]['title'], 50)}{'~\\checkmark' if (c[X['rival']][0]['rel'] or 0) > 0 else ''} & "
                        f"{g['medcpt'] or '--'} / {g[X['rival']] or '--'} & {f(c['delta'], 0, True)}")
    tab("cases", "lL{4.5cm}L{4.1cm}L{4.1cm}cr", t("Bộ & Truy vấn & Bài MedCPT-CE xếp đầu & Bài bge-v2-m3 xếp đầu & Hạng bài đúng & Chênh", "Dataset & Query & Top document of MedCPT-CE & Top document of bge-v2-m3 & Rank of first relevant & Diff."), rows,
        t("Ca tốt và ca kém, chọn theo quy tắc cố định: ở mỗi bộ, hai truy vấn MedCPT-CE hơn bge-reranker-v2-m3 nhiều nhất và hai truy vấn kém nhiều nhất. $\\checkmark$: bài có nhãn đúng. ``Hạng bài đúng'': hạng của bài đúng đầu tiên, MedCPT-CE / bge. Tiêu đề bị rút gọn khi quá dài.",
          "Good and bad cases chosen by a fixed rule: in each dataset, the two queries on which MedCPT-CE beats bge-reranker-v2-m3 most and the two on which it loses most. $\\checkmark$: labelled relevant. Rank of the first relevant document: MedCPT-CE / bge. Long titles are shortened."), "cases", wide=True)


def leak():
    C = L["polarity"]
    rows = [f"{name(s)} & {ci(C['leak'][s]['leak'])} & {ci(C['leak'][s]['clean'])} & {ci(C['leak_adj'][s]) if s in C['leak_adj'] else '--'}" for s in ("lstm", "ltr", "medcpt", "bge_m3", "mxbai")]
    tab("leak", "lrrr", t(f"Mức tăng so với BM25 & Trùng ({C['leak_n']}) & Không trùng ({300 - C['leak_n']}) & Chênh đã hiệu chỉnh", f"Gain over BM25 & Shared ({C['leak_n']}) & Not shared ({300 - C['leak_n']}) & Adjusted difference"), rows,
        t("SciFact: mệnh đề test có bài đúng cũng là bài đúng của một mệnh đề train (trùng) hay không. Chênh đã hiệu chỉnh: (trùng $-$ không trùng) trừ mức tương ứng của các mô hình không học trên SciFact.",
          "SciFact: test claims whose relevant abstract is also relevant to a training claim (shared) or not. Adjusted difference: (shared $-$ not shared) minus the same quantity for models not trained on SciFact."), "leak")


def api():
    val = lambda s, d: 100 * paper_core.mat(d, s).mean()
    rows = []
    for s in ("gpt", "jev", "q4b_old", "medcpt"):
        o = [val(s, d) for d in P.OLD3]
        rows.append(("\\rowcolor{mainc!10}" if s == P.MAIN else "") + f" {name(s)} & " + " & ".join(map(f, o)) + f" & {f(sum(o) / 3)}")
    rows.append("\\midrule")
    for n, k in (("RankGPT gpt-4", "sun2023rankgpt"), ("InRanker-3B", "laitz2025inranker"), ("MonoT5-3B", "nogueira2020monot5"), ("ListT5-3B", "yoon2024listt5"), ("RankZephyr 7B", "pradeep2023rankzephyr")):
        v = PUB.row(n)[3]
        rows.append(f"{n} \\citep{{{k}}} & " + " & ".join(f(v[d]) for d in P.OLD3) + f" & {f(sum(v.values()) / 3)}")
    m = PUB.MEDCPT_ROWS["MedCPT (retriever + CE)"]
    v = [PUB.DECISIONRANK_ROWS["DecisionRank-8B"][d] for d in P.OLD3]
    rows.append("DecisionRank-8B \\citep{wu2026decisionrank} & " + " & ".join(map(f, v)) + f" & {f(sum(v) / 3)}")
    rows.append(f"MedCPT {t('(tác giả)', '(authors)')} \\citep{{jin2023medcpt}} & " + " & ".join(f(m[d]) for d in P.OLD3) + f" & {f(sum(m.values()) / 3)}")
    tab("api", "lrrrr", t("Hệ thống", "System") + " & " + " & ".join(P.DS_NAME[d] for d in P.OLD3) + t(" & TB", " & Mean"), rows,
        t("Đối chiếu với số công bố (dưới vạch) trên TREC-COVID, SciFact và NFCorpus. Năm dòng đầu dưới vạch lấy theo \\citet{abdallah2025rerankers}. Dòng MedCPT là số của tác giả với tầng truy xuất khác; các dòng còn lại dùng BM25 top-100. Cách nhập văn bản có thể khác (Phụ lục~\\ref{app:e0}).",
          "Comparison with published numbers (below the rule) on TREC-COVID, SciFact and NFCorpus. The first five rows below the rule are as reported by \\citet{abdallah2025rerankers}. The MedCPT row is the authors' own result with a different first stage; the others use BM25 top 100. Input formatting may differ (Appendix~\\ref{app:e0})."), "api")


def labels():
    R = L["labels"]
    rows = []
    for s, v in sorted(R["systems"].items(), key=lambda x: -x[1]["open"]):
        if s in ("lstm_ctrl", "lstm_pool", "ltr_nomed", "biencoder", "q4b"):
            continue
        e = v["excess_vs_bm25"]
        rows.append(f"{name(s)} & {f(v['orig'])} & {f(v['open'])} & " + ("--" if s == "bm25" else ci(e)))
    tab("labels", "lrrr", t("Hệ thống & Nhãn gốc & Nhãn bổ sung & Tăng thêm so với BM25 [KTC 95\\%]", "System & Original & Extended & Extra gain over BM25 [95\\% CI]"), rows,
        t(f"SciFact-Open: nDCG@10 của {R['n']} mệnh đề có bằng chứng ở cả hai bộ nhãn. Cột cuối: mức tăng khi thêm nhãn, trừ đi mức tăng của BM25.",
          f"SciFact-Open: nDCG@10 on the {R['n']} claims with evidence in both label sets. Last column: gain from the added labels minus the gain of BM25."), "labels")


def cost():
    C = L["cost"]
    val = lambda s: sum(100 * paper_core.mat(d, s).mean() for d in P.OLD3) / 3
    key = [("lstm", "bilstm"), ("medcpt", "medcpt_ce"), ("bge_base", "bge_base"), ("mxbai", "mxbai_base"), ("bge_large", "bge_large"), ("bge_m3", "bge_v2_m3"), ("monot5", "monot5_base"), ("q4b_old", "qwen3_4b_v2"), ("jev", "jev"), ("gpt", "gpt_small")]
    rows = [f"{name(s)} & {f(C[k]['p50'] / 1000, 2)} & {f(C[k]['p95'] / 1000, 2)} & {f(C[k]['usd_1k'], 2)} & {f(val(s))}" for s, k in key if k in C]
    tab("cost", "lrrrr", t("Hệ thống & p50 (s) & p95 (s) & USD/1.000 truy vấn & TB 3 bộ", "System & p50 (s) & p95 (s) & USD/1{,}000 queries & Mean of 3"), rows,
        t("Độ trễ và chi phí trên các truy vấn test có ít nhất 90 ứng viên của ba bộ BEIR. Mô hình mở: một GPU T4, quy đổi 0{,}35 USD/giờ. API: chi phí theo log, độ trễ là tổng thời gian các lượt gọi. p50 và p95: trung vị và bách phân vị 95.",
          "Latency and cost on test queries with at least 90 candidates from the three BEIR datasets. Open models: one T4 GPU, converted at 0.35 USD per hour. APIs: logged cost; latency is the summed time of all calls. p50 and p95: median and 95th percentile."), "cost")


def e0():
    E = json.loads((ROOT / "results/e0/e0.json").read_text())
    md = (ROOT / "report/tables/e0_reproduction.md").read_text().splitlines()
    rows = []
    for l in md:
        c = [x.strip() for x in l.strip("|").split("|")]
        if len(c) == 9 and c[0] not in ("Hệ thống",) and not c[0].startswith("---") and c[2].replace(".", "").isdigit():
            g = lambda x: f(float(x), 1) if x not in ("—", "") else "--"
            rows.append(f"{c[0].replace(' (Pyserini flat)', '')} & {c[1]} & {g(c[2])} & {g(c[3])} & {f(float(c[4]), 1, True)} & {g(c[6])}")
    assert E and len(rows) == 18, len(rows)
    tab("e0", "llrrrr", t("Hệ thống & Bộ & Công bố & Chúng tôi & Lệch & Chỉ abstract", "System & Dataset & Published & Ours & Diff. & Abstract only"), rows,
        t("Tái lập số công bố (nDCG@10). BM25: RankGPT; các dòng khác: \\citet{abdallah2025rerankers}. Cột ``chúng tôi'' nhập ``tiêu đề. abstract''; cột cuối chỉ nhập abstract.",
          "Reproduction of published numbers (nDCG@10). BM25: RankGPT; other rows: \\citet{abdallah2025rerankers}. ``Ours'' feeds ``title. abstract''; the last column feeds the abstract only."), "e0")


if __name__ == "__main__":
    for VI in (True, False):
        for fn in (data, corpus, main, inputs, form, decompose, fulltext, steps, labelcheck, depth, docfmt, clinical, reversal, h1sets, grades, top, sat, rewrites, fusion, pairs, overlap, claims, fix, lstm, cases, leak, api, labels, cost, e0):
            try:
                fn()
            except Exception as e:                       # thiếu dữ liệu ở một bảng không làm dừng các bảng khác
                print("✗", "VI" if VI else "EN", fn.__name__, type(e).__name__, e)
    print("đã ghi bảng Việt + Anh")
