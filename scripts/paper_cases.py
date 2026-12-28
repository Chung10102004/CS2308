"""Ca minh họa, chọn theo quy tắc cố định: với mỗi bộ, 2 truy vấn MedCPT-CE hơn đối thủ nhiều nhất và 2 truy vấn kém nhiều nhất (nDCG@10; hòa → mã truy vấn nhỏ hơn).
→ results/paper/cases.json. Chạy: python scripts/paper_cases.py [đối thủ=bge_m3]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import paper_core as C  # noqa: E402
from src.eval import paper as P  # noqa: E402
from src.kaggle_tasks.common import Pack  # noqa: E402

rival, pk, out = (sys.argv[1:] or ["bge_m3"])[0], Pack(), {}
for ds in P.BIO:
    a, b = C.mat(ds, "medcpt"), C.mat(ds, rival)
    if a is None or b is None:
        continue
    qs, txt, corp, rel = sorted(P.qrels(ds)), pk.queries(ds, "test"), pk.corpus(ds), P.qrels(ds)
    d = 100 * (a.mean(0) - b.mean(0))
    order = sorted(range(len(qs)), key=lambda i: (-d[i], qs[i]))
    show = lambda s, q: [{"id": x, "rel": rel[q].get(x), "title": (corp[x].get("title") or corp[x]["text"])[:170]} for x in P.ranked(ds, P.SYS[s][2][0], q)[:2]]
    first = lambda s, q: next((i + 1 for i, x in enumerate(P.ranked(ds, P.SYS[s][2][0], q)) if rel[q].get(x, 0) > 0), None)
    out[ds] = [{"qid": qs[i], "delta": d[i], "query": txt[qs[i]][:300], "first_rel": {"medcpt": first("medcpt", qs[i]), rival: first(rival, qs[i])},
                "medcpt": show("medcpt", qs[i]), rival: show(rival, qs[i]),
                "gold": [(corp[x].get("title") or "")[:170] for x in rel[qs[i]] if rel[qs[i]][x] > 0 and x in corp][:2]} for i in order[:2] + order[-2:]]
P.dump("cases", {"rival": rival, "sets": out})
for ds, v in out.items():
    print("==", ds)
    for c in v:
        print(f"  {c['delta']:+.0f} | {c['qid']} | {c['query'][:150]} | hạng bài đúng đầu {c['first_rel']}")
        print("      MedCPT:", [(x["rel"], x["title"][:90]) for x in c["medcpt"]][:2])
        print(f"      {rival}:", [(x["rel"], x["title"][:90]) for x in c[rival]][:2])
