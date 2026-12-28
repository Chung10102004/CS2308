"""LambdaMART cho báo cáo: (a) bi-encoder MedCPT đứng một mình; (b) LambdaMART bỏ đặc trưng MedCPT; (c) chấm các bộ mở rộng.
Huấn luyện giữ nguyên như bản gốc (NFCorpus + SciFact train, early stopping trên dev, 3 seed). Chạy: python scripts/paper_ltr.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb  # noqa: E402

from src.eval.paper import BIO, CTRL  # noqa: E402
from src.rerank import lambdamart as L  # noqa: E402
from src.utils.io import write_run  # noqa: E402
from src.utils.paths import RESULTS, RUNS  # noqa: E402

F2 = RESULTS / "kaggle" / "medcpt_feat3" / "out" / "feats" / "medcpt"
NEW = ("bioasq", "trec-ct", "ohsumed", "fiqa", "scidocs", "nq")
_orig = L.medcpt_scores


def scores(ds, split):
    L.MEDCPT_DIR = F2 if ds in NEW else RESULTS / "kaggle" / "medcpt_feat" / "out" / "feats" / "medcpt"
    return _orig(ds, split)


L.medcpt_scores = scores


def main():
    P = L.pack()
    qr = lambda s: {**P.qrels("nfcorpus", s), **P.qrels("scifact", s)}
    ktr, Xtr = L._stack([L.features("nfcorpus", "train"), L.features("scifact", "train")])
    kdv, Xdv = L._stack([L.features("nfcorpus", "dev"), L.features("scifact", "dev")])
    ytr, ydv = L.labels(ktr, qr("train")), L.labels(kdv, qr("dev"))
    tests = {}
    for ds in BIO + CTRL:
        if ds in NEW and not (F2 / f"{ds}__test.tsv").exists():
            continue
        tests[ds] = L.features(ds, "test")
        k, X, names = tests[ds]
        write_run(RUNS / ds / "test" / "medcpt_bi.trec", L.to_run(k, X[:, names.index("medcpt")]), "medcpt_bi")
    keep = {"lambdamart": list(range(len(names))), "lambdamart_nomed": [i for i, n in enumerate(names) if not n.startswith("medcpt")]}
    for tag, cols in keep.items():
        for seed in L.SEEDS:
            m = L.model(seed)
            m.fit(Xtr[:, cols], ytr, group=L.groups(ktr), eval_set=[(Xdv[:, cols], ydv)], eval_group=[L.groups(kdv)],
                  eval_at=[10], callbacks=[lgb.early_stopping(50, verbose=False)])
            for ds, (k, X, _) in tests.items():
                if tag == "lambdamart" and ds not in NEW:
                    continue                        # giữ nguyên run lịch sử của 3 bộ cũ
                write_run(RUNS / ds / "test" / f"{tag}_s{seed}.trec", L.to_run(k, m.predict(X[:, cols])), tag)
        print(tag, "xong", list(tests), flush=True)


if __name__ == "__main__":
    main()
