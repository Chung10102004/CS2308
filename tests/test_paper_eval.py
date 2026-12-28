"""Thư viện đánh giá của báo cáo: nDCG, quy tắc phá hòa, độ sâu ứng viên, bootstrap."""
import math

import numpy as np
import pytest

from src.eval import paper as P


def test_ndcg_linear_gain():
    assert P.ndcg({"a": 2, "b": 1}, ["a", "b"]) == pytest.approx(1)
    assert P.ndcg({"a": 2, "b": 1}, ["b", "a"]) == pytest.approx((1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))
    assert P.ndcg({"a": 1}, []) == 0


def test_ties_keep_bm25_order(monkeypatch):
    monkeypatch.setattr(P, "run", lambda ds, n: {"q": {"a": 1.0, "b": 1.0, "c": 2.0}})
    monkeypatch.setattr(P, "bm25_rank", lambda ds: {"q": {"b": 0, "a": 1, "c": 2}})
    assert P.ranked("x", "s", "q") == ["c", "b", "a"]


def test_depth_only_reranks_top_k(monkeypatch):
    monkeypatch.setattr(P, "run", lambda ds, n: {"q": {"a": 1.0, "b": 2.0, "c": 9.0}})
    monkeypatch.setattr(P, "bm25_rank", lambda ds: {"q": {"a": 0, "b": 1, "c": 2}})
    pq = P.per_query("x", "s", depth=2, rel={"q": {"c": 1}})
    assert pq["q"] == pytest.approx(1 / math.log2(4))            # c nằm ngoài top-2 nên vẫn đứng cuối


def test_compare_detects_and_rejects():
    rng = np.random.default_rng(0)
    a = rng.random((3, 200))
    assert P.compare(a + .1, a, paired=True)["p"] < .01
    assert P.compare(a, a.copy(), paired=True)["p"] == 1.0


@pytest.mark.parametrize("seeds_b", [1, 3])
def test_compare_type_one_error_with_shared_seed_effect(seeds_b):
    """Seed lệch cùng chiều trên mọi bộ (một checkpoint dùng chung): sai lầm loại I phải quanh 5%, không phải 12–29%."""
    rng, hit, reps = np.random.default_rng(1), 0, 400
    for _ in range(reps):
        ea, eb = rng.normal(0, .02, (3, 1)), rng.normal(0, .02, (seeds_b, 1))
        A, B = [], []
        for n in (60, 120, 300):
            base = rng.normal(.5, .25, (1, n))
            A.append(base + ea + rng.normal(0, .1, (3, n)))
            B.append(base + eb * (seeds_b > 1) + rng.normal(0, .1, (seeds_b, n)))
        hit += P.compare(A, B, n=300)["p"] < .05
    assert .02 <= hit / reps <= .085


def test_rrf_merge():
    import scripts.paper_core as C
    assert C.rrf_merge([["a", "b", "c"], ["b", "a", "c"]]) == ["a", "b", "c"]                      # hòa → thứ tự của danh sách đầu
    assert C.rrf_merge([["a", "b", "c"], ["b", "a", "c"]], tie={"b": 0, "a": 1}) == ["b", "a", "c"]
    assert C.rrf_merge([["a", "b", "c"], ["c", "b", "a"], ["c", "a", "b"]])[0] == "c"


def test_near_top_band(monkeypatch):
    import scripts.paper_core as C
    monkeypatch.setattr(P, "run", lambda ds, n: {"q": {"a": 10.0, "b": 9.8, "c": 9.4, "d": 0.0}})
    monkeypatch.setattr(P, "bm25_rank", lambda ds: {"q": {"a": 3, "b": 2, "c": 1, "d": 0}})
    order, k = C._band("x", "s", "q")
    assert (order, k) == (["a", "b", "c", "d"], 2)                                                   # 5% của dải [0, 10] → ngưỡng 9,5


def test_query_rules():
    from src.kaggle_tasks.common import keywordize, rename_covid
    assert keywordize("what is the origin of COVID-19") == "origin COVID-19"
    assert rename_covid("SARS-CoV-2 and COVID-19") == "coronavirus and coronavirus"


class _Fake:
    """Gói dữ liệu nhỏ: 12 truy vấn, 100 ứng viên mỗi truy vấn, bài đúng ở hạng 3 và 60."""

    def run(self, ds, split):
        return {f"q{i}": [(f"d{i}_{j}", 100.0 - j) for j in range(100)] for i in range(12)}

    def qrels(self, ds, split):
        return {f"q{i}": {f"d{i}_2": 1, f"d{i}_59": 1} for i in range(12)}

    def corpus(self, ds):
        return {f"d{i}_{j}": {"title": "", "text": f"d{i}_{j}"} for i in range(12) for j in range(100)}


def test_near_and_far_negatives_differ_only_in_negatives(monkeypatch):
    from src.kaggle_tasks import ce_tune as c
    monkeypatch.setattr(c, "clean_train", lambda pack, ds: ({f"q{i}": f"câu {i}" for i in range(12)}, set(), {}))
    near, _ = c.windowed_groups(_Fake(), "x", 0, "finnear")
    far, _ = c.windowed_groups(_Fake(), "x", 0, "finfar")
    assert [(q, d[0]) for q, d in near] == [(q, d[0]) for q, d in far] and len(near) == 24
    rank = lambda t: int(t.split("_")[1])
    assert all(rank(x) < 50 for _, d in near for x in d[1:]) and all(rank(x) >= 50 for _, d in far for x in d[1:])
    assert all(rank(x) not in (2, 59) for g in (near, far) for _, d in g for x in d[1:])          # không lấy nhầm bài đúng


def test_clinical_query_parts():
    pytest.importorskip("src.data.mesh")
    from src.data import mesh
    if not (mesh.ROOT / "data/raw/mesh/mesh2026.json").exists():
        pytest.skip("chưa có tệp MeSH")
    p = mesh.parts("ohsumed", "60 year old with lung abscess. surgery vs. percutaneous drainage for lung abscess")
    assert p["Q-need"] == "surgery vs. percutaneous drainage for lung abscess" and p["Q-mesh"].startswith("lung abscess")
    p = mesh.parts("trec-ct", "A 50-year-old man has asthma. He smokes. He takes aspirin.")
    assert p["Q-lead"] == "A 50-year-old man has asthma." and "asthma" in p["Q-mesh"] and "50" not in p["Q-mesh"]
