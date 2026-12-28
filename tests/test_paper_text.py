"""Hai bản báo cáo Việt và Anh phải khớp nhau: cùng số đoạn, cùng các con số, cùng trích dẫn và tham chiếu, không còn chỗ chờ điền."""
import re
from collections import Counter
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[1] / "report" / "paper"
FILES = sorted(p.name for p in (R / "sections").glob("*.tex"))


def paragraphs(path, vi):
    s = path.read_text(encoding="utf-8")
    if vi:                                                          # 5.000 → 5000 rồi 2,1 hoặc 0{,}05 → 2.1, 0.05
        s = re.sub(r"(?<![\d.,])([1-9]\d{0,2})\.(\d{3})(?!\d)", r"\1\2", s)
        s = re.sub(r"(\d)(?:\{,\}|,)(\d)", r"\1.\2", s)
    else:
        s = re.sub(r"(\d)(?:\{,\}|,)(\d{3})(?!\d)", r"\1\2", s)
    return [x for x in s.split("\n") if x.strip()]


@pytest.mark.parametrize("name", FILES)
def test_same_numbers(name):
    vi, en = paragraphs(R / "sections" / name, True), paragraphs(R / "en" / "sections" / name, False)
    assert len(vi) == len(en)
    bad = []
    for x, y in zip(vi, en):
        a, b = (Counter(re.findall(r"\d+(?:\.\d+)?", s)) for s in (x, y))
        if a != b:
            bad.append((x[:70], dict(a - b), dict(b - a)))
    assert not bad


@pytest.mark.parametrize("name", FILES)
def test_same_refs_and_no_placeholder(name):
    vi, en = ((R / d / "sections" / name).read_text(encoding="utf-8") for d in (".", "en"))
    for cmd in ("cite[pt]", "ref", "input", "label"):
        a, b = (Counter(re.findall(rf"\\{cmd}\{{([^}}]*)\}}", s)) for s in (vi, en))
        assert a == b, cmd
    assert "@@" not in vi + en


def test_same_bibliography():
    a, b = ((R / d / "refs.bib").read_text(encoding="utf-8") for d in (".", "en"))
    assert a == b
    keys = set(re.findall(r"@\w+\{([^,\s]+),", a))
    for d in (".", "en"):
        used = {k.strip() for p in [*(R / d / "sections").glob("*.tex"), *(R / d / "tables").glob("*.tex")] for g in re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}", p.read_text(encoding="utf-8")) for k in g.split(",")}
        assert used <= keys, used - keys


@pytest.mark.parametrize("d", (".", "en"))
def test_pdf_has_no_broken_reference(d):
    """Trích dẫn hay tham chiếu hỏng được in thành (?) hoặc ??; tectonic không báo lỗi."""
    import shutil
    import subprocess
    if not shutil.which("pdftotext"):
        pytest.skip("cần pdftotext")
    s = subprocess.run(["pdftotext", "-layout", str(R / d / "main.pdf"), "-"], capture_output=True, text=True, check=True).stdout
    assert "??" not in s and "(?)" not in s and "[?]" not in s
