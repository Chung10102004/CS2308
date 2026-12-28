"""Điều phối các job Kaggle của báo cáo (tối đa 2 phiên GPU cùng lúc; job CPU không tính vào hạn mức GPU).

  python scripts/paper_pipeline.py pack2                          # tải dữ liệu do job prep_bio tạo về data/pack2
  python scripts/paper_pipeline.py one gpu=ce_all,tune_gpu cpu=…  # đẩy job theo thứ tự, tải output, tính lại bảng và hình
      live=…       job đang chạy sẵn, chỉ theo dõi và tải về
      norefresh=1  chỉ tải về, không tính lại
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_job as k  # noqa: E402

ROOT = k.ROOT
DONE = ("complete", "error", "cancelacknowledged", "cancelrequested")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def pull_pack2():
    dl, dst = ROOT / "data" / "pack2_dl", ROOT / "data" / "pack2"
    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir(parents=True)
    k.kaggle("kernels", "output", f"{k.OWNER}/{k.slug('prep_bio')}", "-p", dl, capture=True)
    if not (dl / "out/pack2/PACK2_MANIFEST.json").exists():
        raise SystemExit("prep_bio thiếu manifest")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.move(dl / "out", dst)
    for p in (dst / "pack2" / "runs").glob("*__test.trec"):
        t = ROOT / "results" / "runs" / p.name.split("__")[0] / "test" / "bm25.trec"
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, t)
    log("đã có data/pack2")


def refresh():
    """Sau mỗi job: tính lại phân tích, bảng, hình và biên dịch PDF. Lỗi ở bước nào chỉ ghi nhật ký, không dừng việc chạy job."""
    py = sys.executable
    tect = [str(Path.home() / ".local/bin/tectonic"), "-X", "compile", "main.tex"]
    for name, cmd, cwd in (("phân tích", [py, "scripts/paper_analysis.py", "main", "polarity", "lstm", "labels", "cost"], ROOT), ("phân tích chính", [py, "scripts/paper_core.py"], ROOT),
                           ("bảng", [py, "scripts/paper_build.py"], ROOT), ("hình", [py, "scripts/paper_plots.py"], ROOT),
                           ("PDF Việt", tect, ROOT / "report/paper"), ("PDF Anh", tect, ROOT / "report/paper/en")):
        if not Path(cwd, "main.tex").exists() and name.startswith("PDF"):
            continue
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        bad = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("✗") or "error" in l.lower()]
        log("cập nhật", name, "xong" if r.returncode == 0 else f"LỖI (mã {r.returncode})", "| " + "; ".join(bad)[:300] if bad else "")


def one(args):
    """Bộ điều phối duy nhất: live=a,b cpu=c,d gpu=e,f. Một vòng hỏi trạng thái mỗi 4 phút, lùi dần khi bị giới hạn tần suất."""
    g = {k_: [t for t in v.split(",") if t] for k_, v in (a.split("=", 1) for a in args)}
    live, cpu, gpu, wait = list(g.get("live", [])), g.get("cpu", []), g.get("gpu", []), 240
    is_gpu = lambda t: k.TASKS[t][0]
    while live or cpu or gpu:
        limited = False
        for t in list(live):
            s = k.status(t)
            limited |= "rate" in s or "429" in s
            if s in DONE:
                log(t, s)
                live.remove(t)
                if s == "complete":
                    k.pull(t)
                    if t.startswith("medcpt_feat"):            # điểm bi-encoder → chấm LambdaMART trên các bộ mới
                        subprocess.run([sys.executable, "scripts/paper_ltr.py"], cwd=ROOT, capture_output=True)
                    log("đã tải", t)
                    if not g.get("norefresh"):
                        refresh()
            time.sleep(4)
        for q, slots in ((gpu, 2), (cpu, 5)):
            while q and not limited and sum(is_gpu(t) == (q is gpu) for t in live) < slots:
                try:
                    k.push(q[0])
                    log("đẩy", q[0])
                    live.append(q.pop(0))
                except SystemExit as e:
                    log("chưa đẩy được", q[0], str(e).strip()[-90:].replace("\n", " "))
                    limited |= "rate" in str(e) or "429" in str(e) or "Too Many" in str(e)
                    break
                time.sleep(8)
        wait = min(wait * 2, 900) if limited else 240
        time.sleep(wait)
    log("HẾT VIỆC")


if __name__ == "__main__":
    {"pack2": lambda _: pull_pack2(), "one": one}[sys.argv[1]](sys.argv[2:])
